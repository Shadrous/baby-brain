"""baby-brain: a frozen LM plus a fast-weight memory that learns by reading.

The only training is meta-training the memory's read/write projections and its write gate.
After that, learning a document is just forward passes: the memory MLP's weights take one
built-in gradient step per chunk (Titans/TTT style) and the result is a tensor you save to disk.

  python bb.py train --steps 1500 --out run1     # meta-train, then eval
  python bb.py eval  --out run1                  # eval a saved graft
"""
import argparse, json, random, time
from pathlib import Path

import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
CHUNK = 16   # tokens per inner gradient step
SEG = 512    # tokens per reading pass; the doc is never in one context window

# ---------- synthetic world: invented people, so the base model cannot already know them
CITIES = "Lisbon Ostrava Nairobi Quito Bergen Hanoi Lyon Porto Krakow Osaka Perth Tunis Lima Riga Cork Leeds Graz Malmo Turin Seville Dakar Hobart Tartu Split Bilbao Gdansk Ghent Ufa Kazan Medan Cusco Accra Fresno Tulsa Halifax Regina Aarhus Bremen Varna Izmir".split()
JOBS = "baker carpenter dentist farmer florist journalist lawyer librarian mechanic nurse pilot plumber potter sailor surgeon tailor teacher translator welder butcher chemist designer geologist jeweler musician painter pharmacist photographer poet programmer".split()
SYL = "ka lo mi ra ven dor za qui bel tor nis ul fa gri so mar ith plu dra ke von sa yel bru".split()
DOC = {
    "city": ["{n} was born in the city of {x}.", "{n} comes from {x}.", "The birthplace of {n} is {x}."],
    "job": ["{n} works as a {x}.", "By profession, {n} is a {x}.", "{n} earns a living as a {x}."],
    "year": ["{n} was born in the year {x}.", "{n}'s year of birth is {x}.", "{n} came into the world in {x}."],
}
FORMAT_HINT = "Q: Where was Ada Lovelace born?\nA: London\n"  # shows the base model the one-word answer format in the context baseline
QS = {
    "city": ["Q: Where was {n} born?\nA:", "Q: Which city does {n} come from?\nA:"],
    "job": ["Q: What is {n}'s job?\nA:", "Q: What does {n} do for work?\nA:"],
    "year": ["Q: In what year was {n} born?\nA:", "Q: What is {n}'s birth year?\nA:"],
}


# cloze probes: a doc-style sentence cut before the fact; isolates "does recall work" from "does paraphrase work"
CLOZE = {r: [t.split(" {x}")[0] for t in ts] for r, ts in DOC.items()}


def make_people(rng, n):
    names = set()
    while len(names) < n:
        names.add(f"{(rng.choice(SYL) + rng.choice(SYL)).capitalize()} {''.join(rng.choice(SYL) for _ in range(3)).capitalize()}")
    return [{"name": nm, "city": rng.choice(CITIES), "job": rng.choice(JOBS), "year": str(rng.randint(1900, 1999))} for nm in sorted(names, key=lambda _: rng.random())]


def episode(rng, n_people, n_q, cloze=False):
    ppl = make_people(rng, n_people)
    lines = []
    for p in ppl:
        s = [rng.choice(DOC[r]).format(n=p["name"], x=p[r]) for r in DOC]
        rng.shuffle(s)
        lines.append(" ".join(s))
    qs = []
    for _ in range(n_q):
        p, r = rng.choice(ppl), rng.choice(list(QS))
        qs.append((rng.choice((CLOZE if cloze else QS)[r]).format(n=p["name"]), " " + p[r]))
    return lines, qs


# ---------- the learner graft
class FastMemory(nn.Module):
    def __init__(s, d_model, d_mem=256, d_hid=1024):
        super().__init__()
        s.norm = nn.LayerNorm(d_model)
        s.q, s.k, s.v = (nn.Linear(d_model, d_mem, bias=False) for _ in range(3))
        s.o = nn.Linear(d_mem, d_model, bias=False)
        nn.init.zeros_(s.o.weight)  # starts as a no-op on the frozen LM
        s.gate = nn.Linear(d_model, 1)  # per-token write strength: what is worth remembering
        nn.init.constant_(s.gate.bias, -3.0)  # low start: summed writes over correlated keys overshoot otherwise
        s.log_lr = nn.Parameter(torch.tensor(0.0))
        s.decay = nn.Parameter(torch.tensor(-6.0))  # forgetting
        s.W1 = nn.Parameter(torch.randn(d_mem, d_hid))  # keys are unit vectors, so this gives O(1) pre-activations
        s.W2 = nn.Parameter(torch.zeros(d_hid, d_mem))
        s.active = None  # memory state the read hook uses; None = LM untouched

    def init_state(s, B):
        return [s.W1.expand(B, -1, -1), s.W2.expand(B, -1, -1)]

    @staticmethod
    def recall(state, x):
        # /sqrt(d_hid): O(1) activations over 1024 units made the inner gradient step diverge
        return (F.gelu(x @ state[0]) / state[0].shape[-1] ** 0.5) @ state[1]

    def write(s, state, h, e, mask, train):
        """h: (B,T,d_model) frozen hidden states of the text being read, e: its token embeddings.
        One inner gradient step per chunk."""
        with torch.enable_grad():
            h = s.norm(h.float())
            # value = embedding of the next token: a clean token identity (tied unembedding), unlike the
            # layer hidden at that token, which reads as "current token is X" and predicts what follows X
            k, v = F.normalize(s.k(h), dim=-1), F.normalize(s.v(e.float()), dim=-1)  # unit targets keep inner steps bounded
            # store "context at t -> token at t+1", so a question's last token can recall the answer
            v = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], 1)
            mask = mask * torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], 1)
            lr = torch.sigmoid(s.gate(h)).squeeze(-1) * mask * s.log_lr.exp()
            keep = 1 - torch.sigmoid(s.decay)
            if not train:
                k, v, lr, keep = k.detach(), v.detach(), lr.detach(), keep.detach()
            for t in range(0, h.shape[1], CHUNK):
                m = mask[:, t:t + CHUNK]
                if m.sum() == 0:
                    continue
                if not train:
                    state = [w.detach().requires_grad_() for w in state]
                err = (s.recall(state, k[:, t:t + CHUNK]) - v[:, t:t + CHUNK]).pow(2).sum(-1)
                loss = (lr[:, t:t + CHUNK] * err).sum()  # per-token sum: a chunk mean made each write ~CHUNKx too weak
                g = torch.autograd.grad(loss, state, create_graph=train)
                state = [keep * w - gw for w, gw in zip(state, g)]
        return state if train else [w.detach() for w in state]

    def hook(s, module, inp, out):
        if s.active is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        q = F.normalize(s.q(s.norm(h.float())), dim=-1)
        r = s.recall(s.active, q)
        r = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)
        # scale the read to the token's own hidden size: raw recall was ~200x smaller than h and never got used
        h = h + (s.o(r) * h.float().pow(2).mean(-1, keepdim=True).sqrt()).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


# ---------- plumbing
def pad(seqs, pad_id, dev):
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad_id, device=dev)
    am = torch.zeros((len(seqs), T), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, :len(s)], am[i, :len(s)] = torch.tensor(s, device=dev), 1
    return ids, am


def segments(tok, lines):
    segs = [[]]
    for ln in lines:
        ids = tok(ln + "\n").input_ids
        if segs[-1] and len(segs[-1]) + len(ids) > SEG:
            segs.append([])
        segs[-1] += ids
    return segs


@torch.no_grad()
def read_hidden(model, mem, tok, docs, layer, bs=8):
    """Each doc is a list of segments read in separate forward passes; returns (B,T,d) layer and embedding streams + mask."""
    mem.active, dev = None, model.device
    flat = [(i, s) for i, segs in enumerate(docs) for s in segs]
    streams = [[] for _ in docs]
    for j in range(0, len(flat), bs):
        part = flat[j:j + bs]
        ids, am = pad([s for _, s in part], tok.pad_token_id, dev)
        hs = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
        both = torch.cat([hs[layer + 1], hs[0]], -1)
        for r, (i, s) in enumerate(part):
            streams[i].append(both[r, :len(s)])
    streams = [torch.cat(x) for x in streams]
    T = max(len(x) for x in streams)
    H = torch.zeros(len(docs), T, streams[0].shape[-1], device=dev, dtype=streams[0].dtype)
    mask = torch.zeros(len(docs), T, device=dev)
    for i, x in enumerate(streams):
        H[i, :len(x)], mask[i, :len(x)] = x, 1
    return *H.chunk(2, -1), mask


def qa(model, tok, qs, prefixes=None):
    """Teacher-forced loss on answer tokens. Correct = every answer token is the argmax (= greedy decode)."""
    seqs, labels = [], []
    for j, (p, a) in enumerate(qs):
        pre = prefixes[j] if prefixes else []
        pi, ai = pre + tok(p).input_ids, tok(a).input_ids
        seqs.append(pi + ai)
        labels.append([-100] * len(pi) + ai)
    ids, am = pad(seqs, tok.pad_token_id, model.device)
    lab, _ = pad(labels, -100, model.device)
    hs = model.model(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
    lab = lab[:, 1:]
    sel = lab != -100
    logits = model.lm_head(hs[sel]).float()  # vocab head only on answer tokens: full logits OOM on long contexts
    hit = torch.ones_like(lab, dtype=torch.bool)
    hit[sel] = logits.argmax(-1) == lab[sel]
    return F.cross_entropy(logits, lab[sel]), hit.all(1).float().sum().item()


def load(dtype, layer, dev):
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, dtype)).to(dev).eval()
    model.requires_grad_(False)
    mem = FastMemory(model.config.hidden_size).to(dev)
    model.model.layers[layer].register_forward_hook(mem.hook)
    return tok, model, mem


# ---------- train / eval
def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, mem = load(a.dtype, a.layer, dev)
    rng = random.Random(0)
    opt = torch.optim.AdamW(mem.parameters(), lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=a.dtype == "float16")
    out = Path(a.out); out.mkdir(exist_ok=True)
    log, t0, acc = open(out / "train.log", "a"), time.time(), 0.0
    for step in range(1, a.steps + 1):
        n = rng.randint(2, min(a.max_people, 4 + step // 40))  # curriculum: few people first
        eps = [episode(rng, n, a.q_per_ep, a.cloze) for _ in range(a.batch)]
        H, E, mask = read_hidden(model, mem, tok, [segments(tok, l) for l, _ in eps], a.layer)
        state = mem.write(mem.init_state(a.batch), H, E, mask, train=True)
        idx = torch.tensor([i for i, (_, q) in enumerate(eps) for _ in q], device=dev)
        mem.active = [w[idx] for w in state]
        loss, hits = qa(model, tok, [x for _, q in eps for x in q])
        mem.active = None
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        acc = 0.95 * acc + 0.05 * hits / len(idx)
        if step % 25 == 0 or step == 1:
            msg = f"step {step} loss {loss.item():.3f} acc~{acc:.3f} people {n} lr {mem.log_lr.exp().item():.3f} {time.time() - t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if step % 250 == 0 or step == a.steps:
            torch.save(mem.state_dict(), out / "graft.pt")
    evaluate(a, (tok, model, mem))


def show(model, tok, mem, qs, state, doc):
    for p, ans in qs:
        out = {}
        for cond in ("memory", "context"):
            ids = tok(p).input_ids if cond == "memory" else doc + tok(p).input_ids
            mem.active = state if cond == "memory" else None
            g = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
            out[cond] = tok.decode(g[0, len(ids):]).split("\n")[0]
        mem.active = None
        print(f"  {p.splitlines()[0]}  truth:{ans!r}  {out}", flush=True)


@torch.no_grad()
def evaluate(a, loaded=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, mem = loaded or load(a.dtype, a.layer, dev)
    if not loaded:
        mem.load_state_dict(torch.load(Path(a.out) / "graft.pt", map_location=dev))
    rng, res = random.Random(12345), {}
    for n in a.eval_people:
        tot = {"none": 0.0, "context": 0.0, "memory": 0.0}
        count = 0
        for _ in range(a.eval_eps):
            lines, qs = episode(rng, n, 20, a.cloze)
            segs = segments(tok, lines)
            mem.active = None
            tot["none"] += qa(model, tok, qs)[1]
            if sum(map(len, segs)) <= 12000:
                flat = [t for s in segs for t in s] + tok(FORMAT_HINT).input_ids
                tot["context"] += qa(model, tok, qs, [flat] * len(qs))[1]
            else:
                tot["context"] = float("nan")
            H, E, mask = read_hidden(model, mem, tok, [segs], a.layer)
            state = mem.write(mem.init_state(1), H, E, mask, train=False)
            torch.save(state, Path(a.out) / "memory_state.pt")  # the "frozen blob" on disk
            state = torch.load(Path(a.out) / "memory_state.pt", map_location=dev)
            mem.active = [w.expand(len(qs), -1, -1) for w in state]
            tot["memory"] += qa(model, tok, qs)[1]
            if count == 0:
                show(model, tok, mem, qs[:3], state, [t for s in segs for t in s] + tok(FORMAT_HINT).input_ids)
            mem.active = None
            count += len(qs)
        res[n] = {k: round(v / count, 3) for k, v in tot.items()}
        print(f"people {n}: {res[n]}", flush=True)
    # does a loaded memory damage ordinary language? (loss on text unrelated to the memory)
    text = ["The river flows slowly through the old town, past the market and the cathedral.",
            "To install the package, run the command and then restart your terminal session.",
            "Photosynthesis converts light energy into chemical energy stored in glucose."]
    plain = qa(model, tok, [("", " " + t) for t in text])[0].item()
    mem.active = [w.expand(len(text), -1, -1) for w in state]
    with_mem = qa(model, tok, [("", " " + t) for t in text])[0].item()
    mem.active = None
    res["generic_text_loss"] = {"plain": round(plain, 3), "with_memory": round(with_mem, 3)}
    print(res["generic_text_loss"])
    (Path(a.out) / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--out", default="run1")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--q-per-ep", type=int, default=8)
    ap.add_argument("--max-people", type=int, default=32)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--cloze", action="store_true")
    ap.add_argument("--eval-people", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--eval-eps", type=int, default=5)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
