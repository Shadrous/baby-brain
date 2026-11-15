"""Addressability probe (lab-notebook 2026-11-14, D14 follow-up).

Even with direct supervision (--lam-addr) the memory query could not find the fact's key. Is the needed information
present in the frozen core's hidden states at all, and at which layers? For each (doc layer Ld, question layer Lq)
we fit a fresh linear query map and linear key map (LayerNorm -> 256-d, cosine, InfoNCE over ALL doc positions) on
frozen features from training episodes, then measure top-1 addressing on test episodes:
    target = position of the token before the answer's first token inside the person's own line (as in train.py).
--mlp also fits a 2-layer MLP key map (does a nonlinearity on the doc side recover the binding?).
Chance ~ 1/doc length (≈1/400 @8, 1/1500 @32).

  python -m bb2.addrprobe --out addrprobe
"""
import argparse, json, os, random, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

from . import world, core
from .train import fact_positions


@torch.no_grad()
def features(model, tok, eps, layers):
    """Doc hidden at `layers` (list of (T,d) per layer) and question hidden at the last prompt token."""
    tm = core.tm(model)
    out = []
    for lines, qs, _ in eps:
        flat = [t for ln in lines for t in tok(ln + "\n", add_special_tokens=False).input_ids]
        hs = tm(input_ids=torch.tensor([flat], device=model.device), output_hidden_states=True).hidden_states
        D = {L: hs[L + 1][0].half() for L in layers}
        fp = fact_positions(tok, [(lines, qs, None)])
        keep = [i for i, p in enumerate(fp) if p >= 0]
        prompts = [tok(qs[i]["prompt"], add_special_tokens=False).input_ids for i in keep]
        ids, am = core.pad(prompts, tok.pad_token_id, model.device)
        qh = tm(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
        last = am.sum(1) - 1
        Q = {L: qh[L + 1][torch.arange(len(keep)), last].half() for L in layers}
        out.append((D, Q, torch.tensor([fp[i] for i in keep], device=model.device)))
    return out


class Map(nn.Module):
    def __init__(s, d, k=256, mlp=False):
        super().__init__()
        s.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, k)) if mlp else \
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k, bias=False))

    def forward(s, x):
        return F.normalize(s.f(x.float()), dim=-1)


def fit_eval(tr, te, Ld, Lq, d, steps, mlp, temp=0.05):
    torch.manual_seed(0)
    fq, fk = Map(d).cuda(), Map(d, mlp=mlp).cuda()
    opt = torch.optim.AdamW(list(fq.parameters()) + list(fk.parameters()), lr=1e-3)
    rng = random.Random(0)
    for _ in range(steps):
        D, Q, P = tr[rng.randrange(len(tr))]
        loss = F.cross_entropy(fq(Q[Lq]) @ fk(D[Ld]).T / temp, P)
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for n, data in te.items():
            hit = tot = 0
            for D, Q, P in data:
                pred = (fq(Q[Lq]) @ fk(D[Ld]).T).argmax(-1)
                hit += (pred == P).sum().item(); tot += len(P)
            res[n] = round(hit / max(tot, 1), 4)
    return res, round(loss.item(), 3)


def main(a):
    out = Path(os.environ.get("BB_OUT", "runs")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    tok, model = core.load(a.model, "float16")
    if a.entity:
        res = entity_main(a, tok, model)
        (out / "entity.json").write_text(json.dumps(res, indent=1))
        return
    if a.native:
        res = native_main(a, tok, model)
        (out / "native.json").write_text(json.dumps(res, indent=1))
        return
    cfg = model.config.get_text_config()
    d = cfg.hidden_size
    layers = sorted(set(a.doc_layers + a.q_layers))
    rng = random.Random(1)
    t0 = time.time()
    tr = features(model, tok, [world.episode(rng, rng.randint(4, 32), 24, split="train", kinds=tuple(a.kinds))
                               for _ in range(a.train_eps)], layers)
    te = {n: features(model, tok, [world.episode(random.Random(77 + n + i), n, 40, split=a.test_split, kinds=tuple(a.kinds))
                                   for i in range(a.test_eps)], layers) for n in (8, 32)}
    print(f"features {time.time() - t0:.0f}s", flush=True)
    res = {}
    for mlp in (False, True) if a.mlp else (False,):
        for Lq in a.q_layers:
            for Ld in a.doc_layers:
                r, l = fit_eval(tr, te, Ld, Lq, d, a.steps, mlp)
                key = f"{'mlp' if mlp else 'lin'} Ld={Ld} Lq={Lq}"
                res[key] = r | {"train_loss": l}
                print(key, res[key], flush=True)
                (out / "addrprobe.json").write_text(json.dumps(res, indent=1))



# ---------- native addressing ceiling (no training)
@torch.no_grad()
def native_qk(model, tok, eps, layers):
    """Capture pre-RoPE, post-norm q (question, last prompt token) and k (doc, every position) of the full-attention
    layers via hooks on q_norm / k_norm. Returns per episode {L: (Qh (N,H,hd), Kd (T,kvH,hd))}, fact positions."""
    tm = core.tm(model)
    cap = {}
    hooks = []
    for L in layers:
        at = tm.layers[L].self_attn
        hooks.append(at.q_norm.register_forward_hook(lambda m, i, o, L=L: cap.__setitem__(("q", L), o.detach())))
        hooks.append(at.k_norm.register_forward_hook(lambda m, i, o, L=L: cap.__setitem__(("k", L), o.detach())))
    out = []
    for lines, qs, _ in eps:
        flat = [t for ln in lines for t in tok(ln + "\n", add_special_tokens=False).input_ids]
        tm(input_ids=torch.tensor([flat], device=model.device))
        K = {L: cap[("k", L)][0].float() for L in layers}  # (T, kvH, hd)
        fp = fact_positions(tok, [(lines, qs, None)])
        keep = [i for i, p in enumerate(fp) if p >= 0]
        prompts = [tok(qs[i]["prompt"], add_special_tokens=False).input_ids for i in keep]
        ids, am = core.pad(prompts, tok.pad_token_id, model.device)
        tm(input_ids=ids, attention_mask=am)
        last = am.sum(1) - 1
        Q = {L: cap[("q", L)][torch.arange(len(keep)), last].float() for L in layers}  # (N, H, hd)
        out.append((Q, K, torch.tensor([fp[i] for i in keep], device=model.device)))
    for h in hooks:
        h.remove()
    return out


def native_main(a, tok, model):
    cfg = model.config.get_text_config()
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    H, kvH = cfg.num_attention_heads, cfg.num_key_value_heads
    g = H // kvH
    res = {}
    for n in a.native_people:
        data = native_qk(model, tok, [world.episode(random.Random(500 + n + i), n, 40, split=a.test_split,
                                                    kinds=tuple(a.kinds)) for i in range(a.test_eps)], full)
        for L in full:
            hits = {off: torch.zeros(H) for off in (0, 1)}  # off 0: key before value, 1: the value token itself
            tot = 0
            for Q, K, P in data:
                sc = torch.einsum("nhd,thd->nht", Q[L], K[L].repeat_interleave(g, dim=1))  # (N,H,T)
                top = sc.argmax(-1)  # (N,H)
                for off in (0, 1):
                    hits[off] += (top == (P + off).unsqueeze(1)).float().sum(0).cpu()
                tot += len(P)
            for off in (0, 1):
                acc = hits[off] / max(tot, 1)
                best = int(acc.argmax())
                res[f"n{n} L{L} {'pre' if off == 0 else 'val'}"] = {"best_head": best, "best": round(acc[best].item(), 4),
                                                                   "top3": [round(x, 3) for x in acc.sort(descending=True).values[:3].tolist()]}
                print(f"[native n={n} L{L} {'pre' if off == 0 else 'val'}]", res[f"n{n} L{L} {'pre' if off == 0 else 'val'}"], flush=True)
    return res


# ---------- factored addressing: entity (name-token identity) x relation (within the matched person's line)
def ep_meta(tok, ep, k=2):
    """Per kept question (fact found): target position, own-line mask, name-match-line mask, entity stats.
    Entity match = the last k tokens of the name as tokenized in the question, found anywhere in the doc stream
    (token identity: what a name-keyed memory could store). Also a string-level match as a tokenization-free check."""
    lines, qs, _ = ep
    ids = [tok(ln + "\n", add_special_tokens=False).input_ids for ln in lines]
    off = [0]
    for x in ids:
        off.append(off[-1] + len(x))
    flat = [t for x in ids for t in x]
    T = len(flat)
    fp = fact_positions(tok, [(lines, qs, None)])
    keep = [i for i, p in enumerate(fp) if p >= 0]
    own, match, P, ent = [], [], [], []
    for i in keep:
        q = qs[i]
        e = tok(q["prompt"], add_special_tokens=False, return_offsets_mapping=True)
        s0 = q["prompt"].index(q["name"]); s1 = s0 + len(q["name"])
        nt = [t for t, (a, b) in zip(e.input_ids, e.offset_mapping) if a < s1 and b > s0][-k:]
        hit_lines = {next(l for l in range(len(lines)) if off[l + 1] > j)
                     for j in range(T - len(nt) + 1) if flat[j:j + len(nt)] == nt}
        str_lines = {l for l, ln in enumerate(lines) if q["name"] in ln}
        om = torch.zeros(T, dtype=torch.bool); om[off[q["line"]]:off[q["line"] + 1]] = True
        mm = torch.zeros(T, dtype=torch.bool)
        for l in hit_lines:
            mm[off[l]:off[l + 1]] = True
        own.append(om); match.append(mm); P.append(fp[i])
        ent.append({"tok_recall": q["line"] in hit_lines, "tok_lines": len(hit_lines), "tok_exact": hit_lines == {q["line"]},
                    "str_recall": q["line"] in str_lines, "str_lines": len(str_lines),
                    "line_len": off[q["line"] + 1] - off[q["line"]], "T": T})
    return {"own": torch.stack(own), "match": torch.stack(match), "P": torch.tensor(P), "ent": ent, "keep": keep}


def masked_top1(sc, P, masks):
    """sc (N,T) or (N,H,T) scores; returns {mask name: hits (H,) or scalar}."""
    out = {}
    for name, m in masks.items():
        mm = m if sc.dim() == 2 else m.unsqueeze(1)
        top = sc.masked_fill(~mm.to(sc.device), float("-inf")).argmax(-1)
        P_ = P.to(sc.device) if sc.dim() == 2 else P.to(sc.device).unsqueeze(1)
        out[name] = (top == P_).float().sum(0).cpu()
    return out


def entity_main(a, tok, model):
    cfg = model.config.get_text_config()
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    H, kvH = cfg.num_attention_heads, cfg.num_key_value_heads
    g = H // kvH
    d = cfg.hidden_size
    res = {}
    for kind in a.kinds:
        kinds = (kind,)
        # learned linear map (Ld, Lq), trained with all-position negatives and with own-line negatives
        rng = random.Random(1)
        tr_eps = [world.episode(rng, rng.randint(4, 32), 24, split="train", kinds=kinds) for _ in range(a.train_eps)]
        tr = features(model, tok, tr_eps, [a.ld, a.lq])
        tr_meta = [ep_meta(tok, ep) for ep in tr_eps]
        maps = {}
        for regime in ("all", "line"):
            torch.manual_seed(0)
            fq, fk = Map(d).cuda(), Map(d).cuda()
            opt = torch.optim.AdamW(list(fq.parameters()) + list(fk.parameters()), lr=1e-3)
            r2 = random.Random(0)
            for _ in range(a.steps):
                j = r2.randrange(len(tr))
                D, Q, P = tr[j]
                sc = fq(Q[a.lq]) @ fk(D[a.ld]).T / 0.05
                if regime == "line":
                    sc = sc.masked_fill(~tr_meta[j]["own"].cuda(), float("-inf"))
                loss = F.cross_entropy(sc, P)
                opt.zero_grad(); loss.backward(); opt.step()
            maps[regime] = (fq.eval(), fk.eval())
        for n in a.native_people:
            eps = [world.episode(random.Random(500 + n + i), n, 40, split=a.test_split, kinds=kinds) for i in range(a.test_eps)]
            metas = [ep_meta(tok, ep) for ep in eps]
            ent = [x for m in metas for x in m["ent"]]
            N = len(ent)
            r = {"n_q": N}
            for key in ("tok_recall", "tok_exact", "str_recall"):
                r[key] = round(sum(x[key] for x in ent) / max(N, 1), 3)
            for key in ("tok_lines", "str_lines", "line_len", "T"):
                r["mean_" + key] = round(sum(x[key] for x in ent) / max(N, 1), 1)
            # learned maps
            feats = features(model, tok, eps, [a.ld, a.lq])
            for regime, (fq, fk) in maps.items():
                hits = {"all": 0., "match": 0., "own": 0.}
                with torch.no_grad():
                    for (D, Q, P), m in zip(feats, metas):
                        T = D[a.ld].shape[0]
                        sc = fq(Q[a.lq]) @ fk(D[a.ld]).T
                        h = masked_top1(sc, P, {"all": torch.ones_like(m["own"]), "match": m["match"], "own": m["own"]})
                        for k_ in hits:
                            hits[k_] += h[k_].item()
                r[f"lin_{regime}"] = {k_: round(v / max(N, 1), 3) for k_, v in hits.items()}
            # native per-head q.k
            nat = native_qk(model, tok, eps, full)
            for L in full:
                hits = {k_: torch.zeros(H) for k_ in ("all", "match", "own")}
                for (Q, K, P), m in zip(nat, metas):
                    sc = torch.einsum("nhd,thd->nht", Q[L], K[L].repeat_interleave(g, dim=1))
                    h = masked_top1(sc, P, {"all": torch.ones_like(m["own"]), "match": m["match"], "own": m["own"]})
                    for k_ in hits:
                        hits[k_] += h[k_]
                r[f"nat_L{L}"] = {k_: round((v / max(N, 1)).max().item(), 3) for k_, v in hits.items()} | \
                                 {"head_own": int((hits["own"]).argmax())}
            # chance within own line
            r["chance_own"] = round(sum(1 / x["line_len"] for x in ent) / max(N, 1), 3)
            res[f"{kind} n{n}"] = r
            print(f"[entity {kind} n={n}]", json.dumps(r), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--doc-layers", type=int, nargs="+", default=[3, 7, 11, 15, 19, 23])
    ap.add_argument("--q-layers", type=int, nargs="+", default=[11, 15, 19, 23])
    ap.add_argument("--train-eps", type=int, default=150)
    ap.add_argument("--test-eps", type=int, default=6)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--mlp", action="store_true")
    ap.add_argument("--test-split", default="test", help="'train' = new people, seen templates")
    ap.add_argument("--kinds", nargs="+", default=["qa", "cloze"])
    ap.add_argument("--native", action="store_true", help="no-training ceiling: native pre-RoPE q.k per head")
    ap.add_argument("--native-people", type=int, nargs="+", default=[8, 32])
    ap.add_argument("--entity", action="store_true", help="factored addressing: name-token entity match x relation in line")
    ap.add_argument("--ld", type=int, default=15)
    ap.add_argument("--lq", type=int, default=23)
    ap.add_argument("--out", default="addrprobe")
    main(ap.parse_args())

