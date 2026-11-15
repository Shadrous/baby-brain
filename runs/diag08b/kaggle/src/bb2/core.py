"""Model loading and answer scoring shared by all experiments."""
import torch, torch.nn.functional as F
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer

SEG = 512  # tokens per reading pass (as run7)


def load(name, dtype="float32", dev="cuda"):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(dev).eval()
    model.requires_grad_(False)
    return tok, model


def tm(model):
    """The text decoder (module with .layers), whatever wrapper AutoModelForCausalLM returns."""
    m = model.model
    return getattr(m, "language_model", m)


def segments(tok, lines, seg=SEG):
    segs = [[]]
    for ln in lines:
        ids = tok(ln + "\n", add_special_tokens=False).input_ids
        if segs[-1] and len(segs[-1]) + len(ids) > seg:
            segs.append([])
        segs[-1] += ids
    return segs


def pad(seqs, pad_id, dev, left=False):
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad_id, device=dev)
    am = torch.zeros((len(seqs), T), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        sl = slice(T - len(s), T) if left else slice(0, len(s))
        ids[i, sl], am[i, sl] = torch.tensor(s, device=dev), 1
    return ids, am


def build(tok, qs, prefixes=None):
    seqs, labels = [], []
    for j, q in enumerate(qs):
        pre = prefixes[j] if prefixes else []
        pi = pre + tok(q["prompt"], add_special_tokens=False).input_ids
        ai = tok(q["answer"], add_special_tokens=False).input_ids
        seqs.append(pi + ai)
        labels.append([-100] * len(pi) + ai)
    return seqs, labels


def score_logits(logits_fn, hs, lab):
    """hs: (B,T,d) hidden states aligned so hs[:, t] predicts lab[:, t]. Correct = all answer tokens are argmax."""
    sel = lab != -100
    logits = logits_fn(hs[sel]).float()
    hit = torch.ones_like(lab, dtype=torch.bool)
    hit[sel] = logits.argmax(-1) == lab[sel]
    return F.cross_entropy(logits, lab[sel]), hit.all(1)


def majority_from_people(ppl, qs):
    """Chance floor under binding-hard pools: guess the most common value of that relation in the episode."""
    out = []
    for q in qs:
        vals = [p[q["rel"]] for p in ppl if q["rel"] in p]
        mode = Counter(vals).most_common(1)[0][0] if vals else None
        out.append(mode is not None and " " + mode == q["answer"])
    return out
