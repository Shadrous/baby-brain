"""Native-state baseline (decisions.md D4, step 1): persist Qwen3.5's own Gated DeltaNet recurrent states.

Read a document, keep ONLY the per-layer DeltaNet recurrent state S (heads x d_k x d_v), throw away the
full-attention KV and the short-conv state, then ask questions in a fresh context with S injected as the
initial state of every DeltaNet layer. No training.

Modes:
  whole: the whole doc is read in one forward pass (attention layers see all of it while reading).
  seg:   the doc is read in SEG-token segments, each a separate forward pass; S carries across segments,
         attention KV does not. This is the "learning by reading over separate contexts" analogue of run7.

Implementation: the modeling module calls the global `torch_chunk_gated_delta_rule` (maybe swapped for a
hub/fla kernel). We wrap it; a forward pre-hook on each GatedDeltaNet tells the wrapper which layer runs.
Known simplification: the 3-token causal-conv history is not carried (questions start with empty conv state).
"""
import sys
import torch

from . import core, world


class Native:
    def __init__(s, model):
        s.mode, s.cur, s.state, s.captured = "off", None, None, {}
        s.layers = []
        mod = sys.modules[type(core.tm(model).layers[0]).__module__]
        s.mod, s.orig = mod, mod.torch_chunk_gated_delta_rule
        for i, L in enumerate(core.tm(model).layers):
            if hasattr(L, "linear_attn"):
                s.layers.append(i)
                L.linear_attn.register_forward_pre_hook(lambda m, a, i=i: setattr(s, "cur", i))
        mod.torch_chunk_gated_delta_rule = s.chunk
        if hasattr(mod, "torch_recurrent_gated_delta_rule"):
            s.orig_rec = mod.torch_recurrent_gated_delta_rule

    def chunk(s, query, key, value, g, beta, *args, initial_state=None, output_final_state=False, **kw):
        if s.mode == "off":
            return s.orig(query, key, value, g, beta, *args, initial_state=initial_state, output_final_state=output_final_state, **kw)
        if s.state is not None and initial_state is None:
            st = s.state[s.cur]
            initial_state = st.expand(query.shape[0], *st.shape[1:]).contiguous()
        out, fin = s.orig(query, key, value, g, beta, *args, initial_state=initial_state, output_final_state=True, **kw)
        if s.mode == "capture":
            s.captured[s.cur] = fin.detach()
        return out, (fin if output_final_state else None)

    @torch.no_grad()
    def read(s, model, segs, mode):
        """Returns {layer: state (1,H,dk,dv)} after reading segs (list of token-id lists)."""
        s.state, s.captured = None, {}
        s.mode = "capture"
        dev = model.device
        if mode == "whole":
            ids = torch.tensor([[t for sg in segs for t in sg]], device=dev)
            core.tm(model)(input_ids=ids)
        else:
            for sg in segs:
                core.tm(model)(input_ids=torch.tensor([sg], device=dev))
                s.state = dict(s.captured)
        st = dict(s.captured)
        s.mode, s.state = "off", None
        return st

    def inject(s, state):
        s.mode, s.state = ("inject", state) if state is not None else ("off", None)

    def nbytes(s, state):
        return sum(v.numel() * v.element_size() for v in state.values())


_NAT = {}


def get(model):
    if id(model) not in _NAT:
        _NAT[id(model)] = Native(model)
    return _NAT[id(model)]


@torch.no_grad()
def answer(model, tok, segs, qs, mode="whole", hint=None, bs=16, gen_k=3):
    from .evalbase import answer as plain_answer
    nat = get(model)
    state = nat.read(model, segs, mode)
    nat.inject(state)
    try:
        hits = plain_answer(model, tok, qs, None, bs)
        gen = {}
        if gen_k:
            outs = []
            for q in qs[:gen_k]:
                ids = torch.tensor([tok(q["prompt"], add_special_tokens=False).input_ids], device=model.device)
                outs.append({"prompt": q["prompt"], "truth": q["answer"], "kind": q["kind"],
                             "gen": greedy(model, ids, 8, tok)})
            gen = {"examples": outs, "state_MB": round(nat.nbytes(state) / 2**20, 2)}
    finally:
        nat.inject(None)
    return hits, gen


@torch.no_grad()
def greedy(model, ids, n, tok):
    """Greedy decode by full re-forward (no KV cache, so the injected native state is the only memory)."""
    out = ids
    for _ in range(n):
        nxt = model(input_ids=out).logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], 1)
    return tok.decode(out[0, ids.shape[1]:]).split("\n")[0]


@torch.no_grad()
def generic_loss(model, tok, modes, hint, n_people=32):
    """Mean token loss on unrelated text: plain vs with a foreign native state loaded (memory-quiet check)."""
    import random
    rng = random.Random(7)
    lines, _, _ = world.episode(rng, n_people, 1, split="test")
    segs = core.segments(tok, lines)
    nat = get(model)
    res = {}
    texts = world.GENERIC
    def loss():
        tot = 0.0
        for t in texts:
            ids = torch.tensor([tok(t, add_special_tokens=False).input_ids], device=model.device)
            tot += model(input_ids=ids, labels=ids).loss.item()
        return round(tot / len(texts), 4)
    res["plain"] = loss()
    for m in modes:
        nat.inject(nat.read(model, segs, m))
        res[f"native_{m}"] = loss()
        nat.inject(None)
    return res
