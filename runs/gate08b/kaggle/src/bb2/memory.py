"""Outer-circle fast-weight memory (two-tier design, notes/decisions.md D4/D5).

Write path (same mechanism as run7, which the README's fixes 1-4 made work):
  keys   = normalized projection of the core's hidden at layer `write_layer` while reading (no memory active)
  values = normalized projection of the NEXT token's embedding
  one gated inner gradient step per CHUNK tokens on a 2-layer MLP whose weights are the memory.

Read paths (the two arms):
  "gate":  h <- h + g(h) * o(recall(q(h))) * rms(h)  at `read_layer`, g = learned sigmoid (control arm).
  "slots": in every full-attention layer listed in `slot_layers`, each query token gets one extra key/value
           pair built from its own memory readout; the pretrained attention softmax decides how much of it
           to use versus the ordinary context (main arm). Implemented by patching the attention's
           output combine, see slots.py.
"""
import torch, torch.nn as nn, torch.nn.functional as F


class FastMemory(nn.Module):
    def __init__(s, d_model, d_mem=256, d_hid=1024, chunk=16):
        super().__init__()
        s.chunk = chunk
        s.norm_w = nn.LayerNorm(d_model)  # write-side norm
        s.norm_r = nn.LayerNorm(d_model)  # read-side norm
        s.k = nn.Linear(d_model, d_mem, bias=False)
        s.v = nn.Linear(d_model, d_mem, bias=False)
        s.q = nn.Linear(d_model, d_mem, bias=False)
        s.wgate = nn.Linear(d_model, 1)
        nn.init.constant_(s.wgate.bias, -3.0)
        s.log_lr = nn.Parameter(torch.tensor(0.0))
        s.decay = nn.Parameter(torch.tensor(-6.0))
        s.W1 = nn.Parameter(torch.randn(d_mem, d_hid))
        s.W2 = nn.Parameter(torch.zeros(d_hid, d_mem))

    def init_state(s, B):
        return [s.W1.expand(B, -1, -1), s.W2.expand(B, -1, -1)]

    @staticmethod
    def recall(state, x):
        return (F.gelu(x @ state[0]) / state[0].shape[-1] ** 0.5) @ state[1]

    def write(s, state, h, e, mask, train):
        """h: (B,T,d) core hidden at write_layer for the read text; e: (B,T,d) token embeddings; mask (B,T)."""
        with torch.enable_grad():
            h = s.norm_w(h.float())
            k, v = F.normalize(s.k(h), dim=-1), F.normalize(s.v(e.float()), dim=-1)
            v = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], 1)
            mask = mask * torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], 1)
            lr = torch.sigmoid(s.wgate(h)).squeeze(-1) * mask * s.log_lr.exp()
            keep = 1 - torch.sigmoid(s.decay)
            if not train:
                k, v, lr, keep = k.detach(), v.detach(), lr.detach(), keep.detach()
            C = s.chunk
            for t in range(0, h.shape[1], C):
                m = mask[:, t:t + C]
                if m.sum() == 0:
                    continue
                if not train:
                    state = [w.detach().requires_grad_() for w in state]
                err = (s.recall(state, k[:, t:t + C]) - v[:, t:t + C]).pow(2).sum(-1)
                loss = (lr[:, t:t + C] * err).sum()
                g = torch.autograd.grad(loss, state, create_graph=train)
                state = [keep * w - gw for w, gw in zip(state, g)]
        return state if train else [w.detach() for w in state]

    def readout(s, state, h):
        """Normalized memory readout r (B,T,d_mem) for hidden states h (B,T,d_model)."""
        q = F.normalize(s.q(s.norm_r(h.float())), dim=-1)
        r = s.recall(state, q)
        return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)


class GateRead(nn.Module):
    """Control arm: residual injection with a learned per-token read gate."""

    def __init__(s, d_model, d_mem=256, gate_bias=-2.0):
        super().__init__()
        s.o = nn.Linear(d_mem, d_model, bias=False)
        nn.init.zeros_(s.o.weight)
        s.g = nn.Linear(d_model, 1)
        nn.init.zeros_(s.g.weight); nn.init.constant_(s.g.bias, gate_bias)

    def forward(s, h, r):
        hf = h.float()
        g = torch.sigmoid(s.g(F.layer_norm(hf, hf.shape[-1:])))
        s.last_gate = g.detach()
        return h + (g * s.o(r) * hf.pow(2).mean(-1, keepdim=True).sqrt()).to(h.dtype)
