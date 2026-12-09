"""Outer-circle fast-weight memories (two-tier design, notes/decisions.md D4/D5) and the gate read arm.

Two write rules share one interface (init_state, write, recall, readout, gate_values, d_q, d_out):

FastMemory (run7 rule, "mlp"): a 2-layer MLP whose weights are the memory. While reading, every CHUNK tokens
  it takes `inner_steps` gated gradient steps on ||MLP(k_t) - v_t||^2 (optionally with Titans-style momentum).
  keys = normalized projection of the core's write-layer hidden; values = normalized projection of the
  NEXT token's embedding.

LinearDeltaMemory ("delta"): multi-head matrix memory S_h (d_k x d_v) updated by the exact gated delta rule
  per token, S <- a_t S + beta_t k_t (v_t - S^T k_t)^T, i.e. each token overwrites what its key currently
  retrieves (DeltaNet). Computed with the chunked form from transformers' Qwen3.5 implementation, so it is
  differentiable without an unrolled inner optimizer. Capacity for exact recall ~ d_k near-orthogonal keys
  per head. Storage-diagnostic motivation: notes/lab-notebook.md 2026-11-14.

Read paths: GateRead below (control arm) and slots.SlotRead (main arm).
"""
import torch, torch.nn as nn, torch.nn.functional as F


class FastMemory(nn.Module):
    kind = "mlp"

    def __init__(s, d_model, d_mem=256, d_hid=1024, chunk=16, inner_steps=1, momentum=0.0):
        super().__init__()
        s.chunk, s.inner_steps, s.momentum = chunk, inner_steps, momentum
        s.d_q = s.d_out = d_mem
        s.norm_w = nn.LayerNorm(d_model)
        s.norm_r = nn.LayerNorm(d_model)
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

    def keys_values(s, h, e):
        h = s.norm_w(h.float())
        k, v = F.normalize(s.k(h), dim=-1), F.normalize(s.v(e.float()), dim=-1)
        return h, k, v

    def gate_values(s, h_normed):
        return torch.sigmoid(s.wgate(h_normed)).squeeze(-1)

    def values(s, e):
        """Normalized stored-value vectors for token embeddings e (..., d_model) -> (..., d_out)."""
        return F.normalize(s.v(e.float()), dim=-1)

    def norm_readout(s, r):
        return F.normalize(r, dim=-1)

    def norm_key(s, x):
        return F.normalize(x, dim=-1)

    def write(s, state, h, e, mask, train):
        """h: (B,T,d) core hidden at write_layer for the read text; e: (B,T,d) token embeddings; mask (B,T)."""
        with torch.enable_grad():
            h, k, v = s.keys_values(h, e)
            v = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], 1)
            mask = mask * torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], 1)
            gate = s.gate_values(h) * mask
            s.last_gate_mean = (gate.sum() / mask.sum().clamp(min=1))
            lr = gate * s.log_lr.exp()
            keep = 1 - torch.sigmoid(s.decay)
            if not train:
                k, v, lr, keep = k.detach(), v.detach(), lr.detach(), keep.detach()
            C = s.chunk
            mom = None
            for t in range(0, h.shape[1], C):
                m = mask[:, t:t + C]
                if m.sum() == 0:
                    continue
                for _ in range(s.inner_steps):
                    if not train:
                        state = [w.detach().requires_grad_() for w in state]
                    err = (s.recall(state, k[:, t:t + C]) - v[:, t:t + C]).pow(2).sum(-1)
                    loss = (lr[:, t:t + C] * err).sum()
                    g = torch.autograd.grad(loss, state, create_graph=train)
                    if s.momentum > 0:
                        mom = g if mom is None else [s.momentum * mo + gw for mo, gw in zip(mom, g)]
                        g = mom
                    state = [keep * w - gw for w, gw in zip(state, g)]
        return state if train else [w.detach() for w in state]

    def query(s, h):
        return F.normalize(s.q(s.norm_r(h.float())), dim=-1)

    def readout(s, state, h):
        r = s.recall(state, s.query(h))
        return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)


def _delta_rule():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    return m.torch_chunk_gated_delta_rule


class LinearDeltaMemory(nn.Module):
    kind = "delta"

    def __init__(s, d_model, heads=4, d_k=512, d_v=256, beta_bias=-1.0, lookahead=False, look_src="hidden", write_rule="delta"):
        super().__init__()
        s.H, s.dk, s.dv = heads, d_k, d_v
        s.write_rule = write_rule  # "delta" (erase what the key retrieves, then write) or "additive" (no erase)
        s.lookahead, s.look_src = lookahead, look_src
        if lookahead:  # key also sees the stored value's own position (write is offline, so t+1 is available)
            s.k2 = nn.Linear(d_model, heads * d_k, bias=False)
            nn.init.zeros_(s.k2.weight)  # starts as the plain key
            if look_src == "embed":  # the value token's EMBEDDING: its type, without the context before it
                s.norm_e = nn.LayerNorm(d_model)
        s.d_q, s.d_out = heads * d_k, heads * d_v
        s.norm_w = nn.LayerNorm(d_model)
        s.norm_r = nn.LayerNorm(d_model)
        s.k = nn.Linear(d_model, heads * d_k, bias=False)
        s.v = nn.Linear(d_model, heads * d_v, bias=False)
        s.q = nn.Linear(d_model, heads * d_k, bias=False)
        s.wgate = nn.Linear(d_model, heads)  # per-head beta (write strength)
        nn.init.constant_(s.wgate.bias, beta_bias)
        s.log_decay = nn.Parameter(torch.full((heads,), -9.0))  # per-token forgetting a = exp(-exp(log_decay))
        s.chunk_fn = None

    def init_state(s, B):
        return [torch.zeros(B, s.H, s.dk, s.dv, device=s.k.weight.device)]

    def _heads(s, x, d):
        return x.view(*x.shape[:-1], s.H, d)

    def look_in(s, hn, e):
        """Input of k2 at each position t: the value token's (t+1) normed hidden state (look_src=hidden) or normed
        embedding (look_src=embed). Zero at the last position."""
        x = s.norm_e(e.float()) if s.look_src == "embed" else hn
        return torch.cat([x[..., 1:, :], torch.zeros_like(x[..., :1, :])], -2)

    def _keys(s, hn, e=None):
        """Key for the value stored at t+1: from h_t, plus (lookahead) the value token itself, which carries the
        value's type (a city vs a year) when the context before it does not (lab-notebook 2026-11-15 / 2026-11-20)."""
        x = s.k(hn)
        if s.lookahead:
            x = x + s.k2(s.look_in(hn, e))
        return F.normalize(s._heads(x, s.dk), dim=-1)

    def keys_values(s, h, e):
        h = s.norm_w(h.float())
        k = s._keys(h, e)
        v = F.normalize(s._heads(s.v(e.float()), s.dv), dim=-1)
        return h, k.flatten(-2), v.flatten(-2)

    def gate_values(s, h_normed):
        return torch.sigmoid(s.wgate(h_normed)).mean(-1)

    def values(s, e):
        return F.normalize(s._heads(s.v(e.float()), s.dv), dim=-1).flatten(-2) / s.H ** 0.5

    def norm_readout(s, r):
        return F.normalize(s._heads(r, s.dv), dim=-1).flatten(-2) / s.H ** 0.5

    def norm_key(s, x):
        return F.normalize(s._heads(x, s.dk), dim=-1).flatten(-2) / s.H ** 0.5

    def write(s, state, h, e, mask, train):
        if s.chunk_fn is None:
            s.chunk_fn = _delta_rule()
        with torch.set_grad_enabled(train):
            hn = s.norm_w(h.float())
            k = s._keys(hn, e)
            v = F.normalize(s._heads(s.v(e.float()), s.dv), dim=-1)
            v = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], 1)
            mask = mask * torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], 1)
            beta = torch.sigmoid(s.wgate(hn)) * mask.unsqueeze(-1)  # (B,T,H)
            s.last_gate_mean = beta.mean(-1).sum() / mask.sum().clamp(min=1)
            if s.write_rule == "additive":
                # S = S0 + sum_t beta_t k_t v_t^T: no erase term, so a later similar key cannot overwrite an earlier
                # fact and the result does not depend on write order (lab-notebook 2026-11-20, erase-ambig). No decay.
                S = state[0] + torch.einsum("bthk,bthv,bth->bhkv", k, v, beta)
                return [S] if train else [S.detach()]
            g = (-s.log_decay.exp()).view(1, 1, -1) * mask.unsqueeze(-1)  # log decay, 0 on padding
            _, S = s.chunk_fn(k, k, v, g=g.expand_as(beta).contiguous(), beta=beta, initial_state=state[0],
                              output_final_state=True, use_qk_l2norm_in_kernel=False)
        return [S] if train else [S.detach()]

    def recall(s, state, x):
        """x: (B,T,H*d_k) query (normalized per head here). Returns (B,T,H*d_v)."""
        q = F.normalize(s._heads(x, s.dk), dim=-1)
        return torch.einsum("bthk,bhkv->bthv", q, state[0]).flatten(-2)

    def query(s, h):
        return s.q(s.norm_r(h.float()))

    def readout(s, state, h):
        r = s.recall(state, s.query(h))
        return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)


def make_memory(a, d_model):
    if a.mem == "entity":
        from .entity import EntityMemory
        return EntityMemory(d_model, a.heads, a.d_k, a.d_v, getattr(a, "beta_bias", -1.0), getattr(a, "lookahead", False),
                            getattr(a, "look_src", "hidden"), getattr(a, "write_rule", "delta"))
    if a.mem == "delta":
        return LinearDeltaMemory(d_model, a.heads, a.d_k, a.d_v, getattr(a, "beta_bias", -1.0))
    return FastMemory(d_model, a.d_mem, a.d_hid, a.chunk, a.inner_steps, a.momentum)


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
