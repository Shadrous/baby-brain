"""Attention-slot read (main arm, decisions.md D5).

For each patched full-attention layer, every query token t gets ONE extra key/value pair built from its own
outer-memory readout r_t = recall(S, q_mem(h_t)). The memory key is position-free, so it is scored against the
query BEFORE RoPE. The pretrained softmax then splits probability mass between the ordinary context and the
memory slot:

    out_t = (Z_ctx * o_ctx + exp(s_mem) * v_mem) / (Z_ctx + exp(s_mem)),   Z_ctx = sum_j exp(s_tj)

computed stably in log space. A learned per-head bias (init -2) sets the prior on using memory.
When no memory is loaded the original attention forward runs untouched (exactly base behaviour).
"""
import sys
import torch, torch.nn as nn, torch.nn.functional as F
from types import MethodType


class SlotRead(nn.Module):
    def __init__(s, d_model, d_q, d_out, n_kv, head_dim, k_norm_weight, bias=-2.0, n_heads=None, n_cand=1):
        super().__init__()
        s.n_kv, s.hd, s.K, s.d_q = n_kv, head_dim, n_cand, d_q
        s.q = nn.Linear(d_model, n_cand * d_q, bias=False)  # n_cand candidate queries (lab-notebook 2026-11-20, top-K read)
        s.wk = nn.Linear(d_out, n_kv * head_dim, bias=False)
        s.wv = nn.Linear(d_out, n_kv * head_dim, bias=False)
        nn.init.normal_(s.wk.weight, std=d_out ** -0.5)
        nn.init.normal_(s.wv.weight, std=d_out ** -0.5)
        s.kn = nn.Parameter(k_norm_weight.detach().float().clone())
        s.v_scale = nn.Parameter(torch.tensor(1.0))
        s.bias = nn.Parameter(torch.full((n_heads,), bias))
        s.last_share = None
        s.last_r = None

    def kv(s, mem, state, h):
        """Memory slot keys/values. n_cand == 1: (B, kvH, T, hd). n_cand > 1: (B, kvH, T, K, hd), one slot per candidate
        query; the frozen attention then chooses among them (and the context) in one softmax."""
        hf = h.float()
        B, T, _ = hf.shape
        q = F.normalize(s.q(F.layer_norm(hf, hf.shape[-1:])).view(B, T, s.K, s.d_q), dim=-1)
        r = mem.recall(state, q.reshape(B, T * s.K, s.d_q)).view(B, T, s.K, -1)
        s.last_q_all, s.last_r_all = q, r  # (B,T,K,dq), (B,T,K,d_out); raw readouts for the retrieval loss
        s.last_q, s.last_r = q[:, :, 0], r[:, :, 0]  # candidate 0: what the single-read code paths use
        r = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)
        k = s.wk(r).view(B, T, s.K, s.n_kv, s.hd)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * s.kn
        v = s.wv(r).view(B, T, s.K, s.n_kv, s.hd) * s.v_scale
        k, v = k.permute(0, 3, 1, 2, 4), v.permute(0, 3, 1, 2, 4)  # (B, kvH, T, K, hd)
        if s.K == 1:
            return k[..., 0, :], v[..., 0, :]
        return k, v


def patch(attn, slot, ctl):
    """Replace attn.forward; ctl.mem / ctl.state decide whether memory is used."""
    mod = sys.modules[type(attn).__module__]
    orig = attn.forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kw):
        on = getattr(ctl, "row_on", None)  # entity memory: rows whose text names no stored subject read nothing
        if ctl.state is None or (on is not None and not bool(on.any())):
            return orig(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache, **kw)
        shp = hidden_states.shape[:-1]
        hs = (*shp, -1, self.head_dim)
        q, gate = torch.chunk(self.q_proj(hidden_states).view(*shp, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*shp, -1)
        q = self.q_norm(q.view(hs)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hs)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hs).transpose(1, 2)
        q0 = q
        cos, sin = position_embeddings
        q, k = mod.apply_rotary_pos_emb(q, k, cos, sin)
        g = self.num_key_value_groups
        kr, vr = mod.repeat_kv(k, g).float(), mod.repeat_kv(v, g).float()
        qf = q.float()
        sc = qf @ kr.transpose(2, 3) * self.scaling  # (B,H,T,S)
        T, S = sc.shape[-2:]
        causal = torch.ones(T, S, dtype=torch.bool, device=sc.device).tril(S - T)
        if attention_mask is not None and attention_mask.dim() == 4:
            if attention_mask.dtype == torch.bool:
                causal = causal & attention_mask[..., -T:, -S:]
            else:
                sc = sc + attention_mask[..., -T:, -S:].float()
        sc = sc.masked_fill(~causal, float("-inf"))
        lse = torch.logsumexp(sc, -1)  # (B,H,T)
        o = torch.softmax(sc, -1) @ vr
        km, vm = slot.kv(ctl.mem, ctl.state, hidden_states)
        if km.dim() == 4:  # one memory slot
            km, vm = mod.repeat_kv(km, g), mod.repeat_kv(vm, g)
            sm = (q0.float() * km).sum(-1) * self.scaling + slot.bias.view(1, -1, 1)
            if on is not None:
                sm = sm.masked_fill(~on.view(-1, 1, 1), float("-inf"))
            m = torch.maximum(lse, sm)
            wa, wm = (lse - m).exp(), (sm - m).exp()
            share = wm / (wa + wm)
            slot.last_share = share.detach()
            o = (1 - share).unsqueeze(-1) * o + share.unsqueeze(-1) * vm
        else:  # K candidate slots: softmax over [context, slot_1..slot_K]
            km, vm = km.repeat_interleave(g, dim=1), vm.repeat_interleave(g, dim=1)  # (B,H,T,K,hd)
            sm = torch.einsum("bhtd,bhtkd->bhtk", q0.float(), km) * self.scaling + slot.bias.view(1, -1, 1, 1)
            if on is not None:
                sm = sm.masked_fill(~on.view(-1, 1, 1, 1), float("-inf"))
            w = torch.softmax(torch.cat([lse.unsqueeze(-1), sm], -1), -1)  # (B,H,T,1+K)
            slot.last_share = (1 - w[..., 0]).detach()
            slot.last_cand = w[..., 1:].detach()  # per-candidate attention weight, for diagnostics
            o = w[..., :1] * o + torch.einsum("bhtk,bhtkd->bhtd", w[..., 1:], vm)
        o = o.transpose(1, 2).reshape(*shp, -1).to(hidden_states.dtype) * torch.sigmoid(gate)
        return self.o_proj(o), None

    attn.forward = MethodType(forward, attn)
