"""Training-free hybrid box compression for Baby-Brain v3 (Phase 4 & Phase 6).

Compresses a disk-saved Qwen3.5 hybrid box along two orthogonal axes without ANY
per-document gradient descent or access to future queries:
  1. Attention KV (8 full-attention layers, 8.94 MB uncompressed):
     - Precision: fp16, int8 (per-head-per-token), int4 (packed group-32)
     - Slot eviction: retain in {1.0, 0.75, 0.50, 0.25, 0.125}, always keeping
       n_sink=4 initial tokens + n_tail=4 boundary tokens + top-K salient middle
       tokens scored by key/value norm ("kvnorm") or reading attention mass ("attn").
  2. DeltaNet State (24 linear-attention layers, 50.33 MB fp32 recurrent + 1.57 MB conv):
     - Modes: "fp32", "bf16", "fp16", "int8", "int4", "svd_r32_int8", "svd_r16_int8",
       "svd_r8_int8", "svd_r4_int8", "zero" (drop DeltaNet completely).

Every compressed box is genuinely serialized to disk (`torch.save`) with packed uint8/int8
tensors and decompressed strictly from disk at query time, so reported `file_bytes` and
`payload_bytes` reflect real persistent storage.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class CompressionConfig:
    name: str
    kv_bits: int = 16           # 16, 8, 4, or 0 (drop KV)
    kv_retain: float = 1.0      # fraction of prefix tokens to retain in (0, 1]
    kv_salience: str = "kvnorm" # "kvnorm" or "attn"
    kv_sink: int = 4
    kv_tail: int = 4
    dn_mode: str = "fp32"       # "fp32", "fp16", "bf16", "int8", "int4", "svd_r{R}_int8", "shared", "zero"
    conv_bits: int = 16         # 16, 8, or 0 (zero)


GENERIC_ANCHOR_MANUAL = (
    "# Manual: Tool Reference\n\n"
    "This manual specifies the execution pipeline for the command-line tool.\n"
    "Follow each rule carefully and output only the exact final result string.\n"
)


@torch.inference_mode()
def build_shared_dn_anchor(model: Any, tokenizer: Any, save_path: Path) -> Dict[str, Any]:
    """Build ONE tool-agnostic shared DeltaNet anchor state (0 marginal bytes per box)."""
    from .phase2a import split_prefix_suffix
    from .box import extract_box_state
    pref_txt, _, _ = split_prefix_suffix(tokenizer, GENERIC_ANCHOR_MANUAL, "Execute the command.", True)
    pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
    out = model(input_ids=pref_ids, use_cache=True)
    payload, stats = extract_box_state(out.past_key_values, prefix_len=int(pref_ids.shape[1]))
    # Keep ONLY the 24 linear layers in the shared anchor
    anchor_layers = {
        lp["idx"]: {
            "conv_states": lp["conv_states"],
            "recurrent_states": lp["recurrent_states"],
            "conv_kernel_size": lp["conv_kernel_size"],
        }
        for lp in payload["layers"]
        if lp["kind"] == "linear"
    }
    anchor = {"format": "baby_brain_v3_shared_dn_anchor_v1", "layers": anchor_layers}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(anchor, save_path)
    return {
        "anchor_path": str(save_path),
        "anchor_prefix_tokens": int(pref_ids.shape[1]),
        "anchor_file_bytes": int(os.path.getsize(save_path)),
    }


@torch.inference_mode()
def compute_prefix_attn_salience(model: Any, prefix_ids: torch.Tensor) -> Optional[Dict[int, torch.Tensor]]:
    """Compute true per-token attention mass received across prefix in the 8 attention layers."""
    prev_impl = getattr(model.config, "_attn_implementation", None)
    try:
        model.config._attn_implementation = "eager"
        out = model(input_ids=prefix_ids, use_cache=False, output_attentions=True)
        if not out.attentions:
            return None
        sal: Dict[int, torch.Tensor] = {}
        for l_idx, att in enumerate(out.attentions):
            if att is None:
                continue
            # att: [1, n_heads, L, L] -> sum attention received by each key token across heads & queries
            # Normalize by number of future queries that could attend to each position (causal bias correction)
            L = att.shape[-1]
            attn_mass = att[0].float().mean(dim=0).sum(dim=0)  # [L]
            denom = torch.arange(L, 0, -1, device=attn_mass.device, dtype=torch.float32)
            # Also weight attention from the last 16 tokens (summary/separator boundary)
            tail_mass = att[0, :, -min(16, L):, :].float().mean(dim=(0, 1))
            sal[l_idx] = (attn_mass / denom + 2.0 * tail_mass).detach().cpu()
        return sal if sal else None
    except Exception as e:
        print(f"[WARN] compute_prefix_attn_salience fallback ({e})", flush=True)
        return None
    finally:
        if prev_impl is not None:
            model.config._attn_implementation = prev_impl


# --- Quantization primitives (symmetric per-row / per-group, real packed storage) ---

def quantize_int8_lastdim(x: torch.Tensor) -> Dict[str, Any]:
    xf = x.float()
    max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(xf / scale.float()), -127, 127).to(torch.int8)
    return {"q": q.contiguous(), "scale": scale.contiguous()}


def dequantize_int8_lastdim(d: Dict[str, Any], out_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    q = d["q"].to(device=device, dtype=torch.float32)
    scale = d["scale"].to(device=device, dtype=torch.float32)
    return (q * scale).to(dtype=out_dtype)


def quantize_int4_grouped(x: torch.Tensor, group_size: int = 32) -> Dict[str, Any]:
    """Pack symmetric int4 [-7, 7] -> uint8 [0, 14] (2 values per byte), per-group fp16 scale."""
    orig_shape = tuple(x.shape)
    last_dim = orig_shape[-1]
    assert last_dim % group_size == 0 and last_dim % 2 == 0, f"last_dim={last_dim} incompatible with group_size={group_size}"
    xf = x.float().reshape(*orig_shape[:-1], last_dim // group_size, group_size)
    max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 7.0).to(torch.float16)
    q = torch.clamp(torch.round(xf / scale.float()), -7, 7).to(torch.int16) + 7  # [0..14]
    q_flat = q.reshape(*orig_shape).to(torch.uint8)
    hi = q_flat[..., 0::2]
    lo = q_flat[..., 1::2]
    packed = ((hi << 4) | lo).contiguous()
    return {
        "packed": packed,
        "scale": scale.squeeze(-1).contiguous(),
        "orig_shape": orig_shape,
        "group_size": group_size,
    }


def dequantize_int4_grouped(d: Dict[str, Any], out_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    packed = d["packed"].to(device)
    scale = d["scale"].to(device=device, dtype=torch.float32).unsqueeze(-1)
    orig_shape = d["orig_shape"]
    group_size = d["group_size"]
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 7
    lo = (packed & 0x0F).to(torch.int16) - 7
    unpacked = torch.stack([hi, lo], dim=-1).reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    return (unpacked.float() * scale).reshape(*orig_shape).to(dtype=out_dtype)


def compress_svd_int8(x: torch.Tensor, rank: int) -> Dict[str, Any]:
    """Truncated SVD of DeltaNet recurrent state [1, H, dk, dv] -> quantized int8 U and V."""
    # x: [1, H, dk, dv]
    xf = x.float()
    U, S, Vh = torch.linalg.svd(xf, full_matrices=False)
    r = min(rank, S.shape[-1])
    sqrt_s = torch.sqrt(S[..., :r].clamp(min=0.0))
    Ur = U[..., :, :r] * sqrt_s.unsqueeze(-2)     # [1, H, dk, r]
    Vr = Vh[..., :r, :] * sqrt_s.unsqueeze(-1)    # [1, H, r, dv]
    return {
        "kind": "svd_int8",
        "rank": r,
        "u": quantize_int8_lastdim(Ur.transpose(-1, -2)),  # quantize along dk
        "v": quantize_int8_lastdim(Vr),                    # quantize along dv
    }


def decompress_svd_int8(d: Dict[str, Any], device: torch.device) -> torch.Tensor:
    Ur = dequantize_int8_lastdim(d["u"], torch.float32, device).transpose(-1, -2)  # [1, H, dk, r]
    Vr = dequantize_int8_lastdim(d["v"], torch.float32, device)                    # [1, H, r, dv]
    return torch.matmul(Ur, Vr).contiguous()


def select_kv_indices(
    keys: torch.Tensor,
    values: torch.Tensor,
    retain: float,
    n_sink: int = 4,
    n_tail: int = 4,
    salience: str = "kvnorm",
    attn_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select token positions to retain (strictly sorted in original chronological order).

    keys/values: [1, n_kv_heads, L, head_dim]
    """
    L = int(keys.shape[2])
    if retain >= 0.999:
        return torch.arange(L, dtype=torch.long)

    target_k = max(n_sink + n_tail + 1, int(round(L * retain)))
    if target_k >= L:
        return torch.arange(L, dtype=torch.long)

    sink_end = min(n_sink, L)
    tail_start = max(sink_end, L - n_tail)
    mid_len = tail_start - sink_end
    need_mid = max(0, target_k - sink_end - (L - tail_start))

    if need_mid == 0 or mid_len <= 0:
        idx = list(range(sink_end)) + list(range(tail_start, L))
        return torch.tensor(idx, dtype=torch.long)

    if salience == "attn" and attn_scores is not None:
        scores = attn_scores[sink_end:tail_start].float()
    else:
        # Training-free salience: product of mean value L2 norm and key L2 norm across KV heads
        # Intuition: tokens with high-norm values & sharp keys carry high attention-output mass.
        k_mid = keys[0, :, sink_end:tail_start, :].float()
        v_mid = values[0, :, sink_end:tail_start, :].float()
        k_norm = k_mid.norm(dim=-1).mean(dim=0)
        v_norm = v_mid.norm(dim=-1).mean(dim=0)
        if salience == "vnorm":
            scores = v_norm
        else:
            scores = v_norm * k_norm

    topk_rel = torch.topk(scores, k=min(need_mid, mid_len), largest=True).indices
    mid_idx = sorted((topk_rel + sink_end).tolist())
    full_idx = list(range(sink_end)) + mid_idx + list(range(tail_start, L))
    return torch.tensor(full_idx, dtype=torch.long)


def _tensor_bytes_in_obj(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes_in_obj(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes_in_obj(v) for v in obj)
    return 0


def compress_box_file(
    src_box_path: Path,
    dst_box_path: Path,
    cfg: CompressionConfig,
    attn_salience_by_layer: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Compress a raw uncompressed box .pt file according to `cfg` and save to `dst_box_path`."""
    raw_payload = torch.load(src_box_path, map_location="cpu", weights_only=False)
    prefix_len = int(raw_payload["prefix_len"])
    comp_layers: List[Dict[str, Any]] = []
    retained_len = prefix_len

    for lp in raw_payload["layers"]:
        idx = lp["idx"]
        if lp["kind"] == "dynamic":
            k = lp["keys"]
            v = lp["values"]
            if cfg.kv_bits == 0:
                comp_layers.append({
                    "idx": idx,
                    "kind": "dynamic",
                    "mode": "drop",
                    "shape": tuple(k.shape),
                })
                retained_len = 0
                continue

            keep_idx = select_kv_indices(
                k, v,
                retain=cfg.kv_retain,
                n_sink=cfg.kv_sink,
                n_tail=cfg.kv_tail,
                salience=cfg.kv_salience,
                attn_scores=(attn_salience_by_layer.get(idx) if attn_salience_by_layer else None),
            )
            k_sel = k[:, :, keep_idx, :].contiguous()
            v_sel = v[:, :, keep_idx, :].contiguous()
            retained_len = int(k_sel.shape[2])

            if cfg.kv_bits == 16:
                comp_layers.append({
                    "idx": idx,
                    "kind": "dynamic",
                    "mode": "fp16",
                    "keys": k_sel.to(torch.float16),
                    "values": v_sel.to(torch.float16),
                })
            elif cfg.kv_bits == 8:
                comp_layers.append({
                    "idx": idx,
                    "kind": "dynamic",
                    "mode": "int8",
                    "keys": quantize_int8_lastdim(k_sel),
                    "values": quantize_int8_lastdim(v_sel),
                })
            elif cfg.kv_bits == 4:
                comp_layers.append({
                    "idx": idx,
                    "kind": "dynamic",
                    "mode": "int4",
                    "keys": quantize_int4_grouped(k_sel, group_size=32),
                    "values": quantize_int4_grouped(v_sel, group_size=32),
                })
            else:
                raise ValueError(f"Unsupported kv_bits={cfg.kv_bits}")

        elif lp["kind"] == "linear":
            if cfg.dn_mode == "shared":
                # ZERO bytes stored per box for DeltaNet! Uses ONE shared tool-agnostic anchor at load time.
                comp_layers.append({
                    "idx": idx,
                    "kind": "linear",
                    "shared_anchor": True,
                })
                continue
            # Conv states
            conv_out = {}
            for sk, sv in lp["conv_states"].items():
                if cfg.conv_bits == 0 or cfg.dn_mode == "zero":
                    conv_out[sk] = {"mode": "zero", "shape": tuple(sv.shape)}
                elif cfg.conv_bits == 8:
                    conv_out[sk] = {"mode": "int8", "data": quantize_int8_lastdim(sv)}
                else:
                    conv_out[sk] = {"mode": "fp16", "data": sv.to(torch.float16).contiguous()}

            # Recurrent states
            rec_out = {}
            for sk, sv in lp["recurrent_states"].items():
                dm = cfg.dn_mode
                if dm == "zero":
                    rec_out[sk] = {"mode": "zero", "shape": tuple(sv.shape)}
                elif dm == "fp32":
                    rec_out[sk] = {"mode": "fp32", "data": sv.to(torch.float32).contiguous()}
                elif dm == "fp16":
                    rec_out[sk] = {"mode": "fp16", "data": sv.to(torch.float16).contiguous()}
                elif dm == "bf16":
                    rec_out[sk] = {"mode": "bf16", "data": sv.to(torch.bfloat16).contiguous()}
                elif dm == "int8":
                    rec_out[sk] = {"mode": "int8", "data": quantize_int8_lastdim(sv)}
                elif dm == "int4":
                    rec_out[sk] = {"mode": "int4", "data": quantize_int4_grouped(sv, group_size=32)}
                elif dm.startswith("svd_r") and dm.endswith("_int8"):
                    rank = int(dm.split("_r")[1].split("_")[0])
                    rec_out[sk] = {"mode": "svd_int8", "data": compress_svd_int8(sv, rank=rank)}
                else:
                    raise ValueError(f"Unsupported dn_mode={dm}")

            comp_layers.append({
                "idx": idx,
                "kind": "linear",
                "conv_kernel_size": dict(lp["conv_kernel_size"]),
                "conv_states": conv_out,
                "recurrent_states": rec_out,
            })

    out_payload = {
        "format": "baby_brain_v3_compressed_box_v1",
        "config_name": cfg.name,
        "orig_prefix_len": prefix_len,
        "retained_kv_len": retained_len,
        "layers": comp_layers,
    }
    dst_box_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, dst_box_path)

    kv_bytes = sum(_tensor_bytes_in_obj(l) for l in comp_layers if l["kind"] == "dynamic")
    dn_bytes = sum(_tensor_bytes_in_obj(l) for l in comp_layers if l["kind"] == "linear")
    return {
        "config_name": cfg.name,
        "orig_prefix_len": prefix_len,
        "retained_kv_len": retained_len,
        "kv_tensor_bytes": int(kv_bytes),
        "dn_tensor_bytes": int(dn_bytes),
        "total_tensor_bytes": int(kv_bytes + dn_bytes),
        "file_bytes": int(os.path.getsize(dst_box_path)),
    }


def load_compressed_box(
    box_path: Path,
    model_config: Any,
    device: torch.device,
    model_dtype: torch.dtype,
    shared_dn_anchor: Optional[Dict[str, Any]] = None,
) -> Tuple[DynamicCache, int]:
    """Decompress a disk-saved compressed box strictly from disk into a fresh DynamicCache."""
    payload = torch.load(box_path, map_location="cpu", weights_only=False)
    cache = DynamicCache(config=model_config)
    retained_len = int(payload["retained_kv_len"])

    for lp in payload["layers"]:
        idx = lp["idx"]
        layer = cache.layers[idx]
        if lp["kind"] == "dynamic":
            mode = lp["mode"]
            if mode == "drop":
                sh = lp["shape"]
                layer.keys = torch.empty((1, sh[1], 0, sh[3]), dtype=model_dtype, device=device)
                layer.values = torch.empty((1, sh[1], 0, sh[3]), dtype=model_dtype, device=device)
            elif mode == "fp16":
                layer.keys = lp["keys"].to(device=device, dtype=model_dtype).contiguous()
                layer.values = lp["values"].to(device=device, dtype=model_dtype).contiguous()
            elif mode == "int8":
                layer.keys = dequantize_int8_lastdim(lp["keys"], model_dtype, device)
                layer.values = dequantize_int8_lastdim(lp["values"], model_dtype, device)
            elif mode == "int4":
                layer.keys = dequantize_int4_grouped(lp["keys"], model_dtype, device)
                layer.values = dequantize_int4_grouped(lp["values"], model_dtype, device)
            else:
                raise ValueError(f"Unknown dynamic mode: {mode}")
            layer.is_initialized = True
            layer.dtype = model_dtype
            layer.device = device

        elif lp["kind"] == "linear":
            layer.conv_states = {}
            layer.recurrent_states = {}
            layer.is_conv_states_initialized = {}
            layer.is_recurrent_states_initialized = {}
            layer.has_previous_state = {}

            if lp.get("shared_anchor"):
                assert shared_dn_anchor is not None, "Box uses shared_anchor but no shared_dn_anchor was provided!"
                al = shared_dn_anchor["layers"][idx]
                layer.conv_kernel_size = dict(al["conv_kernel_size"])
                for sk, sv in al["conv_states"].items():
                    layer.conv_states[sk] = sv.to(device=device, dtype=model_dtype).clone().contiguous()
                    layer.is_conv_states_initialized[sk] = True
                    layer.has_previous_state[sk] = True
                for sk, sv in al["recurrent_states"].items():
                    layer.recurrent_states[sk] = sv.to(device=device, dtype=torch.float32).clone().contiguous()
                    layer.is_recurrent_states_initialized[sk] = True
                layer.device = device
                continue

            layer.conv_kernel_size = dict(lp["conv_kernel_size"])

            for sk, cd in lp["conv_states"].items():
                m = cd["mode"]
                if m == "zero":
                    t = torch.zeros(cd["shape"], dtype=model_dtype, device=device)
                elif m == "int8":
                    t = dequantize_int8_lastdim(cd["data"], model_dtype, device)
                else:
                    t = cd["data"].to(device=device, dtype=model_dtype).contiguous()
                layer.conv_states[sk] = t
                layer.is_conv_states_initialized[sk] = True
                layer.has_previous_state[sk] = True

            for sk, rd in lp["recurrent_states"].items():
                m = rd["mode"]
                if m == "zero":
                    t = torch.zeros(rd["shape"], dtype=torch.float32, device=device)
                elif m in ("fp32", "fp16", "bf16"):
                    t = rd["data"].to(device=device, dtype=torch.float32).contiguous()
                elif m == "int8":
                    t = dequantize_int8_lastdim(rd["data"], torch.float32, device)
                elif m == "int4":
                    t = dequantize_int4_grouped(rd["data"], torch.float32, device)
                elif m == "svd_int8":
                    t = decompress_svd_int8(rd["data"], device)
                else:
                    raise ValueError(f"Unknown recurrent mode: {m}")
                layer.recurrent_states[sk] = t
                layer.is_recurrent_states_initialized[sk] = True
            layer.device = device

    return cache, retained_len
