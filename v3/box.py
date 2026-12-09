"""Native hybrid state box save/reload/ablation/compression for Qwen3.5 (DynamicCache).

Supports:
- Saving full hybrid state (8 full-attention KV DynamicLayers + 24 LinearAttentionLayer
  DeltaNet recurrent_states & conv_states) to disk and discarding raw manual text.
- Exact tensor-byte and file-byte accounting.
- Reloading from disk into a fresh DynamicCache with ablation/compression modes.
- Batched greedy decoding across arbitrary (box_path, suffix_text) pairs with dynamic
  active-batch compaction for high throughput on small GPUs (T4/L4).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache


def extract_box_state(cache: DynamicCache, prefix_len: int) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Serialize a Qwen3.5 DynamicCache into a pure CPU/tensor payload + exact byte stats."""
    layer_payloads: List[Dict[str, Any]] = []
    attn_kv_bytes = 0
    deltanet_rec_bytes = 0
    deltanet_conv_bytes = 0

    for idx, layer in enumerate(cache.layers):
        cls_name = type(layer).__name__
        if hasattr(layer, "keys") and hasattr(layer, "values") and not hasattr(layer, "recurrent_states"):
            k = layer.keys.detach().cpu().contiguous()
            v = layer.values.detach().cpu().contiguous()
            attn_kv_bytes += k.numel() * k.element_size() + v.numel() * v.element_size()
            layer_payloads.append({
                "idx": idx,
                "kind": "dynamic",
                "cls": cls_name,
                "keys": k,
                "values": v,
            })
        elif hasattr(layer, "recurrent_states") and hasattr(layer, "conv_states"):
            conv_dict = {}
            for sk, sv in layer.conv_states.items():
                if sv is not None:
                    t = sv.detach().cpu().contiguous()
                    deltanet_conv_bytes += t.numel() * t.element_size()
                    conv_dict[sk] = t
            rec_dict = {}
            for sk, sv in layer.recurrent_states.items():
                if sv is not None:
                    t = sv.detach().cpu().contiguous()
                    deltanet_rec_bytes += t.numel() * t.element_size()
                    rec_dict[sk] = t
            layer_payloads.append({
                "idx": idx,
                "kind": "linear",
                "cls": cls_name,
                "conv_states": conv_dict,
                "recurrent_states": rec_dict,
                "conv_kernel_size": dict(getattr(layer, "conv_kernel_size", {})),
            })
        else:
            raise RuntimeError(f"Unsupported cache layer {idx}: {cls_name} ({vars(layer).keys()})")

    payload = {
        "format": "baby_brain_v3_box_v1",
        "prefix_len": int(prefix_len),
        "n_layers": len(layer_payloads),
        "layers": layer_payloads,
    }
    stats = {
        "prefix_len": int(prefix_len),
        "attn_kv_bytes": int(attn_kv_bytes),
        "deltanet_recurrent_bytes": int(deltanet_rec_bytes),
        "deltanet_conv_bytes": int(deltanet_conv_bytes),
        "total_tensor_bytes": int(attn_kv_bytes + deltanet_rec_bytes + deltanet_conv_bytes),
    }
    return payload, stats


@torch.inference_mode()
def prefill_and_save_box(
    model: Any,
    prefix_ids: torch.Tensor,
    save_path: Path,
) -> Dict[str, Any]:
    """Run a single forward pass over prefix_ids, save the resulting hybrid box to disk."""
    assert prefix_ids.ndim == 2 and prefix_ids.shape[0] == 1, "Box prefill expects batch_size=1"
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=prefix_ids, use_cache=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ingest_ms = (time.perf_counter() - t0) * 1000.0

    payload, stats = extract_box_state(out.past_key_values, prefix_len=int(prefix_ids.shape[1]))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)
    stats["file_bytes"] = int(os.path.getsize(save_path))
    stats["ingest_ms"] = round(ingest_ms, 2)
    return stats


def _tile_batch(t: torch.Tensor, batch_size: int, device: torch.device, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    t = t.to(device)
    if batch_size == 1:
        return t.clone()
    reps = [batch_size] + [1] * (t.ndim - 1)
    return t.repeat(*reps).contiguous()


def load_box(
    box_path: Path,
    model_config: Any,
    device: torch.device,
    batch_size: int = 1,
    ablation: str = "full",
    model_dtype: Optional[torch.dtype] = None,
) -> Tuple[DynamicCache, int]:
    """Reload a saved box from disk into a fresh DynamicCache (zero raw text needed)."""
    assert ablation in ("full", "kv_only", "deltanet_only")
    payload = torch.load(box_path, map_location="cpu", weights_only=False)
    prefix_len = int(payload["prefix_len"])

    cache = DynamicCache(config=model_config)
    assert len(cache.layers) == len(payload["layers"]), (
        f"Layer count mismatch: {len(cache.layers)} vs {len(payload['layers'])}"
    )

    for lp in payload["layers"]:
        idx = lp["idx"]
        layer = cache.layers[idx]
        if lp["kind"] == "dynamic":
            kv_dtype = model_dtype if model_dtype is not None else lp["keys"].dtype
            if ablation == "deltanet_only":
                layer.keys = torch.empty(
                    (batch_size, lp["keys"].shape[1], 0, lp["keys"].shape[3]),
                    dtype=kv_dtype,
                    device=device,
                )
                layer.values = torch.empty(
                    (batch_size, lp["values"].shape[1], 0, lp["values"].shape[3]),
                    dtype=kv_dtype,
                    device=device,
                )
                layer.is_initialized = True
                layer.dtype = kv_dtype
                layer.device = device
            else:
                layer.keys = _tile_batch(lp["keys"], batch_size, device, dtype=kv_dtype)
                layer.values = _tile_batch(lp["values"], batch_size, device, dtype=kv_dtype)
                layer.is_initialized = True
                layer.dtype = kv_dtype
                layer.device = device
        elif lp["kind"] == "linear":
            conv_dtype = model_dtype if model_dtype is not None else None
            layer.conv_states = {}
            layer.recurrent_states = {}
            layer.is_conv_states_initialized = {}
            layer.is_recurrent_states_initialized = {}
            layer.has_previous_state = {}
            layer.conv_kernel_size = dict(lp["conv_kernel_size"])
            for sk, sv in lp["conv_states"].items():
                t = _tile_batch(sv, batch_size, device, dtype=conv_dtype)
                if ablation == "kv_only":
                    t.zero_()
                layer.conv_states[sk] = t
                layer.is_conv_states_initialized[sk] = True
                layer.has_previous_state[sk] = True
            for sk, sv in lp["recurrent_states"].items():
                # Keep recurrent state in fp32 as required by Qwen3.5 GatedDeltaNet
                t = _tile_batch(sv, batch_size, device, dtype=torch.float32)
                if ablation == "kv_only":
                    t.zero_()
                layer.recurrent_states[sk] = t
                layer.is_recurrent_states_initialized[sk] = True
            layer.device = device
        else:
            raise ValueError(f"Unknown layer kind: {lp['kind']}")

    return cache, prefix_len


def _compact_cache(cache: DynamicCache, keep_indices: List[int]) -> None:
    """In-place slice a batched DynamicCache along batch dim 0 to drop finished sequences."""
    idx_t = None
    for layer in cache.layers:
        if hasattr(layer, "keys") and not hasattr(layer, "recurrent_states"):
            if idx_t is None:
                idx_t = torch.tensor(keep_indices, dtype=torch.long, device=layer.keys.device)
            layer.keys = layer.keys.index_select(0, idx_t).contiguous()
            layer.values = layer.values.index_select(0, idx_t).contiguous()
        else:
            for sk in list(layer.conv_states.keys()):
                if idx_t is None:
                    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=layer.conv_states[sk].device)
                layer.conv_states[sk] = layer.conv_states[sk].index_select(0, idx_t).contiguous()
            for sk in list(layer.recurrent_states.keys()):
                if idx_t is None:
                    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=layer.recurrent_states[sk].device)
                layer.recurrent_states[sk] = layer.recurrent_states[sk].index_select(0, idx_t).contiguous()


@torch.inference_mode()
def generate_from_boxes_batch(
    model: Any,
    tokenizer: Any,
    items: List[Tuple[Path, str]],
    max_new_tokens: int,
    ablation: str = "full",
    cache_loader: Optional[Any] = None,
) -> Tuple[List[torch.Tensor], float, List[int]]:
    """Greedy decode from arbitrary (box_path, suffix_text) pairs (zero raw manual text).

    1. Prefills each item's suffix at bs=1 from its reloaded box (zero DeltaNet/conv1d
       left-padding distortion).
    2. Stacks all B post-suffix caches (left-padding full-attention KV only) and runs
       batched greedy decode with dynamic active-batch compaction as sequences hit EOS.
    """
    device = model.device
    model_dtype = model.dtype
    eos_id = tokenizer.eos_token_id
    B = len(items)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Step 1: Exact bs=1 suffix prefill for each (box_path, suffix_text)
    per_q_caches: List[DynamicCache] = []
    first_tokens: List[int] = []
    suff_lens: List[int] = []
    total_lens: List[int] = []

    for box_path, stxt in items:
        if cache_loader is not None:
            cache, pref_len = cache_loader(box_path, model.config, device, model_dtype)
        else:
            cache, pref_len = load_box(
                box_path, model.config, device=device, batch_size=1, ablation=ablation, model_dtype=model_dtype
            )
        suff_ids = tokenizer(stxt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        s_len = int(suff_ids.shape[1])
        suff_lens.append(s_len)

        # Effective KV prefix length from the first dynamic attention layer
        eff_pref = 0
        for lyr in cache.layers:
            if hasattr(lyr, "keys") and not hasattr(lyr, "recurrent_states"):
                eff_pref = int(lyr.keys.shape[2])
                break
        t_len = eff_pref + s_len
        total_lens.append(t_len)

        attn_mask = torch.ones((1, t_len), dtype=torch.long, device=device)
        cache_pos = torch.arange(eff_pref, eff_pref + s_len, device=device)
        out = model(
            input_ids=suff_ids,
            attention_mask=attn_mask,
            cache_position=cache_pos,
            past_key_values=cache,
            use_cache=True,
        )
        next_tok = int(out.logits[0, -1].argmax().item())
        first_tokens.append(next_tok)
        per_q_caches.append(out.past_key_values)

    # Step 2: Merge all B post-suffix caches into one batched DynamicCache
    max_total = max(total_lens)
    batched_cache = DynamicCache(config=model.config)
    for l_idx, b_layer in enumerate(batched_cache.layers):
        ref = per_q_caches[0].layers[l_idx]
        if hasattr(ref, "keys") and not hasattr(ref, "recurrent_states"):
            ks, vs = [], []
            for bi in range(B):
                k = per_q_caches[bi].layers[l_idx].keys
                v = per_q_caches[bi].layers[l_idx].values
                pad_n = max_total - k.shape[2]
                if pad_n > 0:
                    k_pad = torch.zeros((1, k.shape[1], pad_n, k.shape[3]), dtype=k.dtype, device=device)
                    v_pad = torch.zeros((1, v.shape[1], pad_n, v.shape[3]), dtype=v.dtype, device=device)
                    k = torch.cat([k_pad, k], dim=2)
                    v = torch.cat([v_pad, v], dim=2)
                ks.append(k)
                vs.append(v)
            b_layer.keys = torch.cat(ks, dim=0).contiguous()
            b_layer.values = torch.cat(vs, dim=0).contiguous()
            b_layer.is_initialized = True
            b_layer.dtype = ref.dtype
            b_layer.device = device
        else:
            b_layer.conv_states = {}
            b_layer.recurrent_states = {}
            b_layer.is_conv_states_initialized = {}
            b_layer.is_recurrent_states_initialized = {}
            b_layer.has_previous_state = {}
            b_layer.conv_kernel_size = dict(getattr(ref, "conv_kernel_size", {}))
            for sk in ref.conv_states:
                b_layer.conv_states[sk] = torch.cat(
                    [per_q_caches[bi].layers[l_idx].conv_states[sk] for bi in range(B)], dim=0
                ).contiguous()
                b_layer.is_conv_states_initialized[sk] = True
                b_layer.has_previous_state[sk] = True
            for sk in ref.recurrent_states:
                b_layer.recurrent_states[sk] = torch.cat(
                    [per_q_caches[bi].layers[l_idx].recurrent_states[sk] for bi in range(B)], dim=0
                ).contiguous()
                b_layer.is_recurrent_states_initialized[sk] = True
            b_layer.device = device

    del per_q_caches

    # Left-padded attention_mask & exact position_ids
    attn_mask = torch.zeros((B, max_total), dtype=torch.long, device=device)
    pos_ids = torch.zeros((B, 1), dtype=torch.long, device=device)
    for bi, t_len in enumerate(total_lens):
        attn_mask[bi, max_total - t_len :] = 1
        pos_ids[bi, 0] = t_len

    # Step 3: Batched greedy decode with dynamic compaction of finished rows
    generated: List[List[int]] = [[ft] for ft in first_tokens]
    active_orig_idx: List[int] = [bi for bi in range(B) if first_tokens[bi] != eos_id]
    if len(active_orig_idx) < B:
        if not active_orig_idx:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return [torch.tensor(g, dtype=torch.long) for g in generated], total_ms / max(1, B), suff_lens
        _compact_cache(batched_cache, active_orig_idx)
        keep_t = torch.tensor(active_orig_idx, dtype=torch.long, device=device)
        attn_mask = attn_mask.index_select(0, keep_t).contiguous()
        pos_ids = pos_ids.index_select(0, keep_t).contiguous()

    cur_ids = torch.tensor([first_tokens[bi] for bi in active_orig_idx], dtype=torch.long, device=device).unsqueeze(1)
    cur_cache_pos = max_total

    for _step in range(1, max_new_tokens):
        if not active_orig_idx:
            break
        cur_b = len(active_orig_idx)
        attn_mask = torch.cat([attn_mask, torch.ones((cur_b, 1), dtype=torch.long, device=device)], dim=1)
        out = model(
            input_ids=cur_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=torch.tensor([cur_cache_pos], device=device),
            past_key_values=batched_cache,
            use_cache=True,
        )
        batched_cache = out.past_key_values
        next_ids = out.logits[:, -1, :].argmax(dim=-1)
        next_list = next_ids.tolist()

        still_local: List[int] = []
        still_orig: List[int] = []
        for li, orig_i in enumerate(active_orig_idx):
            tok_id = next_list[li]
            generated[orig_i].append(tok_id)
            if tok_id != eos_id:
                still_local.append(li)
                still_orig.append(orig_i)

        if not still_local:
            break

        if len(still_local) < cur_b:
            _compact_cache(batched_cache, still_local)
            keep_t = torch.tensor(still_local, dtype=torch.long, device=device)
            attn_mask = attn_mask.index_select(0, keep_t).contiguous()
            pos_ids = pos_ids.index_select(0, keep_t).contiguous()
            next_ids = next_ids.index_select(0, keep_t)
            active_orig_idx = still_orig

        cur_ids = next_ids.unsqueeze(1)
        pos_ids = pos_ids + 1
        cur_cache_pos += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = total_ms / max(1, B)

    gen_tensors = [torch.tensor(g, dtype=torch.long) for g in generated]
    return gen_tensors, per_item_ms, suff_lens


@torch.inference_mode()
def generate_from_box_batch(
    model: Any,
    tokenizer: Any,
    box_path: Path,
    suffix_texts: List[str],
    max_new_tokens: int,
    ablation: str = "full",
    cache_loader: Optional[Any] = None,
) -> Tuple[List[torch.Tensor], float, List[int]]:
    """Convenience wrapper for multiple queries sharing the same box_path."""
    items = [(box_path, st) for st in suffix_texts]
    return generate_from_boxes_batch(
        model=model,
        tokenizer=tokenizer,
        items=items,
        max_new_tokens=max_new_tokens,
        ablation=ablation,
        cache_loader=cache_loader,
    )
