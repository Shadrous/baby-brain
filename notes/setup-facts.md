# Verified setup facts

## Qwen3.5 small models (checked 2026-11-13 from HF config.json)
Base checkpoints exist: Qwen/Qwen3.5-{0.8B,2B,4B}-Base. Architecture class Qwen3_5ForConditionalGeneration (multimodal wrapper), text model_type qwen3_5_text. Needs recent transformers (model card says main branch).

| | 0.8B | 2B | 4B |
|---|---|---|---|
| hidden | 1024 | 2048 | 2560 |
| layers | 24 (18 linear, 6 full) | 24 (18/6) | 32 (24/8) |
| full-attn heads / kv heads / head_dim | 8/2/256 | 8/2/256 | 16/4/256 |
| DeltaNet k heads × v heads, dim | 16×16, 128 | 16×16, 128 | 16×32, 128 |
| native state per memory (floats) | 18·16·128² ≈ 4.7M | ≈4.7M | 24·32·128² ≈ 12.6M |

Pattern: every 4th layer full attention (with output gate). Tied embeddings, vocab 248320. Short conv kernel 4 in linear layers.

## Compute (2026-11-13)
Colab CLI (`~/.local/bin/colab`), Google One Pro, 200 premium CU. Kaggle CLI 2.2.5 authenticated.
