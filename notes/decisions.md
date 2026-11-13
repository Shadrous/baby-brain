# Decision log

Format: ID, date, decision, why, alternatives rejected. Decided by the user in a grill session on 2026-11-13 unless marked "(Claude's call)".

## D1 (2026-11-13) Phase goal: synthetic proof
Prove memory-only recall reaches a set fraction of in-context recall on an invented world, with memory silent on unrelated text.
Why: cheap, measurable, settles whether the mechanism works before boxes or real corpora.
Rejected: real-corpus prototype (hard to measure), architecture bake-off as the goal, boxes/self-routing now.

## D2 Compute
200 premium Colab CU (≈15-17 A100 h) + Kaggle free (~30 GPU h/week). Kaggle for all development; Colab only for 4B.

## D3 Core: Qwen3.5 Base (Gated DeltaNet hybrid), 0.8B/2B iterate, 4B confirm
Why: pretrained with fast-weight (delta-rule) layers, i.e. trained on dynamic weights, contrary to the earlier assumption that lab models are not. Apache 2.0. 3:1 linear:full attention.
Rejected: LFM3-1.7B (no fast-weight layers, 1.7B, license threshold); purpose-built from scratch (a core trainable within budget, ~125M on ~2.5B tokens ≈ 4-5 A100 h, would be weaker than the 0.5B already judged too limited); head-to-head (2x cost).

## D4 Memory home: native baseline first, then two-tier
Step 1: persist Qwen3.5's own DeltaNet recurrent states as memory (no training). Step 2: separate outer fast-weight memory beside DeltaNet (inner circle = working context). Outer memory must beat the native baseline.
Rejected: native only; two-tier without baseline; replacing DeltaNet layers with Titans/ATLAS deep memory (most costly).

## D5 When to read
Main arm: outer memory enters full-attention layers as extra key/value slots; pretrained softmax decides relevance. Control arm: soft per-token sigmoid gate. Both trained with mixed right/foreign/no-memory batches + generic-text penalty. Explicit <open> action deferred to boxes phase.
Why: run7's read was unconditional and never trained with absent/foreign memory, which produced the 2.8→13.8 generic-loss damage.

## D6 Context architecture
Qwen3.5 hybrid counts for now. Alternatives (incl. unexplored) become a research track before a final decision. Track uses literature scan + Kaggle tests only, 0 Colab CU.

## D7 Pass bar
Memory-only ≥50% of in-context @32 people AND ≥25% @128, on the same core; generic-text loss with a foreign memory loaded ≤ plain +5%. Cloze AND paraphrase must each pass. Eventual goal >95%.
Kill/rethink (Claude's call, not objected): best arm <20% of in-context @32 after the full budget.

## D8 Test world
Add binding-hard cases (shared attributes, distractors), 2 multi-token relations, held-out templates, multi-hop. Multi-hop tracked, not gating. run7 world kept as fixed comparison set (Claude's call).

## D9 Trainables
Memory + read slots/gate + full (not low-rank) unfreeze of attention K/V/O and DeltaNet gates, with generic-text mixing. No LoRA. Full-weight only as a 0.8B ablation (4B full AdamW ≈64 GB > Colab A100 40 GB).

## D10 Code
Small package `bb2/`, per-run configs, results in `runs/<name>/` with CIs; `bb.py` untouched as run7 reference.

## D11 Eval rigor (Claude's call)
≥500 questions per cell, Wilson 95% CIs reported.
