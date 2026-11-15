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

## D12 (2026-11-14) Fix the write before scaling to 4B (user decision)
Why: storage diagnostic showed self-retrieval with exact write keys at 16-28% (1-4 people) falling to ≈0 (64-128); QA recall tracks it. A bigger core cannot fix storage. Colab CU stay reserved.
Plan: screen write rules on Kaggle (slot arm, 800 steps, curriculum to 48 people by step ≈530, then storage curve + 100-per-kind QA eval at 8/32): mlp (reference), mlp + 3 inner steps + momentum 0.9 (Titans), linear delta-rule memory 4 heads × 512×256, delta 8 heads × 256×128 + write-gate sparsity 0.5. Wide MLP (512×4096) dropped: OOM on T4 at batch 4 (Claude's call).

## D13 (2026-11-14) — Supervise the memory path directly
All four write-rule screens (mlp, mlp 3-step+momentum, delta 4×512, delta 8×256+sparse) gave ~0 memory recall at 800 steps,
and the storage diagnostic shows the write strength collapsing during training (delta β 0.27 → 0.02–0.07; self-retrieval
0.54 → 0.03 @8). So the problem is not the write rule's capacity but the training signal. Add a dense InfoNCE retrieval loss on
the slot readout (answer positions, doc-token negatives) and screen it on delta4 with default and raised β init.
Swapping the write rule stays open until this is measured. Rejected for now: a pure self-retrieval (autoencoding) loss on all
tokens, because it would train storage of filler, not the question→fact mapping we need.

## D14 (2026-11-14) — Supervised addressing as an upper-bound probe, then label-free distillation
Retrieval loss (D13) fixed storage (ans_doc ≈ .22–.30 flat from 1 to 128 people) but not QA. The read-path probe shows the
query does not find the right person's key (own vs foreign memory margin +.17 @8, +.03 @32). Test the ceiling of the read path
by supervising addressing with known fact positions. If the bar moves, replace the labels with distillation from the
in-context teacher's attention (question tokens → doc tokens at the full-attention layers). That is self-supervised and
general, and it is a candidate paper contribution ("context-to-memory attention distillation"). If it does not move, the
bottleneck is the LM's use of the slot (share ~3%), and the next lever is the read integration (the bias prior / targeted unfreeze).

## D15 (2026-11-15) — Drop "native q/k as memory keys"; factor addressing into entity × relation
The native-attention probe (lab notebook 2026-11-15) shows that single-step native q·k from the question finds the fact at
≤.23 @8 on cloze (mostly template matching) and ~0 on qa, below the learned linear map (.49 / .23). In context, the model addresses
compositionally (name match, then relation within the matched span), and one query per layer can't reproduce that. So the
bridge "memory = compressed native KV" (context-arch-track C1) is dropped as the key design. Next: measure, without training,
(a) entity matching by token identity across all people and (b) relation choice restricted to the own line. If both are
high, build an entity-keyed two-stage memory (name-token keys that select a person's slot block, then a relation query within
it). Rejected: distilling the teacher's attention into a single query (D14's follow-up), since the teacher's attention itself
is multi-step and has no single-query form.

## D16 (2026-11-15) — Entity-keyed two-stage memory
The factored probe (lab notebook 2026-11-15) gives name-token entity recall 1.00 and within-own-line relation top-1 1.00
(learned linear, seen templates) at both 8 and 32 people. The same learned map over all positions gets .10–.43. So the memory is
restructured: blocks keyed by the owning entity's name tokens (exact identity), with a learned relation read inside the block.
Ownership in the synthetic world is resolved by majority mention, a stated limitation (real text needs subject/coreference
detection). Before building, check the relation stage on held-out templates. If it drops well below ~.8, the relation query
needs paraphrase-robust training (more templates, or relation supervision from the in-context teacher).

## D17 (2026-11-15) — Confirm with the full pre-registered eval before anything else
The entity-keyed memory passes the bar on the screen (lab notebook 2026-11-15). Next: retrain the same config (800 steps,
save and download the checkpoint) and run the full D7 eval (20 episodes × 75 q, v2 + run7 worlds, 8/32/128). Only if it holds
do we move on to the >95% goal (post-answer share decay, two-hop reads, more templates for the relation query) and to
removing the synthetic conveniences (subject detection without majority mention).

## D18 (2026-11-15) — Phase 2 bar met by the entity-keyed memory; next target is the >95% goal and the caveats
Full pre-registered eval (runs/ent-full) passes every bar cell: memory/context qa 1.12 @32, 1.33 @128; cloze .91 @32, 1.34 @128;
generic ratio 1.000; foreign memory = base. Memory is flat in people (.84–.86 qa), context decays.
Next, in order: (1) cloze relation stage (train with both negative sets / more templates) to lift .73–.79 toward .95;
(2) post-answer read decay for clean generation; (3) two-hop reads (chain entity lookups); (4) subject detection without the
majority-mention shortcut. Freeze runs/ent-full/graft.pt as the phase-2 reference checkpoint.
