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

## D19 (2026-11-15) — Keep the extra train templates; next is a city confusion analysis, then a targeted fix
More/colliding train templates lifted job and street to ~1.00 (runs/scr-tmpl) without hurting the bar or generic loss; keep
`--more-templates` on. City is now the single blocker (cloze .03, qa .46). Before changing anything, run an eval-only
confusion analysis on runs/scr-tmpl/graft.pt (wrong answer = same person's other relation / other person's city / no memory
value), plus a check of the context arm's qa:job scoring. The fix depends on which: interference → relation-contrastive loss
within the person block; silent memory on cue-after-value stems → train templates with the cue after the value.

## D20 (2026-11-15) — Lookahead keys for relation confusions; report a case-insensitive score next to the strict one
Diagnosis (runs/diag-tmpl): city and employer errors are relation confusions within the correct person (city→year,
employer→job), caused by keys computed before the value from contexts that do not name the relation. Fix: keys also see
the value token (`--lookahead`). The in-context baseline loses job questions to capitalization under the strict scorer;
both arms now also get a case-insensitive score (`:cf`). The pre-registered bar keeps the strict score; the paper reports both
and states the correction.

## D21 (2026-11-17) — Do not adopt lookahead keys; report `:cf` qa ratios alongside the strict bar
runs/scr-look: lookahead lifts city partly (qa .46→.69) but loses cloze job (1.00→~.5); totals are flat within noise. Keep
scr-tmpl (`--more-templates`, no lookahead) as the best screen config. The context arm's `:cf` qa is .13–.16 above strict,
so the paper reports memory/context qa with both scores (32 people: strict 1.14, `:cf` .94). Next fix for city↔year and
employer↔job: the relation-contrastive loss within the person block planned in D19 (push the stored key for one relation away
from the other relations of the same person), screened against scr-tmpl.

## D22 (2026-11-17) — Drop the relation-contrastive loss; scr-tmpl stays the best config
runs/scr-rel: the relation loss trains to ~0 but held-out city drops to ~0 (answered with the year) and qa employer to ~.4;
memory cloze/qa fall .08–.20 below scr-tmpl. Negative result, kept for the paper (it shows the confusion is a
held-out-template generalization problem, not missing capacity or missing supervision on train). Do not use `--lam-rel` or
`--lookahead` by default (the code stays, off by default). Best config remains scr-tmpl: entity, layer 15, 3 reads, d_k 128,
`--more-templates`.

## D23 (2026-11-20) — City↔year is erasure (~1/4) plus a train-template confound (most of the rest)
runs/erase-tmpl: city–year keys have cosine .71 (others ≤ .30); oracle reads show order-dependent overwriting (the later
write wins), and real-query reads lose much more than the oracle. The train templates put "in {x}" only before years, so
the held-out city template "was born in {x}" is mapped to year. Next screen: train templates with cities after "in"
(still disjoint from test) + lookahead keys from the value token's embedding; then a non-overwriting block write if erasure
remains.

## D24 (2026-11-20) — Adopt the ambiguous-cue train templates; lookahead stays off; next fix qa employer
runs/scr-ambig: memory cloze .97/.93/.90 (from .80/.84/.80), qa .86/.90/.90; held-out cloze city ~0 → .74–1.00. The
embedding lookahead (scr-ambig-look) helps qa city but hurts cloze year and is not better in total. New best config:
scr-tmpl + `--ambig-templates`. Open: qa employer dropped to .6–.8; run the erase diagnostic on runs/scr-ambig/graft.pt
(employer↔job keys, remaining city↔year erasure) before changing the job/employer templates.

## D25 (2026-11-20) — Remaining errors: city/year = erasure at write; qa employer = "Where" question confound
runs/erase-ambig: city/year facts are lost only when the sibling is written after them (the later write wins, symmetric);
real reads are close to the oracle now. Employer is stored (oracle .99) but qa reads go to city. Next: (1) train employer
questions beginning with "Where"; (2) an additive (non-erasing) write in the person block. Screen them separately so
each effect is measured.

## D26 (2026-11-20) — Adopt `--where-qs`; reject the additive block write; cloze city is now the one open cell
runs/scr-where: qa employer .62–.81 → 1.00 and qa city +.2 (memory qa .96/.94/.97), but cloze city drops ~.3
(.69/.47/.54) while cloze year goes to 1.00: city and year still trade off on the held-out cue "grew up in". runs/scr-add:
the additive write does not raise cloze city and halves qa city at 128 (crosstalk without erase). Keep the delta rule.
New best config for qa: scr-ambig + `--where-qs`; scr-ambig is still better on cloze, so neither dominates yet. Next: run the
erase diagnostic on runs/scr-where/graft.pt to find out whether cloze city is lost at write or at read, before changing
anything else.

## D27 (2026-11-20) — Cloze city is a read failure, not erasure; fix the query side with train prompts first
runs/erase-where: city oracle .95–.98 with no order effect, but real cloze reads .58–.74, and the errors read year at all
three layers. Year oracle .82 but real year reads 1.00. So the write side is no longer what limits city; the held-out cue
"grew up in" is mapped to the year query. Next: a screen with more upbringing/hometown city train prompts (disjoint from
test) on top of scr-where. If that does not close the gap: a top-2 candidate read that lets the frozen LM's prior choose.

## D28 (2026-11-20) — Reject `--upbring`; per-relation screens need ≥ 2 seeds
runs/scr-upbring: cloze city stays at .58–.65; qa city drops to .59–.72; qa employer stays ~1.00. Not adopted. The lost
first run of the same config gave qa city .96 / .86 at 8 / 32 people, so two runs of one config differ by up to ~.3 on a
~25-item cell. Single-run differences on one relation cell are not evidence. Rule from now on: compare per-relation cells
only across ≥ 2 seeds with more eval episodes, or on the erase diagnostic's fact counts. Cloze city is still the open cell;
the read-side fix to try next is the top-2 candidate read (D27, option 2).

## D29 (2026-11-21) — Top-2 read: no systematic gain over 2 seeds; the city/year seesaw is seed-driven
runs/scr-top2-s0/s1: seed 0 has cloze city .37–.62 with year ~1.00; seed 1 has cloze city .81–.92 with year .78–.87 and
lower qa. Totals are unchanged (.87–.94). Every config so far shows the same trade-off, and the side depends on the seed.
Not adopted yet. Next: the erase diagnostic on both top-2 grafts to see whether the candidates split by relation
(any_ok). Success criterion for any later fix: cloze city AND cloze year ≥ .9 in the same run, on 2 seeds.

## D30 (2026-11-23) — The top-2 candidates are right; the attention chooser is at chance
runs/erase-top2-s0/s1: some candidate reads the right relation for cloze city .97–.99 and cloze year .94–1.00 on both
seeds, but when the candidates disagree the attention picks the right one .51–.57 of the time. Keep `--n-cand 2`; replace
the chooser. First test: an LM-prior chooser (score each candidate's decoded token by the base model's log-prob at the
query position), measured in the erase diagnostic on the existing grafts before any retraining.

## D31 (2026-11-23) — The plain LM-prior chooser fails because of surface-form competition (digit tokenization)
runs/lmchoose-s0/s1: the LM chooser picks the year almost always (cloze city .40–.67, year .94–1.00), right only .44–.53 when
the candidates disagree. Every year candidate decodes to the bare-space token " " (Qwen splits years into digits), which
the base model rates ~8 nats above any specific city. Not adopted. Next: PMI scoring against a neutral premise
(Holtzman et al. 2021), eval-only on the same grafts.
