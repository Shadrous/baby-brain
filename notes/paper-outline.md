# Paper outline (working)

Working title: "Learning by reading: persistent fast-weight memory on a pretrained delta-rule hybrid"

## Core question
Can a pretrained LM acquire new facts purely by reading (forward passes only), store them in a weight-like memory state saved to disk, and recall them later with the text absent from context?

## Candidate claims (each must be backed by a run; fill in as we go)
- C1: A pretrained Gated DeltaNet hybrid's native recurrent state, persisted across contexts, already carries X% of in-context recall with zero training. (run: TBD)
- C2: Unconditional memory reads damage language modeling; training with foreign/no-memory batches fixes it. (run7 shows the damage: 2.8→13.8; fix run TBD)
- C3: Routing memory through attention KV slots lets pretrained attention decide relevance better than a learned gate. (TBD)
- C4: Scaling the core (0.8B→4B) raises memory-only recall as a fraction of in-context. (TBD)
- C5 (negative results count): what fails, e.g. paraphrase, multi-hop.

## Sections
1. Intro and motivation (no RAG notes, no LoRA; why)
2. Related work (fast weights, TTT, Titans/ATLAS, DeltaNet family, knowledge editing, memory tokens)
3. Method: world, native-state persistence, outer memory, read routing, curriculum
4. Experiments: baselines (none, in-context, native state), arms, ablations
5. Results with CIs
6. Limits and next steps (boxes, real corpora, context architecture)

## Historical baseline
run7 (Qwen2.5-0.5B, single graft) results in runs/run7/.

### Evidence log
- C1 (2026-11-13, quick): native DeltaNet state persisted without attention KV gives 0% recall on 0.8B and pushes generation into prompt repetition; generic loss 2.83→4.88. Needs the full ≥500-question run before it goes in the paper (planned: Kaggle).
- C1 (2026-11-14, full): native state alone 0/1000 single-fact @8 and @32 (base08b).
- C2 (2026-11-14): foreign-memory KL training → generic loss +0.01% (slots08b) vs run7 +393%; foreign-memory answers ≤0.8%.
- C3 (2026-11-14): slots vs gate: slots slightly better on cloze (0.090 vs 0.056 @8), equal elsewhere; neither near the bar. Routing is not the bottleneck.
- C4 so far NEGATIVE at 0.8B: bigger core raised the in-context ceiling (run7 world @8: 80% → 97%) but not memory-only recall (14% → 11%).
- C3 addressing (2026-11-15): fact addressing from frozen 0.8B states, top-1 over all doc positions, seen templates / new people.
  Learned linear map: cloze .49 @8 / .16 @32, qa .23 / .09. Native pre-RoPE q·k, best head: cloze .23 / .08, qa ≤.04 / ≤.01.
  Single-query addressing fails, and native keys are worse than learned ones. Candidate claim: in-context retrieval is
  compositional (entity → relation), so a fast-weight memory needs factored addressing.
- C3 factored addressing (2026-11-15): name-token entity match recall 1.00; within the own line a learned linear relation map
  hits 1.00 (seen templates) at 8 and 32 people vs .10–.43 unrestricted. Candidate claim: addressing a fast-weight memory by
  entity identity, then relation, removes the scaling with document size. Held-out templates are pending.
- C3 held-out templates (2026-11-15): within-own-line relation top-1 .83–.92 @8/32/128 (flat), vs unrestricted .23 → .02.
  Entity recall by name tokens 1.00 at 128 people. The factored design's addressing ceiling @128 is ~.84+.
- MAIN RESULT candidate (2026-11-15, screen): entity-keyed fast-weight memory on frozen Qwen3.5-0.8B, memory-only QA on held-out
  templates: qa .70/.72/.76, cloze .80/.82/.77 at 8/32/128 people (flat), vs in-context .82/.77/.55 and .93/.83/.63. Generic
  loss +0.0%, foreign memory 0%. Bar passes on the screen (n=125/cell). Needs the full pre-registered eval.
- C4 FULL EVAL (2026-11-15, runs/ent-full, n=500/kind/cell, held-out templates): memory-only qa .844/.856/.842 vs context
  .812/.762/.632 @8/32/128; cloze .734/.750/.786 vs .962/.822/.586; run7 cloze 1.000 ×3 vs .964/.967/.835. Foreign = 0, generic
  ratio 1.000. PHASE_PASS. Headline figure: accuracy vs #people, memory flat, context decaying.
