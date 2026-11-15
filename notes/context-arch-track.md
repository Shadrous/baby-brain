# Context-architecture research track

Started 2026-11-13 under decision D6 ("Qwen3.5 hybrid counts for now; alternatives, including unexplored ones, become a research track before a final decision; literature scan + Kaggle tests only, 0 Colab CU").

Goal of the track: find out whether some way of holding context beats Qwen3.5's native 3:1 Gated DeltaNet / full-attention hybrid **for baby-brain's goal** (facts learned by reading, saved to disk, recalled later with the text absent, memory silent when irrelevant), and give the main track a decision by evidence, not taste.

Status: literature scan done (see [related-work.md](related-work.md)); candidates specified below; **no tests run yet.**

Citations: every claim links to a primary source; arXiv IDs were verified on 2026-11-13. Our own reasoning is marked "(ours)".

---

## 1. Where the literature leaves Qwen3.5's native hybrid

What the native hybrid gives us as "context":
- 18 DeltaNet layers (0.8B), each with a fixed-size per-head state (16 heads × 128×128) plus a short-conv state (kernel 4). About 4.7M floats per saved memory ([setup-facts.md](setup-facts.md)). Fixed size, saveable.
- 6 full-attention layers with a KV cache that grows with every token read. Exact, but not fixed-size.

What 2026 work says about where facts sit:
- On Qwen3.5 and Falcon-H1, exact factual recall goes through the attention KV cache (64-98% retained) and **drops to zero through the recurrent state alone**; the recurrent state carries language, persona, phrasing ([arXiv 2609.04434](https://arxiv.org/abs/2609.04434)).
- In pretrained GLA/GDN models, facts written into one linear-attention state are causally coupled and degrade with load; in hybrids recall shifts to the full-attention KV ([arXiv 2609.33093](https://arxiv.org/abs/2609.33093)).
- Gated updates fade old inputs, which is why replaying only a 5-10% suffix rebuilds GDN states well enough for serving ([arXiv 2608.30310](https://arxiv.org/abs/2608.30310)): the state is dominated by recent tokens.
- Larger attention windows make hybrids *stop training* their recurrent memory ([arXiv 2509.24552](https://arxiv.org/abs/2509.24552)). (ours) Qwen3.5 was pretrained with unrestricted full attention every 4th layer, so it never had to put facts in the DeltaNet state.

Consequence (ours): the native-state baseline (D4 step 1) is still worth running because it is cheap and is a paper claim either way (C1 in paper-outline), but the literature predicts ≈0% memory-only fact recall from persisted DeltaNet state with no training. The architecture question is therefore really: **what fixed-size, saveable object can carry what the full-attention KV carries, and be read back by the pretrained attention layers?** The candidates below are three different answers.

## 2. Gaps: what has not been explored

Each gap lists what was searched (2026-11-13) and the closest thing found. "Found nothing" means nothing in the top results plus the follow-up abstracts we fetched; it is evidence of a gap, not proof.

**G1. Persisting a pretrained delta-rule hybrid's native state as cross-document long-term memory for facts.**
Searched: "persisting recurrent state across documents linear attention long-term memory saved state" (2026); "Qwen3.5 OR Qwen3-Next recurrent state saved reused as memory facts recall".
Closest: PRECOG injects stored states of a *pure* gated SSM (TENNs-LLM 1.2B) as a RAG replacement ([2608.02560](https://arxiv.org/abs/2608.02560)); State Soup stores Mamba states for skills ([2406.08423](https://arxiv.org/abs/2406.08423)); 2609.04434 swaps states *within* a prompt on Qwen3.5 and finds facts don't survive ([2609.04434](https://arxiv.org/abs/2609.04434)); StateLinFormer carries states across training segments in navigation ([2603.23571](https://arxiv.org/abs/2603.23571)); serving work saves GDN states only to reuse identical prefixes ([2608.30310](https://arxiv.org/abs/2608.30310), [vLLM-Gaudi PR #1814](https://github.com/vllm-project/vllm-gaudi/pull/1814)).
Not found: anyone writing a fact world into a pretrained GDN hybrid's states, resetting context, and measuring recall; nor training such a model so its persisted state carries facts.

**G2. Composing / merging saved states of a delta-rule (non-diagonal) model.**
Searched: "merging recurrent states linear attention compose saved states multiple documents"; "Gated DeltaNet state merging task arithmetic / state interpolation / state averaging pretrained hybrid 2026".
Closest: all composition results are on Mamba-style diagonal SSMs: State Soup (linear interpolation, [2406.08423](https://arxiv.org/abs/2406.08423)), PICASO (composition through linear dynamics, [2502.17605](https://arxiv.org/abs/2502.17605)), document souping (pooling + fine-tuning, [2505.24033](https://arxiv.org/abs/2505.24033)). Cartridges compose trained KV caches ([2506.06266](https://arxiv.org/abs/2506.06266)).
Not found: any merge/compose study for Gated DeltaNet, KDA or RWKV-7 states. (ours) The delta rule's erase term makes plain averaging suspect, but the per-document map is affine in the state, so an exact-per-layer composition exists (idea I1 below).

**G3. Saved state as a named "box" routed by the model's own attention, across documents, on a pretrained model.**
Searched: "library of recurrent states retrieval attention over stored SSM states named memory modules plug-in knowledge".
Closest: MARCH routes over state anchors with content keys, but within one sequence and pretrained from scratch ([2608.12435](https://arxiv.org/abs/2608.12435)); DART attends over chunk-state memories inside Mamba-2 ([2608.02032](https://arxiv.org/abs/2608.02032)); PRECOG picks a stored state by external matching ([2608.02560](https://arxiv.org/abs/2608.02560)); State Soup retrieves by a middle-layer state ([2406.08423](https://arxiv.org/abs/2406.08423)).
Not found: box-level routing over saved per-document memories driven by a pretrained hybrid's full-attention queries.

**G4. Context that is fast weights all the way down, retrofitted to a pretrained hybrid.**
Searched: "language model no KV cache entirely fast weights all layers test-time learning context stored only in weights 2026"; "test-time training knowledge acquisition learn facts by reading".
Closest: TTT-E2E keeps only a sliding window and stores the rest in test-time-trained MLPs, trained from scratch at 3B ([2512.23675](https://arxiv.org/abs/2512.23675)); In-Place TTT retrofits W_down as fast weights on a 4B LLM, gradient writes ([2604.06169](https://arxiv.org/abs/2604.06169)); "Sleep" consolidates context into SSM fast weights then clears the KV cache ([2605.26099](https://arxiv.org/abs/2605.26099)); Infini-attention compresses each attention layer's KV into a linear memory, trained in ([2404.07143](https://arxiv.org/abs/2404.07143)).
Not found: converting a pretrained GDN hybrid's full-attention KV into a closed-form, fixed-size regression memory so the **entire** context state (DeltaNet + attention) is saveable and mergeable, evaluated on fact persistence.

**G5. Are facts present-but-unread in a persisted DeltaNet state?**
2609.04434 shows recall *through the model's own read path* fails ([2609.04434](https://arxiv.org/abs/2609.04434)); 2609.33093 finds facts are written by concentrated, content-dependent updates ([2609.33093](https://arxiv.org/abs/2609.33093)). DART shows Mamba-2 states can be read like KV if keys are decoded ([2608.02032](https://arxiv.org/abs/2608.02032)).
Not found: a held-out-world probe of whether answers are decodable from a persisted Qwen3.5 state. This decides whether the native write path is usable at all (candidate C1).

**G6. Forward-only learning measured as knowledge acquisition with a silence requirement.**
Closest: Doc-to-LoRA ([2602.15902](https://arxiv.org/abs/2602.15902)) and Generative Adapter ([2411.05877](https://arxiv.org/abs/2411.05877)) learn by one forward pass but write LoRA deltas; editing work measures locality ([2210.07229](https://arxiv.org/abs/2210.07229)). Not found: reporting generic-text loss with a *foreign* memory loaded (our D7 bar). This is a measurement contribution we can claim if we report it carefully.

---

## 3. Shared test infrastructure (all candidates)

- **Hardware:** Kaggle T4 16 GB (use 1 of the 2×T4 option unless a spec says otherwise). Avoid P100: recent Triton does not support compute capability 6.0, so flash-linear-attention kernels will not run there (ours; verify on first run). T4 has no fast bf16: run fp16 forward with fp32 accumulation for states, or fp32 for the 0.8B model (≈3.2 GB weights).
- **Kernels:** transformers' Qwen3.5 path should fall back to a PyTorch chunked gated-delta-rule if `fla` is absent (to verify; this is how Qwen3-Next is implemented in transformers). Each spec starts with a ≤15-minute smoke run that times 4K-token prefill and checks state save/restore reproduces logits (max |Δlogit| < 1e-2 vs uninterrupted run).
- **State I/O:** a saved memory = per DeltaNet layer {recurrent state, conv state} (+ for C2/C3 the attention-side object). Must be serialized from the model's cache object; the main track's `tools/`/`bb2/` owns this code. This track does not touch it.
- **World and eval:** D8 world (binding-hard cases, distractors, held-out templates) from the main track's generator; D11 rigor: ≥500 questions per cell, Wilson 95% CIs; report cloze and paraphrase separately (D7). Conditions per cell: `none` (no doc, no memory), `in-context` (doc in prompt), `memory-only` (memory loaded, doc absent), `foreign` (another world's memory loaded), plus generic-text loss on held-out web text with `none` and `foreign`.
- **Reference numbers to report alongside every result:** native-state baseline from T0, in-context recall at the same world size.

**T0 (shared diagnostic, overlaps D4 step 1; run once, by whichever track gets there first).** Read a world doc, then answer with: (a) DeltaNet+conv state only, (b) full-attention KV only (DeltaNet state reset), (c) both, (d) neither; at 8/32 people. Replicates 2609.04434 on our world. Expected from literature: (a) ≈ (d) on facts, (b) close to (c). If (a) is clearly above (d), the literature's prediction is wrong for our setting and C1 gets priority. Cost: forward-only, ≈1 h on T4 (estimate).

---

## 4. Candidate architectures

Ordering: C3 is training-free and closest to a baseline; C1 tests whether the native write path can be rescued; C2 is the unconventional one. All three stay inside D9's trainables rule (no LoRA; small read modules and gates only).

### C1. State-read bridge: full-attention layers read persisted DeltaNet states as associative memories

**Mechanism.** Keep Qwen3.5's native write path untouched: reading a document updates the 18 DeltaNet states as usual, and these are saved. At recall time the saved states are loaded *as a separate memory* (not as the current recurrent state, so the current context keeps its own working state). In each of the 6 full-attention layers, add a read from the saved state of the DeltaNet layer(s) directly below it in the same block:
- bridge query q̃ = norm(B · q), mapping the attention layer's queries (8 heads × 256) into the DeltaNet key space (16 heads × 128);
- associative read r_h = S_hᵀ q̃_h per DeltaNet head (the same operation DeltaNet uses to read its own state, in the kernel's convention);
- output U · concat(r_h), added to the attention output before the layer's output gate, scaled by a per-token sigmoid gate g(x) (D5 control-arm style).
Trainable: B, U, g for 6 layers ≈ 6 × (2048·2048 + 2048·1024 + small) ≈ 38M params (ours; estimate). Optionally (second arm) unfreeze DeltaNet β/α gates (allowed by D9) so the write path learns to keep facts.
Prior art it builds on: DART's observation that a recurrent state is readable like a KV cache once keys are decoded ([2608.02032](https://arxiv.org/abs/2608.02032)); test-time-regression view of the state as a key→value map ([2501.12352](https://arxiv.org/abs/2501.12352)).

**Why it could beat the native 3:1 hybrid for our goal.** (ours) The native hybrid has a fixed-size saveable memory (DeltaNet states) but no trained path from that memory to the layers that do fact lookup (2609.04434). C1 adds exactly that path while keeping the pretrained, already-trained fast-weight writer, so there is no writer to learn and memory size stays 4.7M floats per box. It is also the cheapest way to settle G5.

**Cheap Kaggle test (T1), two stages, ≤9 h each.**
- *T1a probe (forward-only + linear probe, ≈2-3 h estimate).* Worlds A (train) and B (held-out names and values). For each world: read doc, save states. For each question, with the doc absent, compute native reads Sᵀq at the question's last token for all 18 layers using the DeltaNet layers' own queries on the question text; fit a ridge/logistic probe from these reads to the answer (closed attribute vocabularies, e.g. city, job; chance = 1/|vocab|). Train on A, test on B at 8 and 32 people. Controls: same probe on `foreign` states and zero states (must be ≈ chance).
- *T1b bridge (training, ≈6-8 h estimate).* Train B, U, g with D5's mixed batches (right / foreign / no memory) + generic-text penalty, worlds of 8-32 people, frozen model, gradient checkpointing, sequence ≤4K. Evaluate memory-only recall at 8/32.

**Pass / fail.**
- T1a pass (facts are present): held-out probe accuracy ≥ 3× chance and ≥ 50% at 8 people, foreign/zero controls within chance ± CI. T1a fail (kill C1): held-out accuracy < 2× chance at 8 people. That also tells the main track that persisted native state cannot be the fact memory without changing the write (supports D4 step 2).
- T1b pass (worth scaling): memory-only ≥ 25% of in-context at 32 people (half of D7's 50% bar, given one 9 h run), generic loss with `foreign` ≤ plain +5%. Fail: < 10% of in-context at 32 after the full run, or generic loss > +10% with the gate.

### C2. Fast weights all the way down: closed-form regression memory replaces the attention layers' long-range KV

**Mechanism.** Make the whole context state fixed-size and additive. While reading, each full-attention layer (per KV head) accumulates sufficient statistics of a regularized regression from keys to values instead of keeping the KV cache:
- G = Σ φ(k)φ(k)ᵀ, H = Σ φ(k) vᵀ, z = Σ φ(k), over every token read;
- at recall, the memory read for query q is m(q) = φ(q)ᵀ (G + λI)⁻¹ H (arm "ridge"), or the normalized linear-attention form φ(q)ᵀH / φ(q)ᵀz (arm "linear"), mixed into the layer's output with the exact softmax attention over the current context: out = attn_local(q) + g(x) · m(q).
- φ arms: identity on keys (G is 256×256 per head), and positive random features approximating the softmax kernel (m = 1024 features).
- Saved memory = DeltaNet/conv states + {G, H, z} for 6 layers × 2 KV heads. Size (ours): identity arm ≈ 6·2·(256² + 256²) ≈ 1.6M floats; PRF arm ≈ 6·2·(1024² + 1024·256) ≈ 15.7M floats (≈63 MB fp32).
- **Merging is exact for the attention side:** G, H, z of two documents add, and the merged ridge solution equals the one from reading both (order-free). DeltaNet states are not additive; arms: keep the last box's state, average states, or drop them (T0 suggests facts don't need them).
- RoPE: Qwen3.5-0.8B-Base's config.json (checked 2026-11-13) has `rope_parameters.partial_rotary_factor = 0.25` (interleaved M-RoPE, rope_theta 1e7), so only 64 of each head's 256 dims are rotary and 192 are position-free. Arms: fit on post-RoPE keys and query with q at a fixed "memory position", or fit on the 192 non-rotary dims only. This is the main technical risk (ours).
Prior art: Infini-attention's compressive memory inside attention layers, trained in ([2404.07143](https://arxiv.org/abs/2404.07143)); test-time regression framework ([2501.12352](https://arxiv.org/abs/2501.12352)); TTT-E2E's "only a window is exact" design, from scratch ([2512.23675](https://arxiv.org/abs/2512.23675)); "Sleep" consolidation then clearing KV ([2605.26099](https://arxiv.org/abs/2605.26099)).

**Why it could beat the native 3:1 hybrid for our goal.** (ours) It compresses the part of the hybrid that actually holds facts (attention KV, per 2609.04434) rather than the part that doesn't, reuses the pretrained q/k/v projections so no writer is learned, and gives exact, order-free merging of boxes, which no state-based scheme offers (G2). Ridge regression is also the batch solution of the same objective the delta rule optimizes online, so this is "DeltaNet with an exact, non-forgetting solver" placed in the attention layers. Capacity is bounded by the feature dimension, so it should degrade with world size; how fast is the measurement.

**Cheap Kaggle test (T2), training-free first, ≤9 h.**
- Stage 1 (training-free, ≈3-4 h estimate): read worlds of 8/32/128 people, accumulate {G,H,z}, answer with doc absent, g fixed to 1 and λ swept on a dev world (3 values). Arms: φ ∈ {identity, PRF-1024} × RoPE handling ∈ {post-RoPE fixed position, non-rotary dims}. Also: merge test, 4 boxes of 8 people read separately and summed vs one read of all 32.
- Stage 2 (if any stage-1 arm ≥ 10% of in-context at 32): train only g and a per-layer scalar on m(q) with D5 mixed batches (≈4 h).

**Pass / fail.**
- Stage-1 pass: best arm memory-only ≥ 25% of in-context at 32 people **training-free**; merge test: summed-box recall ≥ 90% of single-read recall at 32 (exactness check: should be ~100% on the attention side; a shortfall measures the DeltaNet-state contribution).
- Stage-2 pass: memory-only ≥ 50% of in-context at 32 and ≥ 25% at 128 (= D7), generic loss with `foreign` ≤ +5%.
- Fail: all stage-1 arms < 10% of in-context at 32 (the softmax-to-regression mismatch is too large without training); then C2 survives only as a merge mechanism for C3's slots.

### C3. Box bank: budgeted native KV slots per box, routed by the model's own queries

**Mechanism.** Treat each read document as a box; no writer is trained.
- Write: read the document from a fresh state. For each full-attention layer and KV head, keep the top-k tokens' (key, value) pairs by a score. Score arms: (i) attention mass each token received from later tokens in the doc; (ii) HOLA-style delta-rule residual ‖v − Sᵀk‖ taken from the DeltaNet layer in the same block ([2607.02303](https://arxiv.org/abs/2607.02303)); (iii) random (control); (iv) all tokens (upper bound for that box). Save also the box's final DeltaNet/conv state.
- Box key: mean of normalized kept keys, per layer.
- Read: run the question; at the first full-attention layer, score boxes by the question's queries against box keys (softmax over boxes, averaged over heads); load the kept slots of the top-r boxes as extra KV entries in all 6 full-attention layers (positions: as if the box text preceded the question). DeltaNet state arms: none, routed box's state, mean of routed states.
- Retrieval heads: optional arm restricting slot reads to the few heads that do retrieval ([2602.11374](https://arxiv.org/abs/2602.11374)).
Prior art: Memorizing Transformers' kNN over stored KV ([2203.08913](https://arxiv.org/abs/2203.08913)); MARCH's routing over saved states ([2608.12435](https://arxiv.org/abs/2608.12435)); Cartridges' composable KV boxes, written by gradient ([2506.06266](https://arxiv.org/abs/2506.06266)).

**Why it could beat the native 3:1 hybrid for our goal.** (ours) It keeps facts where Qwen3.5 already reads them (exact KV), bounds the cost per box (k slots per head per layer instead of every token), makes boxes enumerable and nameable (the long-term "boxes" vision), and composes by concatenation. It is also the strongest **no-writer baseline** for D5's main arm: if budgeted native slots already pass D7, D5's trained outer memory must beat C3 to justify itself. It is not RAG in the user's sense: nothing is stored or replayed as text; the boxes hold the model's own latent KV. Its known weakness: the stored KV is not consolidated (no abstraction, multi-hop across boxes depends on attention alone).

**Cheap Kaggle test (T3), training-free, ≤9 h (≈4-6 h estimate).**
- World of 128 people split into 16 boxes of 8 (one document each), plus a 32-person single-box world for comparison with D7.
- Sweep k ∈ {16, 64, 256} per KV head per layer × score arm (i)-(iv); r ∈ {1, 2}.
- Conditions: oracle box (correct box given), routed, all 16 boxes loaded, foreign box only, none, in-context.
- Generic-text loss with a foreign box loaded (no gate; expected to fail D7's +5%, which then motivates adding D5's gate).

**Pass / fail.**
- Pass: at k = 64, oracle-box memory-only ≥ 50% of in-context for that box; routed ≥ 90% of oracle; routed memory-only ≥ 25% of in-context at 128 people (D7's 128 bar, training-free). Score arms (i) or (ii) beat random by ≥ 10 points at k = 64.
- Fail: oracle-box at k = 256 < 30% of in-context (slots out of their original context lose meaning, probably RoPE or missing DeltaNet context), or routed < 60% of oracle (pretrained queries can't pick boxes; then routing needs training, which moves it to the boxes phase).

---

## 5. Idea bank (unexplored, not yet specified)

- **I1. Affine document operators (ours, extends PICASO to the delta rule).** Per DeltaNet head, reading a document maps the incoming state S to S·P_doc + Q_doc (the Gated DeltaNet update is affine in S, [2412.06464](https://arxiv.org/abs/2412.06464)). Store (P_doc, Q_doc), each 128×128 per head (≈2× a state, ≈9.4M floats at 0.8B), and compose any set of boxes in any order exactly per layer, as if read sequentially. Exact only for the first DeltaNet layer; deeper layers' keys depend on lower layers' states, so composition is approximate there, as in PICASO's multi-layer SSM case ([2502.17605](https://arxiv.org/abs/2502.17605)). Test: compose 4 boxes and compare states/logits to sequential reading. Valuable only if T0/T1a show the states carry something we need.
- **I2. Long-term DeltaNet heads (ours, Nested-Learning-style timescales).** Pin the decay gate α of a few DeltaNet heads per layer near 1 and lower their write β, then fine-tune only those gates (D9 allows gate unfreezing) so those heads keep information across documents while the others stay working memory. Motivation: multi-timescale memory ([2512.24695](https://arxiv.org/abs/2512.24695)); decoupled erase/write gates ([2605.22791](https://arxiv.org/abs/2605.22791)).
- **I3. Attention-starved training.** During memory training, restrict full-attention layers to a short window so facts must go through the memory, following SWAX ([2509.24552](https://arxiv.org/abs/2509.24552)); plus a distance curriculum ([2609.16183](https://arxiv.org/abs/2609.16183)). Applies to C1 and D5.
- **I4. Read, then self-study.** Initialize a box by forward-only reading (C3 slots), then refine with a few Cartridges-style self-study steps ([2506.06266](https://arxiv.org/abs/2506.06266)). Breaks "forward-only" for refinement, so it is an upper-bound arm, not the method.
- **I5. Doc-to-LoRA baseline.** Run the released hypernetwork ([2602.15902](https://arxiv.org/abs/2602.15902)) on our world if its supported base models include something comparable; needed for the paper's related-work comparison even though LoRA is rejected as our method.
- **I6. Pure-recurrent control.** Same world on RWKV-7 1.5B ([2503.14456](https://arxiv.org/abs/2503.14456)), where there is no KV side for facts to hide in: does the state carry facts when it must?

## 6. Proposed order and budget (Kaggle only, ~30 GPU h/week)

1. T0 shared diagnostic (≈1 h) — coordinate with the main track's D4 step 1 to avoid running it twice.
2. T3 (C3, training-free, ≈5 h) — sets the no-writer baseline D5 must beat.
3. T1a (C1 probe, ≈3 h) — settles G5; kill or continue C1.
4. T2 stage 1 (C2, training-free, ≈4 h).
5. Trained stages (T1b, T2 stage 2) only for candidates that passed their training-free gate.
Total for steps 1-4 ≈ 13 GPU h (estimates; correct after the smoke runs).

Decision rule for D6 (ours, to be confirmed by the user): a candidate replaces the plain native hybrid as the context architecture for phase 2 only if it passes its stage gate **and** beats T0's best native condition by more than the CI half-width on memory-only recall at 32 people.

## 7. Open questions for the user / main track

- Is a box bank of native KV slots (C3) acceptable under "no RAG / no text notes"? (ours: yes, since no text is stored, but it is the user's call.)
- C1 and C2 add read modules beside D5's KV-slot read; should they be framed as competitors to D5 or as alternative *writers* feeding D5's read? The specs above treat them as competitors.
