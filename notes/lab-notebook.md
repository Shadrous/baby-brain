# Lab notebook

## 2026-11-13: phase 2 kickoff
- Reviewed run7 (Qwen2.5-0.5B + 1.5M graft @ layer 12): memory-only 14/4/3% @8/32/128 vs in-context 80/65/59%; generic loss 2.8→13.8.
- Code review findings on bb.py (motivating phase 2):
  1. Read never trained to be silent: every meta-training step has the correct memory loaded; no foreign/no-memory/generic-text batches. 13.8 generic loss is the expected outcome of this objective.
  2. In-context ceiling on 0.5B is only 59-80%: core too weak to bound the method's potential.
  3. Train max 32 people vs eval up to 128: capacity collapse partly out-of-distribution.
  4. Cloze probes reuse the doc's sentence stems: measures continuation of read text more than fact knowledge.
  5. 100 questions per eval cell: 14% has ≈±7% 95% CI.
  6. Inner loop uses create_graph across all chunks: memory grows with doc length, limiting scale on T4.
- Literature/fact check: Qwen3.5 (Feb 2026) small models are Gated DeltaNet hybrids, i.e. pretrained fast-weight memories. LFM3 (Oct 27 2026, 1.7B) is conv+SWA+global attention, no fast weights. No open Titans/ATLAS checkpoints.
- Plan agreed (see decisions.md D1-D11).

## 2026-11-13: Qwen3.5 internals (read from transformers main, modeling_qwen3_5.py)
- Gated DeltaNet layer: in_proj_qkv → depthwise causal conv (k=4) → q,k,v; beta = sigmoid(in_proj_b h); decay g = -exp(A_log)·softplus(in_proj_a h + dt_bias); q,k L2-normalized in kernel; output RMSNorm gated by z = in_proj_z h. State update per chunk: S ← S·decay + kᵀ(v − k S) (delta rule, i.e. one online regression step per token: the same family as run7's graft but linear, d_k×d_v per head).
- Full attention (every 4th layer): q_proj emits query AND an output gate (sigmoid), q/k RMSNorm per head, partial RoPE, GQA.
- Without a cache the model calls the module-level `torch_chunk_gated_delta_rule` (possibly a hub/fla kernel) with initial_state=None. Our native-state baseline wraps that global to capture final states and inject them as initial states (bb2/native.py). Conv history (3 tokens) is not carried: documented simplification.
- Padding hazard for state capture: on right-padded tokens the hidden is zeroed but decay g is still applied (a=0 ⇒ g = −exp(A_log)·softplus(dt_bias) ≠ 0), so captured states would be decayed by pad tokens. We capture with batch size 1 per doc.

## 2026-11-13: method design for the two arms (bb2/memory.py, bb2/slots.py, bb2/train.py)
- Outer memory = run7 FastMemory (2-layer MLP fast weights, one gated inner gradient step per 16 tokens, key = write-layer hidden, value = next-token embedding). Write layer default: middle full-attention layer (0.8B: layer 11).
- Gate arm (control): residual injection at the write layer's output, h += σ(g·LN(h))·O(r)·rms(h); gate bias init −2.
- Slot arm (main): in full-attention layers ≥ write layer (0.8B: 11, 15, 19), each query token gets one extra key/value from its own readout. Memory key is position-free and scored against the pre-RoPE query. Combined with context attention in log space; per-head learned bias (init −2) is the prior on memory. With no memory loaded, the original forward runs untouched (bit-exact base behaviour). Logged: memory share of attention mass.
- Curriculum/loss: CE on answers with own memory + KL(base‖model) on the same questions with a FOREIGN memory + KL(base‖model) on wikitext-2 blocks with a foreign memory (+ KL on plain text when core weights unfreeze). KL to the base distribution rather than CE on text: the target is "behave exactly as without memory", not "model text better".
- Binding-hard world raises chance: we report a "chance" row = guessing the episode's most common value for that relation.

## 2026-11-13: first measurements on Qwen3.5-0.8B-Base (Colab T4, fp32, small n: indicative only)
- Native-state injection validated (bb2/check_native.py): layer-0 DeltaNet output on D[150:] after injecting the state captured from D[:150] vs one full pass over D: mean relative error 0.0086 after the 4-token conv warm-up (cold start: 0.0628). Plumbing is correct.
- Quick eval, 4 episodes × 30 questions per cell (≈40 per kind; CIs wide):

| world @n | chance | none | context | native_whole | native_seg |
|---|---|---|---|---|---|
| v2 @4 (single-fact) | 0.65 | 0.00 | 0.875 | 0.00 | 0.00 |
| v2 @8 (single-fact) | 0.35 | 0.00 | 0.81 | 0.00 | 0.00 |
| run7 @4 | 0.29 | 0.01 | 0.96 | 0.00 | 0.00 |
| run7 @8 | 0.22 | 0.00 | 0.975 | 0.00 | 0.00 |

  v2 @8 by kind: context qa 0.75, cloze 0.875, hop 0.15.
- In-context ceiling on 0.8B (run7 world, 8 people): 97.5% vs 80% on Qwen2.5-0.5B. The stronger core raises the bound, as intended.
- Native DeltaNet state persisted alone carries NO usable recall (0/≈300). Typical generations with the state loaded: the model repeats the prompt ("Q: On what street does Zanis Vonloyel reside?\nA:" → " On what street does Zanis Vonloy"; run7 cloze → " living as a living as a living as"). Interpretation (hypothesis, to test): the pretrained DeltaNet state is not a standalone fact store; it encodes local/induction-style context that is only useful jointly with the attention KV it was formed with. With attention blind to the doc, it pushes the model toward copying.
- Generic-text loss with a foreign native state: 2.83 → 4.88 (whole) / 4.87 (seg). Persisting raw native state damages language, like run7's graft did (2.8 → 13.8), though less.
- Chance floor in the binding-hard world is high at small n (0.65 @4) because value pools are n/2. Metrics will be reported both as memory/context and as (memory−chance)/(context−chance).

## 2026-11-13: engineering findings (relevant to reproducibility section)
- Kaggle probe (T4, torch 2.11, transformers 5.24.0.dev0, fla 0.6.0): Qwen3.5-0.8B-Base loss on a fixed sentence: fp32 3.47531, fp16 3.47527, bf16 3.47025. fp16 is safe for this core; T4 has no native bf16.
- With fla kernels (Kaggle) vs the PyTorch reference path (Colab), foreign-native-state generic loss: whole 4.84 vs 4.88, seg 4.68 vs 4.87. The seg mode (state injected while reading) diverges more. Not root-caused; we removed fla so every run uses the reference path validated by check_native. Open item if fla is needed for speed later.
- Training memory on T4 (batch 4 episodes × 8 questions, 0.8B): fp32 weights + fp16 autocast peaked at 13.5 GB at only 5 people, because autograd saves an fp16 cast of every frozen weight per forward (3 forwards/step). Loading the core in fp16 (graft in fp32, GradScaler) cut the peak to 8.6 GB at 5 people and 11.3 GB at ~16-18 people.
- Full-vocab KL (V = 248,320) on every generic-text token is too large on a T4; KL is computed on 24 random positions per 128-token block (same positions for target and model).
- Speed (T4, slot arm): ≈3.2-3.9 s/step at 8-18 people; QA loss 5.0 → 3.9 in 100 steps.
- Kaggle allows at most 2 concurrent batch GPU sessions.

## 2026-11-13: runs launched (Kaggle T4, Qwen3.5-0.8B-Base, fp16 core)
- base08b: none / context / chance / native_whole / native_seg at 8, 32, 128 people, v2 + run7 worlds, 20 episodes × 75 questions per cell (≈500 per kind in v2).
- slots08b: slot arm, 2000 steps, batch 4, people curriculum up to 48, lam_gen = lam_for = 1, memory 256×1024 MLP, write layer 11, read layers 11/15/19.
- gate08b: gate arm, same settings, read at layer 11 (queued behind base08b).

## 2026-11-14: base08b results (Kaggle T4, 0.8B, 20 eps × 75 q; 500 per kind, Wilson 95% CI)
| v2 @n | chance | none | context | native_whole | native_seg |
|---|---|---|---|---|---|
| @8 qa | 0.39 | 0.00 | 0.82 [0.79,0.85] | 0.00 [0,0.008] | 0.00 |
| @8 cloze | 0.39 | 0.00 | 0.94 [0.92,0.96] | 0.00 | 0.00 |
| @8 hop | 0.45 | 0.00 | 0.17 [0.14,0.20] | 0.00 | 0.00 |
| @32 qa | 0.14 | 0.00 | 0.78 [0.74,0.81] | 0.00 | 0.00 |
| @32 cloze | 0.14 | 0.00 | 0.85 [0.81,0.88] | 0.00 | 0.00 |
| @32 hop | 0.15 | 0.00 | 0.04 [0.03,0.06] | 0.00 | 0.00 |
- C1 confirmed at full size: persisted native DeltaNet state alone = 0/1000 single-fact questions at 8 and 32 people.
- In-context multi-hop on 0.8B is BELOW chance (0.17 vs 0.45 @8; 0.04 vs 0.15 @32): the core cannot compose 2 hops even with the doc present. Multi-hop memory results on 0.8B will be uninformative.
- The run died with an ERROR during v2 @128 (n=32 alone took 2612 s); @128 and the run7 world still need a rerun (smaller eps or split jobs).
- Bug: tools/watch.sh chain launched gate08b without PATH, so gate08b started late (2026-11-14).

## 2026-11-14: slots08b and gate08b results (Kaggle T4, 0.8B, 2000 steps ≈ 98 min each, 500 questions per kind in v2)
Memory-only accuracy (context ceiling in parentheses):

| cell | chance | slots | gate | foreign (slots/gate) |
|---|---|---|---|---|
| v2@8 qa | 0.39 | 0.064 (0.82) | 0.064 (0.81) | 0.000 / 0.002 |
| v2@8 cloze | 0.39 | 0.090 (0.97) | 0.056 (0.96) | 0.002 / 0.000 |
| v2@32 qa | 0.14 | 0.004 (0.78) | 0.006 (0.76) | 0.002 / 0.004 |
| v2@32 cloze | 0.14 | 0.014 (0.82) | 0.004 (0.82) | 0.008 / 0.004 |
| v2@128 qa | 0.05 | 0.000 (0.64) | 0.002 (0.61) | 0 / 0.004 |
| v2@128 cloze | 0.05 | 0.006 (0.58) | 0.004 (0.58) | 0.006 / 0.004 |
| run7@8 cloze | 0.18 | 0.111 (0.97) | 0.085 (0.95) | 0.023 / 0.030 |
| run7@32 cloze | 0.10 | 0.055 (0.96) | 0.043 (0.97) | 0.021 / 0.019 |
| run7@128 cloze | 0.06 | 0.021 (0.83) | 0.021 (0.84) | 0.012 / 0.013 |

Generic-text loss (wikitext-2 test, 64 blocks): plain 3.4625; foreign memory loaded: slots 3.4628 (+0.01%), gate 3.4639 (+0.04%).

Findings:
- C2 CONFIRMED: training with foreign memory + KL-to-base removes the language damage completely (run7: 2.8 → 13.8; now +0.01%). Memory is also silent on questions about people it does not hold (foreign ≤ 0.8% in v2, ≈ none).
- Recall FAILED the bar badly (phase bar: memory/context ≥ 0.5 @32). Best cell: slots cloze @32 ratio 0.017. Capacity collapse with n is the same shape as run7: run7-world @8 is 11% here vs 14% on Qwen2.5-0.5B. A ~1.6x bigger core with a much higher in-context ceiling did not move memory-only recall.
- Slots ≥ gate on cloze/run7 cells (e.g. v2@8 cloze 0.090 vs 0.056, CIs ≈ ±0.025), equal elsewhere. The read routing is not the bottleneck.
- Training QA loss plateaus at ≈1.6 (slots) / ≈1.7 (gate) from step ≈500 on, once the curriculum passes ≈10 people. Memory share of attention mass on own-memory questions ≈ 0.078 (slots); learned gate ≈ 0.26 own vs 0.013 generic (gate): routing learned to open on relevant text and close on generic text.
- The bar's "hop@32 pass" for the gate arm is an artifact: context hop accuracy is 0.044 (below chance), so any ratio is meaningless. Multi-hop on 0.8B is uninformative.
- Decision on the 128-person baseline rerun: not needed for ceilings. Both arm evals already measured context @128 (qa 0.61-0.64, cloze 0.58), and native @128 can only be ≤ the 0/1000 measured at 8 and 32.

Hypothesis: the bottleneck is the WRITE side (storage capacity/interference in a 256×1024 MLP updated by one SGD step per 16 tokens on every token), not the read routing and not the core. Test: bb2/diag.py (self-retrieval with the exact write keys vs n), run diag08b.

## 2026-11-14: storage diagnostic (diag08b, bb2/diag.py, 5 docs per n, test templates, no distractors/friends)
Self-retrieval: write a doc, query the memory with the EXACT write keys, nearest projected value among the full vocab (ans_vocab) or among doc tokens (ans_doc), for positions whose next token starts a fact value.

| n people (tokens) | slots ans_vocab | slots ans_doc | gate ans_vocab | slots write-gate ans / other |
|---|---|---|---|---|
| 1 (72) | 0.16 | 0.28 | 0.08 | 0.67 / 0.17 |
| 2 (146) | 0.28 | 0.36 | 0.18 | 0.71 / 0.12 |
| 4 (291) | 0.27 | 0.34 | 0.20 | 0.73 / 0.10 |
| 8 (590) | 0.20 | 0.26 | 0.135 | 0.72 / 0.11 |
| 16 (1185) | 0.09 | 0.17 | 0.07 | 0.72 / 0.11 |
| 32 (2342) | 0.04 | 0.11 | 0.02 | 0.70 / 0.11 |
| 64 (4685) | 0.014 | 0.06 | 0.001 | 0.72 / 0.11 |
| 128 (9411) | 0.001 | 0.017 | 0.000 | 0.71 / 0.11 |

Findings:
- WRITE IS THE BOTTLENECK (hypothesis confirmed). Even queried with its own write keys, the memory returns the right answer token only 16-28% of the time at 1-4 people, and ≈0 at 64-128. QA recall can't exceed what storage holds; QA numbers (9% @8, 1% @32) track this curve.
- Two separate failures: (1) underfitting at tiny load: one SGD step per 16-token chunk does not store even 72 tokens precisely; (2) interference: storage decays with load from ≈8 people on, the same knee where training loss plateaued.
- The write gate IS selective (≈0.7 on answer tokens vs ≈0.11 on others), but 0.11 × thousands of filler tokens still adds interference.
- So routing (read side, C3) and quietness (C2) work; capacity and precision of the write rule are what to fix next. Bigger core will not help until storage does.

Candidate fixes (to screen with diag first, cheap): (A) several inner steps per chunk + momentum (Titans); (B) linear delta-rule memory with exact per-token updates and wide/multi-head keys (DeltaNet-style, capacity ≈ key dimension per head; matches context-arch-track C2); (C) wider MLP (d_mem 512, d_hid 4096); plus a sparsity push on the write gate.

## 2026-11-14: write-rule variants implemented (bb2/memory.py) and smoke-tested (Colab T4)
- FastMemory gains inner_steps and Titans-style momentum. New LinearDeltaMemory: multi-head matrix memory with the exact gated delta rule per token, computed with transformers' differentiable chunked kernel (torch_chunk_gated_delta_rule); beta = per-head learned write gate; per-head learned decay init ≈ none.
- Early signal (smoke, NOT a result): delta memory 4×512×256 after only 12 training steps: self-retrieval of ALL tokens 0.64 @1 person, 0.54 @8 (answer tokens 0.20 / 0.45, 1 doc each). The 2000-step MLP memory reached 0.14 / 0.15 on all tokens. The delta rule stores near-exactly almost from initialization, as the theory predicts (each write overwrites what its key currently retrieves).
- Fixed: diag answer-position matcher could mark the last position when a value occurs at index 0 (negligible effect on diag08b numbers).
- Wide MLP OOMs on T4; dropped.

### 2026-11-14 — Write-rule screen, lane B (MLP variants; slots arm, 800 steps, curr 12, max-people 48)

**scr-mlp (reference, run7 rule, 800 steps).** Storage (self-retrieval, answer tokens / all tokens, vocab-wide):

| people | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| ans_vocab | 0.000 | 0.025 | 0.088 | 0.025 | 0.006 | 0.000 | 0.000 | 0.000 |
| all_vocab | 0.045 | 0.070 | 0.070 | 0.064 | 0.041 | 0.036 | 0.024 | 0.011 |

Write gate barely separates answers from other tokens (0.05–0.12 vs 0.06–0.09), unlike slots08b at 2000 steps (0.7 vs 0.11).
The selective write only emerges late in training for the MLP rule. QA memory: v2@8 qa 0.032 / cloze 0.024; @32 0.000 / 0.008.
Context ceiling: @8 qa 0.784 / cloze 0.936; @32 0.768 / 0.848. Final train qa loss 2.09.

**scr-mlp3m (3 inner steps, momentum 0.9): OOM at step ~400** (14.3 GB on T4; the unrolled graph grows with
inner steps). Up to that point the QA loss tracked the reference with no gain (step 300: 2.600 vs 2.559; step 400: 2.565 vs 2.536),
and the write gate collapsed to ~0 (wgate 0.000). I did not rerun it: it gave no early signal and costs 1.4× the memory.
**Negative result:** more inner-optimizer steps do not fix the MLP write at this scale (paper: ablation row).

### 2026-11-14 — Write-rule screen, lane A (delta memory) + diagnosis: the write collapses during training

Same schedule (slots arm, 800 steps, curr 12, max-people 48). Storage = self-retrieval with the exact write keys.

| variant | all_vocab @1/8/32/128 | ans_vocab @8/32/128 | β answer / other | QA mem @8 qa/cloze | @32 qa/cloze | final qa loss |
|---|---|---|---|---|---|---|
| mlp ref | .045/.064/.036/.011 | .025/.000/.000 | .12/.07 | .032/.024 | .000/.008 | 2.09 |
| delta 4×512×256 | .017/.032/.051/.097 | .000/.005/.023 | .07/.018 | .008/.088 | .016/.008 | 2.05 |
| delta 8×256×128 + sparse .5 | .031/.008/.012/.020 | .000/.000/.000 | .017/.007 | .032/.056 | .000/.008 | 1.87 |

Context ceilings in these evals: @8 qa .79–.82 / cloze .90–.91; @32 qa .74–.78 / cloze .79–.85. Foreign ≤ 2%.
(Small screen eval: 5 episodes × 50 q per cell; CIs about ±5 pts, enough to tell ~0 from a working memory.)

**Key observation:** the 12-step delta smoke run had all-token self-retrieval 0.64 @1 / 0.54 @8 with β ≈ 0.27 (init).
After 800 steps it is ≈0.02–0.05 and β has fallen to 0.02–0.07. **Training is driving the write down.** All three rules
end at the same place: a memory that barely writes and is barely read (slot share ~0.07).
The ans_vocab rising with n for delta4 is an artifact of tiny β: S ≈ Σ β k vᵀ acts like linear attention and returns
frequency-weighted mean values. Common answer tokens (years) win more often in larger docs.

**Interpretation (C3 in paper-outline):** the end-to-end signal (CE of answers through the frozen LM via a slot that
starts nearly unused) is weak and noisy for q/k/v. The quiet-KL terms (foreign memory and generic text) are
dense and reward a memory that has no effect, and the cheapest way to get that is to stop writing. The QA CE mostly improves through
format and priors (qa loss falls 2.9 → 2.0 while memory recall stays ~0).

**Fix tried next (D13):** a direct retrieval objective, `--lam-ret` (InfoNCE). At every answer position the raw slot readout
of each read layer must be nearest to the stored value v(next token), with all tokens of the batch's docs as negatives.
Plus `--beta-bias` to start with a stronger write. Screens: scr-d4ret (delta4 + ret 1.0) and scr-d4retb (+ β bias +1).

### 2026-11-14 (evening) — Retrieval loss fixes storage; the read path's ADDRESSING is the real bottleneck

Kaggle left both D13 screens queued for 3.5 h without starting them; moved to a Colab L4 (24 GB) and deleted the Kaggle kernels.
Running two jobs on one L4 OOMed the β-bias run at step 625, so I dropped that variant (low value once storage was fixed, see below).

**scr-d4ret** (delta 4×512×256, `--lam-ret 1.0`, 800 steps):

| people | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| ans_doc (self-retrieval among doc tokens) | .25 | .30 | .18 | .29 | .24 | .24 | .23 | .22 |
| ans_vocab | .20 | .25 | .15 | .08 | .13 | .13 | .14 | .17 |

β on answers .20 vs .05 on other tokens (no collapse). Storage is now ~flat in n up to 128: capacity is NOT the limit.
QA memory is still ≈0: @8 qa .024 / cloze .056; @32 .008 / .000 (context .82/.95, .74/.85). Train loss: ret ≈1.1, qa 1.80.

**Read-path probe** (`python -m bb2.diag --retrieval`, new). At answer positions in the question: top-1 of the raw slot readout
among doc tokens, and LM token accuracy; own vs foreign memory (4 eps × 40 q):

| | @8 own | @8 foreign | @32 own | @32 foreign |
|---|---|---|---|---|
| readout top-1, FIRST answer token (L0/L1/L2) | .32/.39/.46 | .23/.28/.29 | .23/.24/.26 | .21/.19/.23 |
| readout top-1, later answer tokens | .82/.83/.83 | .59/.59/.62 | .75/.76/.75 | .60/.61/.61 |
| LM acc first token (none = .04/.06) | .18 | .13 | .16 | .15 |
| slot share at first answer position | .029 | .029 | .029 | .029 |

Reading: most of what the retrieval loss learned works equally well with SOMEONE ELSE's memory. It is a value-type prior
(any city/year) plus multi-token continuation, which the answer prefix in the question already gives away. The fact-specific margin is
+.17 @8 and +.03 @32. The question-side query does not address the right person's key. The InfoNCE over values can be
lowered through the type prior alone, so it never forces entity binding. The LM gives the slot ~3% of attention mass.

**D14 test:** supervised addressing (`--lam-addr`). The memory query at the first answer token is trained to match the doc
key at the fact's position (the token before the value, in the person's own line), with InfoNCE over all doc positions.
This is an UPPER-BOUND probe (it uses label positions). If it passes, the next step is to make it label-free by distilling the
in-context model's own attention (question → doc) into the memory query.

### 2026-11-14 (night) — Supervised addressing fails too; frozen-feature addressability probe

**scr-d4addr** (delta4 + `--lam-ret 1` + `--lam-addr 1`, 800 steps, Colab L4): the addressing loss falls to 1.9 by step 200,
then RISES to 2.56 as docs grow (≈8% mass on the right position). Storage ans_doc .25–.46. QA memory @8 qa .032 / cloze .104;
@32 0/0. Even direct supervision of where to look does not give a query that finds the fact.

**Addressability probe** (`python -m bb2.addrprobe`, new): fresh linear (or MLP) maps from frozen hidden states, question
(last prompt token, layer Lq) → doc position (token before the value, layer Ld), InfoNCE over all doc positions; 150 train
episodes (4–32 people, 24 q each), top-1 on held-out episodes. Chance ≈ 1/400 @8, 1/1500 @32.

| test set | best pair | top-1 @8 | top-1 @32 |
|---|---|---|---|
| held-out templates, qa+cloze (48 pairs, lin+mlp) | lin Ld15/23, Lq23 | .21–.25 | .05–.08 |
| seen templates, new people, **cloze** | lin Ld15 Lq23 | .49 | .16 |
| seen templates, new people, **qa** | lin Ld15 Lq23 | .23 | .09 |

The MLP key map is no better than linear. Doc layers 15–23 are slightly better than 11 (the current write layer).
Train loss 0.45–0.75 vs much worse test, so this is a generalization gap: the maps don't transfer to NEW made-up names.

**Conclusion (C3 revised):** a single dense key/query vector per fact, from the frozen 0.8B core's hidden states,
does not carry entity identity precisely enough to address one fact among hundreds of positions. In context, the model resolves
identity through token-level attention over the name tokens (induction-like matching), which reaches .80+. The fast-weight
memory's addressing is the bottleneck. Its write capacity (fixed by D13) and the write rule are not.
Implication for the design: give the memory the core's OWN addressing. Keys and queries should come from the native attention
k/q of the full-attention layers (pre-RoPE), so the memory inherits the in-context matching instead of learning a lossy
hash from scratch. That is the bridge to context-arch-track C1. Next probe: the same addressability test with native
attention q/k per head (no training), as a ceiling for "memory = compressed native KV".

Tooling: `tools/jobhealth.py` (snapshot of Colab sessions / Kaggle kernels with RUNNING/STALLED/CRASHED/DONE/IDLE/UNREACHABLE)
plus a Claude Code mod `job-health` (pane, status line, toast on new alerts, agent tool `job_health`). It caught the L4 idle-billing
after the probe. Colab balance 193.3 CU.

### 2026-11-15 — Native attention q/k is NOT a better address than a learned map (native addressability ceiling)

`python -m bb2.addrprobe --native --test-split train --kinds {cloze,qa}` (Colab T4, ~15 min incl. setup, runs/nat-{cloze,qa}).
No training: pre-RoPE, post-norm q of the question's last prompt token (question-only forward pass) vs k of every doc position,
per head, at the six full-attention layers; argmax over all doc positions. 6 episodes × 40 q, seen templates, new people.
Targets: "pre" = token before the answer's first token in the person's own line, "val" = the answer token.

| kind | best (layer, head, target) | top-1 @8 | top-1 @32 | learned linear map (prev. entry) @8 / @32 |
|---|---|---|---|---|
| cloze | L23 h2 pre | .229 | .079 | .49 / .16 |
| cloze | L7 h0 pre | .192 | .075 | |
| cloze | L15 h5 val | .158 | .050 | |
| qa | L19 h1 val | .042 | ≤.008 | .23 / .09 |
| qa | every other layer/head/target | ≤.017 | ≤.004 | |

Reading:
- The best native heads reach about half the learned map's accuracy on cloze and ~0 on qa. So "memory = compressed native KV"
  does NOT inherit the in-context matching. The native ceiling is lower than the learned one.
- The cloze hits are mostly template matching. The cloze prompt repeats the doc's wording ("… was born in the city of"),
  so the query token equals the key token at the same template slot in every person's line. With ~8 such slots @8, chance among
  them is ~.125, and .23 is only ~2× that. Entity identity contributes little. The qa prompt shares no wording with the doc
  ("Q: Which city does X come from?\nA:"), and native q/k finds nothing.
- So in context the model does not address in one q·k step from the question. It composes: name tokens in the question are matched
  to name tokens in the doc (induction-like, exact token identity) at some layers, and the relation is resolved within the
  matched span at later layers, the query being rewritten in between by what the doc returned. A memory read from a
  question-only stream with ONE query per layer cannot reproduce this, whether the key is learned (prev. entry) or native (this one).

**Conclusion.** Addressing must be factored. Stage 1, entity: match the question's name tokens to stored name tokens by token
identity, which should be near-exact and needs no learned hash for new names. Stage 2, relation: pick the fact within the
matched person's span (template/relation similarity, which both the native heads and the learned map already partly do). The
next probe measures each stage separately without training: (a) entity recall = does the question's name match its own person's
mention among all people (embedding/low-layer identity), and (b) relation top-1 with candidates restricted to the own line,
native and learned. If (a)≈1 and (b) is high, an entity-keyed two-stage memory is the design (D15).

### 2026-11-15 — Factored addressing works: entity by name-token identity, then relation within the person's line

`python -m bb2.addrprobe --entity --test-split train --kinds cloze qa` (Colab T4, runs/ent). 6 episodes × 40 q per cell,
seen templates, new people. Entity = the last 2 tokens of the name as tokenized in the question, searched in the doc stream.
Relation = top-1 for the token before the value, with candidates restricted three ways: all doc positions / lines that contain
the name / the person's own line. Learned = linear maps Ld15 → Lq23 (600 steps, all-position negatives). Native = best head.
Doc length 692 tokens @8, 2783 @32. A person's line is ~83 tokens (chance within it .012).

| | cloze @8 | cloze @32 | qa @8 | qa @32 |
|---|---|---|---|---|
| entity: own line among name-token matches | 1.00 | 1.00 | 1.00 | 1.00 |
| entity: lines matched (own + friend mentions) | 2.0 | 2.3 | 2.0 | 2.1 |
| learned, all positions | .43 | .10 | .18 | .09 |
| learned, name-matched lines | .82 | .85 | .72 | .69 |
| **learned, own line** | **1.00** | **1.00** | **1.00** | **1.00** |
| native best head, own line | .98 (L23) | .93 (L23) | .18 (L23) | .18 (L23) |

Reading:
- Name-token identity never misses the person (recall 1.00, also as a string match). It is ambiguous only because a name also
  appears in another person's line as "closest friend". A majority-mention rule (the line that repeats the name most) picks the
  own line 1.00 at 8/32/128, on train and test templates. That is a property of this synthetic world: in real text, ownership
  needs coreference/subject detection. It's noted as a limitation, not a solved problem.
- Inside the right person's line the relation is trivial for a learned linear map (1.00 on both kinds), and it doesn't degrade
  with the number of people, because the candidate set no longer grows with the doc. Unrestricted addressing falls from .43
  to .10 (cloze) as the doc grows 4×. The whole difficulty was the entity stage being done by a dense vector.
- Native heads solve the relation within a line only when the prompt repeats the doc wording (cloze L23 .98), not for qa (.18).
  So the relation stage needs learned maps, which is fine because it is a small closed problem.
- Open: held-out templates (paraphrase) for the relation stage. The learned map's 1.00 here is on seen templates, and the earlier
  unrestricted probe dropped from .49 to .21–.25 on held-out templates.

**Conclusion (D16):** build an entity-keyed two-stage memory. Write: for each person-span, store a block of fact slots keyed by the
owner's name tokens (exact token identity, hashed). Read: look up the question's name tokens to select the block (O(1), no
learned hash, scales with people), then a learned relation query over that block's slots. The 128-people bar then depends only on
block lookup collisions and the within-block relation accuracy, not on the doc size.

### 2026-11-15 — Held-out templates: factored addressing holds at ~.84–.91 and is flat from 8 to 128 people

Same probe with `--test-split test --native-people 8 32 128` (runs/ent-test). The maps were trained on seen templates, and the
test docs and questions use held-out (paraphrase) templates. Doc length 754 / 2986 / 11956 tokens.

| | cloze @8 | @32 | @128 | qa @8 | @32 | @128 |
|---|---|---|---|---|---|---|
| entity recall (name tokens) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| lines matched: 2-token name suffix / full-name string | 2.0/2.0 | 2.1/1.9 | 3.0/2.1 | 2.0/1.9 | 2.1/2.0 | 3.1/1.9 |
| learned (all-pos negatives), all positions | .23 | .05 | .02 | .13 | .06 | .03 |
| learned (all-pos negatives), own line | .83 | .83 | .84 | .71 | .84 | .84 |
| learned (own-line negatives), own line | .72 | .66 | .71 | **.92** | **.90** | **.91** |
| native best head, own line | .85 (L23) | .80 | .82 | .21 | .17 | .15 |

Reading:
- Paraphrase costs the within-line relation step about 10–20 points (1.00 → .83–.92), and it stays FLAT from 8 to 128 people,
  while unrestricted addressing collapses (.23 → .02). That is the scaling property the bar needs. The ceiling @128 is ~.84 on
  both kinds with the better regime per kind, far above the 25% bar and near the 50% @32 target with margin.
- The 2-token name suffix starts colliding at 128 people (3.0 lines vs 2.1 by string). Use the full name's tokens as the key.
- Own-line negatives help qa (.92) but hurt cloze (.66–.72). Training with both negative sets (or more templates) is the obvious
  fix and is cheap.
- Caveat as before: ownership (which matched line is the person's) is solved here by majority mention, a synthetic-world shortcut.

**D16 confirmed.** Build the entity-keyed two-stage memory: full-name-token keys select a person block, and a learned relation
query reads within it.

### 2026-11-15 — Entity-keyed memory (D16) passes the phase bar on the screen

`python -m bb2.train --mem entity --write-layer 15 --n-read 3 --d-k 128 --lam-ret 1 --kinds qa cloze --screen --steps 800
--curr 12 --screen-people 8 32 128` (Colab T4, 33 min train, runs/scr-ent). Memory: per-subject gated-delta blocks
(4 heads × 128 × 256), written only from the subject's paragraph; read = exact name lookup → block → slot read at L15/19/23.
Eval: v2 world, held-out templates, 5 episodes × 75 q (125 per kind per cell, Wilson 95% CI about ±.08).

| | qa memory | qa context | cloze memory | cloze context | hop memory |
|---|---|---|---|---|---|
| @8 | .70 | .82 | .80 | .93 | .10 |
| @32 | .72 [.64,.79] | .77 | .82 | .83 | .02 |
| @128 | .76 | .55 | .77 | .63 | .02 |

- **Bar: PHASE_PASS on the screen.** memory/context: cloze@32 .98, qa@32 .94 (need .5); cloze@128 1.22, qa@128 1.38 (need .25).
  Generic loss ratio 1.000, foreign memory 0/0 on every kind (rows naming nobody in memory run the untouched core).
- Memory accuracy is FLAT from 8 to 128 people (.70–.80), as the probe predicted. At 128, memory beats in-context reading,
  because the context itself degrades on a 12k-token doc.
- Training: QA loss 6.7 → 0.03 by step 375 (the earlier designs never went below ~2). Retrieval loss 0.005. Entity hit rate 1.00.
- Hop questions fail (.02), as expected: the read loads the asked person's block, but the answer lives in the friend's block. A
  two-hop read (look up the friend's name inside the first block's readout, or the doc text) is future work.
- Generation after the answer degenerates into repeating the value ("Juniper Street Street Street"). The memory keeps
  dominating continuation. The bar scores only the answer tokens, but a usable system needs the slot share to fall after the
  answer (follow-up).
- Caveats for the paper: (1) 125 q per cell is a screen, not the pre-registered bar eval (20 eps × 75 q, plus run7 world). (2)
  Ownership by majority mention and the ≥2-capitalized-word name rule are synthetic-world conveniences. (3) The entity index is
  a symbolic exact-match lookup. What is stored per entity is a fast-weight matrix written by the frozen core's states,
  not text, and the read never re-feeds doc tokens to the core, so it is not retrieval-augmented generation. But the lookup step
  is a hash-table, and the paper must say so plainly.
- The checkpoint was not downloaded before the VM was stopped, so the full bar eval needs a retrain (≈35 min) + eval.

### 2026-11-15 — FULL pre-registered eval: entity-keyed memory passes the phase-2 bar (runs/ent-full)

Config: `--mem entity --write-layer 15 --n-read 3 --d-k 128 --lam-ret 1 --kinds qa cloze --steps 800 --curr 12`, Colab L4.
Training took 1119 s; the eval ran ~75 min. Eval protocol as pre-registered in D7: 20 episodes × 75 questions per cell, held-out
templates (split=test) for v2, plus the run7 world. Memory-only means the doc is NOT in context; only the fast-weight blocks are read.
95% Wilson CIs, n = 500 questions per kind per cell (v2), 1500 (run7).

| world @ people | memory qa | context qa | memory cloze | context cloze | memory hop | context hop |
|---|---|---|---|---|---|---|
| v2 @8 | .844 [.81,.87] | .812 [.78,.84] | .734 [.69,.77] | .962 [.94,.98] | .164 | .176 |
| v2 @32 | .856 [.82,.88] | .762 [.72,.80] | .750 [.71,.79] | .822 [.79,.85] | .038 | .052 |
| v2 @128 | .842 [.81,.87] | .632 [.59,.67] | .786 [.75,.82] | .586 [.54,.63] | .024 | .044 |
| run7 @8 / 32 / 128 (cloze) | | | 1.000 / 1.000 / 1.000 | .964 / .967 / .835 | | |

- no memory: 0.000 everywhere (v2), ≤ .003 (run7). Foreign memory (another episode's blocks): 0.000 (v2), ≤ .003 (run7) = base.
- Generic text loss: plain 3.4624 = with foreign memory 3.4624 (ratio 1.000; rows without a name match read nothing by construction).
- BAR (memory/context): cloze@32 .912, qa@32 1.123, cloze@128 1.341, qa@128 1.332 (need .5 / .25), generic 1.000. **PHASE_PASS.**
  Hop also clears the ratio (.73 / .55), but in absolute terms it is near chance-free zero for both arms; hop is not solved.

Reading:
- Memory accuracy is FLAT in the number of people (qa .84–.86, cloze .73–.79), while in-context reading decays (.81 → .63 qa).
  At 128 people memory beats reading the document in context, on held-out paraphrase templates. This is the scaling claim.
- Screen (n=125) vs full (n=500) agree within CI (qa .70/.72/.76 screen were lower; the full run trained the same steps on a
  different seed, so read the screen as a noisier underestimate).
- Cloze @8 is the one cell where memory trails context by a lot (.73 vs .96): the relation query is the weak stage on cloze
  paraphrases (matches the probe: own-line cloze .72–.83).
- Generation failure mode persists: after the right value the model repeats it ("programmer programmer ...") because the memory
  read stays on for every later token. Harmless for first-token scoring; needs post-answer decay for free generation.
- run7 world: memory 1.000 at every size, i.e. the earlier run7 ceiling is gone.
- Caveats (unchanged, state them in the paper): subjects by majority proper-name mention; entity stage is exact string match
  (an index, not learned); multi-hop is not addressed.

Ops note: the background waiter that should have announced completion was gone without output (its shell died, most likely when
the app/mods reloaded); the job-health pane showed DONE. Waiters do not survive app restarts — check the job directly.

### 2026-11-15 — Cloze relation stage: per-relation breakdown; extra train templates fix job/street, city collapses (runs/base-rel, runs/scr-tmpl)

Two runs on one T4 VM, same 5 eval episodes per cell (screen eval, n=125 per kind per cell):
- `base-rel`: the ent-full checkpoint re-evaluated with the new per-relation tally (`--eval-only`).
- `scr-tmpl`: same recipe + `--more-templates` (world.more_templates: train doc templates 3 → 8 per relation, train question
  templates 2 → 4; many new ones share their last words across relations, e.g. "If you ask X where they live, they will
  say {x}"). Test templates untouched; eval episodes verified byte-identical. Two first-draft templates ("Ask {n} ...",
  "Give {n}'s ...") broke the name regex (3–9% lookup misses on train) and were reworded before launch.

| people | kind | base mem | new mem [CI] | base ctx | new ctx |
|---|---|---|---|---|---|
| 8 | qa / cloze | .840 / .776 | .840 / .800 [.72,.86] | .800 / .920 | .816 / .912 |
| 32 | qa / cloze | .880 / .784 | .872 / .840 [.77,.89] | .768 / .872 | .744 / .872 |
| 128 | qa / cloze | .872 / .728 | .864 / .800 [.72,.86] | .640 / .696 | .576 / .592 |

Per relation, memory, pooled over 8/32/128 (base → new): cloze city .27 → **.03**, job .56 → **1.00**, street .90 → .99,
employer 1.00 → 1.00, year .99 → 1.00; qa city .65 → **.46**, job .95 → 1.00, street .79 → .99, employer .97 → .91,
year 1.00 → .96. Foreign memory 0, generic ratio 1.000 in both.

Reading:
- Everything except CITY is now at .91–1.00. City alone holds cloze at ~.80 and qa at ~.86; with city fixed both would be ~.97+.
- City cloze failure mode (samples): "X grew up in" → " a family that was deeply involved ..." (memory silent, LM prior wins).
  The held-out city template "X grew up in {x}, the city of their birth" puts the relation cue AFTER the value, so the stem has
  no city cue. In-context reading solves it by verbatim copy of the doc sentence; the memory's keys are relation-abstract and
  get no match. Second city stem "Records show that X was born in" collides with "born in" year phrasings.
- qa city fell when street rose: suspected city↔street interference (both are place values; new street templates such as
  "Home for X is a place on" may pull street keys toward city). Not yet verified; need a confusion analysis (is a wrong
  answer the same person's street/year, another person's city, or no memory value at all?).
- Context-arm instability: the context condition does not depend on the memory, yet identical episodes gave .640 vs .576
  qa and .696 vs .592 cloze @128 in two processes (fp16, ~12k-token prompts; probably kernel choice / near-tie flips).
  The in-context baseline @128 has ~±.06 process noise; report it, and consider fp32/bf16 for the context arm in the paper.
- Context qa:job is ~0 (.00–.04) in every run: the held-out job questions are answered in a form the first-token scorer
  rejects (unverified: likely an article/capital, "A baker"). This inflates memory/context qa ratios @8/32. Must be checked
  before the "memory beats context" claim goes in the paper.

### 2026-11-15 — City diagnosis: the memory finds the person but returns their YEAR (runs/diag-tmpl)

`--eval-only runs/scr-tmpl/graft.pt --diagnose`: greedy 6-token answers on the same 5 screen episodes, each sorted into
correct / same person's other relation / another person's value of the same relation / another value / no value.

Memory, wrong answers on city (8 / 32 / 128 people):
- cloze city: correct .23 / .00 / .15; **same person's year .54 / .53 / .62**, same person's street .19 / .32 / .04,
  no value .04 / .16 / .15, another person's city ≤ .04.
- qa city: correct .37 / .72 / .39; same person's year .30 / .17 / .30, street .15 / 0 / .17, no value .15 / 0 / .09.
- qa employer: correct .88 / .81 / .74; the rest is the same person's JOB (.12 / .14 / .17).
- every other relation/kind: .95–1.00 correct.

Reading:
- Binding to the person is not the problem (another person's value ≈ 0). The errors are relation confusions INSIDE the right
  person's block, between relations with similar meaning: city↔year (both "birth" facts), employer↔job (both "work").
- The earlier guess (cue-after-value stem "X grew up in" leaves the memory silent) was WRONG: those stems are mostly
  answered correctly; the "a family that ..." sample was rare (no value ≤ .16).
- Mechanism: in the held-out docs, "Records show that X was born in {Dakar}" and "X was born back in {1959}" are
  nearly identical up to the word before the value, and that is where the delta-rule key is computed (the key at t stores
  the token at t+1). The two keys collide and no query can separate them; only the VALUE itself carries the type (a city vs
  a number). Reading in context works because attention sees both candidate values and can pick the one of the right type.
- In-context arm, qa job: the model answers " Programmer" (capitalized); the strict first-token scorer counts it wrong. With
  that, context qa:job is .00–.07 although the answers are right. The in-context qa baseline is therefore underestimated by
  up to ~1/5 at 8–32 people, which inflates memory/context qa ratios there. The @128 comparison is less affected but must
  be re-scored too.

Changes (code, not yet run):
- `--lookahead`: the memory key for the value at t+1 is k(h_t) + k2(h_{t+1}), i.e. it also sees the value token's own
  hidden state (writes are offline, so this is not a leak; the query side is unchanged). k2 is zero-initialized, so training
  starts from the plain key. Old checkpoints load unchanged (k2 exists only with the flag).
- Case-insensitive score `:cf` (strict OR capitalized answer), for memory AND context, reported next to the strict
  pre-registered score; the bar still uses the strict score.

### 2026-11-17 — Lookahead screen (runs/scr-look)
Same as scr-tmpl (entity, layer 15, 3 reads, d_k 128, 800 steps, `--more-templates`) plus `--lookahead`. T4, ~37 min train.
Training was healthy (step 800: qa 0.007, hit 1.000). Screen n=125 per cell, 5 episodes.

Memory, strict (8 / 32 / 128 people), compared with the earlier runs:

| run | cloze | qa |
|---|---|---|
| base-rel | .776 / .784 / .728 | .840 / .880 / .872 |
| scr-tmpl | .800 / .840 / .800 | .840 / .872 / .864 |
| scr-look | .776 / .808 / .736 | .936 / .864 / .912 |

Per relation, memory (8 / 32 / 128; ~25 questions per cell, so CIs about ±.2):
- cloze city: scr-tmpl .04 / .00 / .04 → scr-look .19 / .26 / .23 (back to base-rel's level, not fixed).
- qa city: .41 / .52 / .43 → .70 / .62 / .74.
- cloze job: 1.00 / 1.00 / 1.00 → .72 / .38 / .48 (the gain from extra templates is lost again).
- qa employer: .96 / .95 / .83 → 1.00 / .90 / .78 (about the same).
- street, year, qa job: ~1.00 in all.

Context arm, case-insensitive (`:cf`) vs strict qa: .944 vs .784 (8), .92 vs .76 (32), .688 vs .56 (128). This confirms the
capitalization artifact: the strict score underestimates the in-context qa baseline by .13–.16. Memory scores do not change
under `:cf`. With `:cf`, the memory/context qa ratio is .94 at 32 and 1.33 at 128 (strict: 1.14 / 1.63).

Bar (strict, pre-registered): PASS (cloze@32 .95, qa@32 1.14, cloze@128 1.17, qa@128 1.63, generic 1.000).

Reading:
- Lookahead is a trade, not a fix. City improves partly (qa clearly, cloze only to base-rel's level), but cloze job falls
  back to where it was before the extra templates. Totals are flat within noise (cloze slightly lower, qa slightly higher).
- So letting the key see the value token does not separate city from year well enough. A plausible reason: k2 is shared
  by all relations, and training with zero-init k2 for 800 steps finds a solution that moves the confusion around instead of
  removing it. Not tested.
- The `:cf` result matters for the paper: the honest qa comparison at 32 people is memory ≈ context (.86 vs .92), not
  memory > context.

### 2026-11-17 — Relation-contrastive loss (code, not yet run)
Why lookahead alone could not work: on the TRAIN templates the words before a value always name the relation, so the
plain key k(h_t) already separates city from year and the loss never asks k2 (the value-token part) to carry the value's
type. The held-out templates are where only the value tells them apart, and there k2 was never trained for that.

`--lam-rel w` (`relation_loss` in bb2/train.py): for every single-hop question, at the first answer token, each read
layer's query must pick the asked relation's key among the SAME person's five relation keys (positions from
`relation_positions`: the token before each value in the person's own line). Two cross-entropy terms, averaged:
- the full key (as stored), and
- with `--lookahead`, the value-only part k2(h_{t+1}), so the query must be able to find the right relation from the value
  token's type alone, i.e. exactly the situation of the held-out "was born in {city}" / "was born back in {year}".
Negatives are only the same person's other relations: binding to the person is already exact (index), and the diagnosis
found the errors inside the block. Temperature = `--ret-temp`.

Checked locally (no torch here): `relation_positions` on 240 train + test questions with a word/punctuation stand-in
tokenizer finds all 5 positions for every non-hop question, each pointing at the token before the asked value. The tensor
part is checked only by compiling; the first GPU steps are the real test.

### 2026-11-17 — Relation-contrastive screen (runs/scr-rel): negative
scr-look config + `--lam-rel 1`. Training was healthy and the new loss went to ~0 (rel 1.71 at step 1 ≈ ln 5, 0.33 at step 50,
0.002 at step 800). ~13% slower per step. Screen n=125 per cell.

Memory, strict (8 / 32 / 128): cloze .720 / .720 / .688, qa .616 / .680 / .728, which is clearly worse than scr-tmpl
(cloze .80 / .84 / .80, qa .84 / .87 / .86).
Per relation: cloze city .00 / .00 / .00, qa city .04 / .07 / .13 (scr-look .70 / .62 / .74), qa employer .31 / .52 / .43
(scr-tmpl ~.9). Street, year and cloze employer stay high. Samples: city questions are now answered with the person's YEAR
(" 1916", " 19100"), employer questions with the job.
Bar (strict) still passes, but only because the context arm is weak at 128 (cloze@32 .84, qa@32 .90, cloze@128 1.10, qa@128 1.23).

Reading:
- The loss was solved perfectly on train and made the held-out confusion WORSE. Picking a relation among one person's five
  keys is easy on train templates, so the solution it finds uses features of the train templates, and those do not carry
  over to the held-out ones. The value-only key part does not help either: k2 sees the value token's hidden state at layer
  15, which is contextual (it also encodes the words before it), not a clean "this is a city" type signal.
- Together with scr-look: three tries at changing the key (more templates, lookahead, contrastive) only move the
  city↔year and employer↔job confusions around. The confusion comes from the held-out templates sharing a cue
  ("born in" before a city and before a year), and no key built from train templates has learned to resolve that.

### 2026-11-17 — City↔year: new hypothesis (write-side erasure) and next experiments
The three failed fixes (scr-tmpl templates, scr-look lookahead, scr-rel contrastive) all assumed a READ problem (the
query cannot tell two stored keys apart). There is a second possibility that none of them could fix: ERASURE AT WRITE. The
delta rule writes S ← S + β k (v − Sᵀk)ᵀ, i.e. it first removes whatever the new key currently retrieves. If the held-out
city key ("Records show that X was born in") and year key ("X was born back in") are nearly the same, writing the second
one replaces the first one's value. The city value is then gone from the block and no query can bring it back. That fits
"answers the person's year", and also explains why read-side training made it worse rather than better. Literature: delta-
rule corrections interfere along shared key directions (KronLSTM / Kronecker delta rule preprint, arXiv 2610.26834); exact
side memories for what the recurrent state forgets (arXiv 2607.02303); relation-as-explicit-key memories (Liu et al.,
TACL 2022, Relational Memory Augmented LMs).
(An offline attempt to relate the logged diag examples to sentence order failed: regenerated episodes did not match the
diag episodes, so this needs logging on the GPU.)

Planned, in order:
0. Eval-only diagnostic on runs/scr-tmpl/graft.pt: per city question log (a) whether the city sentence comes before or after
   the year sentence in the person's line, (b) the cosine of the stored city and year keys, (c) an ORACLE read: query the
   block with the stored city key itself. Oracle wrong → erased at write (fix the write). Oracle right, real query wrong → read
   problem. Erasure predicts: city fails mostly when the year sentence comes AFTER it, and the key cosine is high.
1. If erasure: storage without overwriting inside the person block (blocks are tiny, ~40 tokens / 6 facts): an exact
   per-person KV list read by softmax, or additive writes without the erase term, or an erase gated on key novelty.
2. If read: ambiguous-cue TRAIN templates (the same cue before city and year, e.g. "{n} was born in {x}." for both; same for
   job/employer), so the train set itself contains the ambiguity and the value-type key part gets a training signal; with
   the value-type key computed from the value token's EMBEDDING (clean type) instead of its contextual hidden state.

### 2026-11-20 — Erase-vs-read diagnostic (runs/erase-tmpl): BOTH, and a template confound
`--eval-only runs/scr-tmpl/graft.pt --erase-diag`, the same 5 test episodes per size as diag-tmpl. Per fact: read the
person's block with the fact's own STORED key (oracle). Per question: read the block with the real query of each read layer.
(n facts per relation: 40 / 160 / 640 at 8 / 32 / 128 people; questions ~25 per cell.)

Key similarity (cosine, mean over heads): city–year .71 at every size; every other pair .06–.30.

Oracle read (stored key → value), 8 / 32 / 128:
- city .70 / .76 / .75 (wrong → mostly year, some street); year .88 / .82 / .83 (wrong → city); job, employer, street ≥ .99.
- ORDER effect (delta rule: the later write overwrites the earlier one):
  year correct .76 / .65 / .68 when city is written AFTER it, vs 1.00 / .99 / .98 when city comes before;
  city correct .63 / .67 / .67 when year is written after it, vs .76 / .85 / .82 when year comes before.
  → Erasure is real: about 1/4 of city facts and 1/6 of year facts are lost from the block before any question is asked.

Real query (question → read):
- city cloze .22 / .00 / .13, city qa .57 / .52 / .46, much lower than the oracle's .70–.76. So most of the city loss
  is a READ problem on top of the erasure; for cloze city almost entirely read.
- year real 1.00 even where the year value was partly erased: the query lands in the shared city/year direction, and year wins.

Why the read goes to year: the TRAIN templates. Train city templates never put the city right after "born in"
("born in the city of {x}", "born in a city named {x}", "comes from {x}"), but train YEAR templates do put the value right
after "in" ("came into the world in {x}", "birth took place in {x}", "born in the year {x}"). The held-out city template
"Records show that {n} was born in {x}." therefore looks like a train YEAR template, and the learned key and query map it
to year. The held-out year template "was born back in {x}" sits in the same place. This is a confound in the world's
template split, not a capacity limit: the training data never showed "in {x}" before a city, so nothing could learn that
the value's type has to decide.

Consequences for the fix:
1. Train templates (still disjoint from test): city values directly after "in" with birth/childhood verbs, so "in {x}"
   is followed by both cities and years in training. Only then can the value-type part of a key (lookahead) learn anything
   (explains why scr-look and scr-rel failed: no such ambiguity in train).
2. The erasure (~1/4 of city facts) needs a write-side change: keys that differ by value type (lookahead from the value
   token's embedding) and/or a block write that does not overwrite (additive or exact per-person KV).

### 2026-11-20 — Ambiguous-cue templates + embedding lookahead (code, not yet run)
- `--ambig-templates` (world.AMBIG_DOC, implies `--more-templates`): TRAIN-only doc templates where "in {x}" is followed
  by a city as often as by a year (5 each now; before: city 0, year 2), two of them literally shared between city and
  year ("came into the world in {x}", "birth took place in {x}", "first opened their eyes in {x}"). Same for work: "spends
  every working day as a {x}" (job) / "at {x}" (employer), and one shared job/employer template. Checked: no AMBIG
  template is a test template of any relation, and test episodes (seeded) are byte-identical before/after.
  Known small noise: when a person's city and year draw the same shared template, that person's cloze question is
  ambiguous in training (rare: ~1/13 x 1/11 of people for one shared template).
- `--look-src embed`: the lookahead part of the key is k2(LayerNorm(embedding of the value token)) instead of
  k2(value token's layer-15 hidden state), so it carries only the value's identity/type, not the words before it.
  k2 still zero-initialized. relation_loss and erase_diag updated to the new key signature; old checkpoints load unchanged.

### 2026-11-20 — Ambiguous-cue templates fix most of city (runs/scr-ambig, runs/scr-ambig-look)
Both = scr-tmpl config + `--ambig-templates`; scr-ambig-look adds `--lookahead --look-src embed`. Two T4s in parallel,
~40 min train each, healthy (hit 1.000). Screen n=125 per cell; per-relation cells ~25 questions (CI about ±.18).

Memory, strict (8 / 32 / 128):

| run | cloze | qa |
|---|---|---|
| scr-tmpl | .800 / .840 / .800 | .840 / .872 / .864 |
| scr-ambig | **.968 / .928 / .896** | .856 / .896 / .904 |
| scr-ambig-look | .912 / .880 / .864 | .880 / .872 / .864 |

Per relation, memory:
- cloze city: scr-tmpl .04 / .00 / .04 → scr-ambig 1.00 / .74 / .85 → ambig-look .92 / .79 / .85.
- qa city: .41 / .52 / .43 → .78 / .69 / .78 → **.93 / .83 / .91** (lookahead helps qa city).
- cloze year: 1.00 → .87 / .96 / .80 → .78 / .70 / .66 (lookahead hurts year: the confusion now partly goes the other way).
- qa employer: .96 / .95 / .83 → .62 / .81 / .74 → .65 / .86 / .52 (WORSE than scr-tmpl in both).
- job, street, cloze employer ~.94–1.00.
Context arm (`:cf` qa) .95 / .90 / .69; memory/context with `:cf`: qa@32 scr-ambig 1.00, cloze@32 1.12.
Bar (strict): PASS in both, with the largest margins so far (scr-ambig cloze@32 1.12, qa@32 1.19, cloze@128 1.42, qa@128 1.64).

Reading:
- Confirms D23: the city failure was mostly the train-template confound. Showing "in {x}" before cities in training
  lifts held-out cloze city from ~0 to .74–1.00 and total memory cloze by +.10–.17, with no loss elsewhere in cloze.
- The embedding lookahead adds on qa city (+.13 on average) but costs cloze year (−.16) and does not beat templates
  alone in total. Not adopted for now (the year drop suggests the value-type part pulls year keys toward city keys).
- New regression: qa employer fell from ~.9 to ~.6–.8. Likely cause: the new shared job/employer template ("Ask about
  {n}'s work and you hear {x}.") and "spends every working day as/at", which make job and employer keys more alike. To check
  with the erase diagnostic (employer↔job cosine and oracle).

### 2026-11-20 — Erase diagnostic on scr-ambig (runs/erase-ambig)
Same protocol as erase-tmpl, graft runs/scr-ambig/graft.pt. 8 / 32 / 128 people.

City↔year (key cosine .71 → .66):
- oracle city .70–.76 → .90–.92; year .82–.88 → .80–.82.
- Order effect still sharp and now SYMMETRIC: a fact is read back 1.00 when its sibling was written BEFORE it, but only
  .79–.83 (city) / .63–.67 (year) when the sibling is written AFTER it. The later write wins.
- Real-query reads are now close to the oracle (cloze city .67–1.00, qa city .74–.81; cloze year .80–.90). So the
  remaining city/year loss is mostly ERASURE AT WRITE; the read side is largely fixed by the templates.
Employer:
- oracle .99–1.00: every employer fact is stored. job–employer key cosine rose .19 → .49 but causes no overwriting.
- real qa employer .70–.79; wrong reads now go to CITY (27 of 210 layer-reads) and job (13); before, to job (22).
  A READ problem. Likely the test question "Q: Where is {n} employed?": in training, "Where ..." questions only ever ask
  for a city or a street, the same kind of confound as "in {x}" before.

Plan:
1. Read side, employer: train employer questions starting with "Where" ("Q: Where does {n} work?", ...), still disjoint
   from the test questions. Same idea as the "in {x}" templates.
2. Write side, city/year: a block write that does not erase. Each person block holds ~6 facts, so a plain additive
   (Hebbian) write S = Σ β k vᵀ is enough: with key cosine .66 the stored city is read back as v_city + .66 v_year,
   still nearest to v_city, and the result no longer depends on the order.

### 2026-11-20 — Where-questions + additive block write (code, not yet run)
- `--where-qs` (world.WHERE_QS): TRAIN employer questions beginning with "Where" ("Q: Where does {n} work?", "Q: Where
  does {n} have a job?", "Q: Where is {n} on the payroll?"). Asserted disjoint from every relation's test questions; test
  episodes byte-identical.
- `--write-rule additive` (LinearDeltaMemory, used by the entity blocks): S = S0 + Σ_t β_t k_t v_tᵀ, with no erase term and
  no decay, so the block does not depend on write order. Risk: every token the gate lets through is superposed (a block
  is ~40 tokens); the delta rule partly cleaned that up by overwriting. The write gate β (trained) must keep filler
  writes small; watch wgate and the oracle reads.
Planned screens (scr-ambig config): scr-where = `--ambig-templates --where-qs`; scr-add = the same + `--write-rule additive`.
scr-where vs scr-ambig isolates the questions; scr-add vs scr-where isolates the write rule.

### 2026-11-20 — scr-where and scr-add (runs/scr-where, runs/scr-add)
Both use the scr-ambig config + `--where-qs`; scr-add also uses `--write-rule additive`. 800 steps on T4, same eval episodes
as scr-ambig (paired). Both pass the bar (scr-add fails hop@32, .4 vs .5; hop is not part of D7). Generic loss is unchanged.

Memory (strict), 8 / 32 / 128 people:
| run | cloze | qa | all_single |
|---|---|---|---|
| scr-ambig | .97 / .93 / .90 | .86 / .90 / .90 | .92 / .92 / .90 |
| scr-where | .91 / .81 / .85 | **.96 / .94 / .97** | .94 / .88 / .91 |
| scr-add | .94 / .91 / .91 | .86 / .88 / .86 | .90 / .90 / .89 |
Context at 32: qa .74 (.92 :cf), cloze .79. scr-where memory/context at 32 people: qa 1.27, cloze 1.02.

Per relation (memory), 8 / 32 / 128:
| cell | scr-ambig | scr-where | scr-add |
|---|---|---|---|
| qa employer | .62 / .81 / .74 | **1.00 / 1.00 / 1.00** | .88 / 1.00 / .96 |
| qa city | .78 / .69 / .78 | **.96 / .97 / .91** | .63 / .59 / .48 |
| cloze city ("grew up in") | **1.00 / .74 / .85** | .69 / .47 / .54 | .69 / .53 / .65 |
| cloze year | .87 / .96 / .80 | 1.00 / 1.00 / 1.00 | 1.00 / .96 / .94 |
| cloze job | 1.00 / .94 / 1.00 | 1.00 / .44 / .80 | 1.00 / .94 / 1.00 |
(Cells are small: cloze city has 19–26 items per point, so ±1 item ≈ ±.04–.05.)

Readout:
- The "Where" questions fix qa employer completely (→ 1.00 at every size) and also lift qa city by about +.2: the old
  confusion went both ways (employer read as city and city read as employer). D25's read-side diagnosis is confirmed.
- But cloze city drops back by about .3 and cloze year goes to 1.00. City and year trade off: the held-out cloze cue
  "{n} grew up in" now falls toward year. The fix moved the boundary between "in"-cued values, it did not remove it.
- The additive write does NOT help cloze city (.69/.53/.65 vs .69/.47/.54 for delta) and it breaks qa city (.48 at 128;
  e.g. "In which city was {n} born?" → "1910"). With no erase term, the stored city sits on top of the year (key
  cosine ~.66) and every filler token the gate lets through, and the read can no longer tell them apart. Negative result:
  the order-independent write costs more in crosstalk than it saves in erasure. Delta stays.
- So in this config the remaining cloze-city error is no longer explained by write order: removing erasure fixes nothing.
  It is most likely a read/cue problem for the one held-out template "grew up in". To check: the erase diagnostic on
  runs/scr-where/graft.pt (oracle vs real for cloze city). If the oracle is high and real is low, it is the read.

### 2026-11-20 — Erase diagnostic on scr-where (runs/erase-where)
Same protocol as erase-ambig, graft runs/scr-where/graft.pt, 5 episodes at 8 / 32 / 128 people.

| | 8 | 32 | 128 |
|---|---|---|---|
| city oracle | .95 | .98 | .98 |
| city oracle, sibling written after / before | .90 / 1.00 | .99 / .98 | .97 / .99 |
| city real cloze ("grew up in") | .74 | .60 | .58 |
| city real qa | .96 | .91 | .80 |
| year oracle | .85 | .83 | .82 |
| year oracle, sibling written after / before | .76 / .95 | .77 / .89 | .73 / .93 |
| year real cloze / qa | 1.00 / .98 | 1.00 / 1.00 | 1.00 / 1.00 |
| employer oracle / real qa | 1.00 / .92 | .99 / 1.00 | 1.00 / .97 |

Readout:
- City is now STORED almost perfectly (.95–.98) and no longer depends on write order. In this graft the city write wins
  the city/year collision: oracle year errors go to city (97 of 640 at 128 people).
- Held-out cloze city is a pure READ failure: stored .98, read back .58–.74. When it is wrong, the query reads YEAR, and
  usually at all three read layers at once (year,year,year: 5 / 7 / 9 questions at 8 / 32 / 128). qa city reads are mostly
  right; their few errors are mixed.
- Year: the oracle is .82 but real reads are 1.00. The real year query still retrieves the year even when the year key's own
  slot was partly overwritten by the city write. So real-query accuracy is not bounded by the oracle in the way we
  assumed; the read uses more than the one stored key.
- This explains scr-add: removing erasure could not help cloze city, because cloze city was never being erased here.
- Diagnosis: the held-out prompt "{n} grew up in" is mapped to the year query. Training has no "grew up"-style city prompt
  apart from "spent their childhood in" and "was born and raised in"; the "Where" questions shifted the query boundary so
  this prompt now lands on the year side.

Options (cheap first):
1. More train city prompts about upbringing and home, kept disjoint from the test prompts ("was raised in", "spent their
   early years in", "calls {x} their hometown", "is from"), plus year prompts with explicit year wording, so "in" alone
   stops deciding the relation.
2. A read that lets the frozen LM decide: read the top-2 relation candidates and inject both, so the base model's own prior
   ("grew up in" → a place) picks between city and year. A larger change; only if (1) does not close the gap.

### 2026-11-20 — Upbringing / hometown city prompts (code, not yet run)
- `--upbring` (world.UPBRING_DOC, `upbring_templates()`), used on top of `--ambig-templates --where-qs`. TRAIN only.
  - city (7): "was raised in", "spent their early years in", "was brought up in", "calls {x} their hometown", "is
    originally from", "'s hometown is", "As a child, {n} lived in".
  - year (4), naming the year: "'s birth year was", "was born during the year", "The calendar year of {n}'s birth is",
    "was born in the year of".
- Asserted disjoint from every relation's test templates, both as full templates and as cloze prefixes (so no train cloze
  prompt equals a test cloze prompt such as "{n} grew up in"). Checked locally: test episodes byte-identical with and
  without the flag; all 11 templates appear in train episodes; "grew up in" never appears in train.
- Train city templates 13 → 20, year 11 → 15.
Planned screen: scr-upbring = scr-where config + `--upbring`. Target: cloze city back to ≥ .85 at all sizes while keeping
scr-where's qa (employer 1.00, city ≥ .9) and cloze year. Then the erase diagnostic again if city is still low.

### 2026-11-20 — scr-upbring: VM lost before download (partial result)
The Colab VM disappeared (DNS failure, then `colab ls`: no sessions) during the 128-person eval, before the results were
downloaded. graft.pt, results.json and the 128 numbers are lost. Partial numbers read from the live log at 8 / 32 people
(memory, strict):
- cloze city .65 / .58 (scr-where .69 / .47), cloze year 1.00 / 1.00, qa employer 1.00 / .95, qa city .96 / .86;
  qa .94 / .94, cloze .90 / .86.
- Within noise, the upbringing prompts do not fix cloze city (19–26 items per cell). Provisional: paraphrase coverage is
  not the lever; the cloze query at the final "in" barely encodes which relation is asked.
Also: the waiter treated a colab connection-error message as "finished" (it only tested that grep's output was not "0").
Waiters must test for a numeric count > 0.

### 2026-11-20 — scr-upbring rerun (runs/scr-upbring)
Same config as the lost run (scr-where + `--upbring`), fresh T4. Passes the bar (cloze@32 1.04, qa@32 1.18, cloze@128 1.34,
qa@128 1.40). Generic loss is unchanged. The final graft and results were downloaded (the early graft the waiter grabbed at
poll 3 was a checkpoint; it was overwritten by the final one).

Memory (strict), 8 / 32 / 128:
| cell | scr-ambig | scr-where | scr-upbring |
|---|---|---|---|
| cloze | .97 / .93 / .90 | .91 / .81 / .85 | .89 / .91 / .86 |
| qa | .86 / .90 / .90 | .96 / .94 / .97 | .86 / .90 / .90 |
| cloze city | 1.00 / .74 / .85 | .69 / .47 / .54 | .65 / .63 / .58 |
| cloze year | .87 / .96 / .80 | 1.00 / 1.00 / 1.00 | .96 / .96 / .97 |
| qa city | .78 / .69 / .78 | .96 / .97 / .91 | .59 / .72 / .65 |
| qa employer | .62 / .81 / .74 | 1.00 / 1.00 / 1.00 | 1.00 / .95 / 1.00 |

Readout:
- The upbringing prompts do not fix cloze city (.58–.65, against scr-where's .47–.69). Negative result.
- qa city falls back to scr-ambig's level (.59–.72). qa employer stays fixed.
- RUN-TO-RUN NOISE: the lost run (same code, same seed, same flags) gave qa city .96 / .86 at 8 / 32; this rerun gives
  .59 / .72. Training is not deterministic on the GPU, and on cells of ~20–30 items the spread between two runs of the
  same config reaches ~.3. Several earlier single-run conclusions about one relation cell (D24–D26) were within this
  spread. Totals over all relations (n=125 per kind) move less (qa .94 vs .86 at 8).
- Consequence for method: one run per config is not enough to compare per-relation cells. From now on, decisions about
  a single cell need ≥ 2 training seeds and more eval episodes (`--eval-eps` 20 instead of the screen's 5), or must be based
  on the erase diagnostic's larger fact counts (160–640 facts per relation).

### 2026-11-20 — Top-K candidate read (code, not yet run)
Motivation (D27): cloze city is stored (oracle .98) but the query at the final "in" of "{n} grew up in" reads the year.
The frozen model already knows "grew up in" → a place; the single memory read decides before it can use that.

- `--n-cand K` (bb2/slots.py SlotRead): each read layer has K candidate memory queries (q projects to K·d_q). Each
  candidate reads the person block, and its readout becomes one extra key/value slot. The pretrained attention scores the
  K slots and the context in ONE softmax: out = w_ctx·o_ctx + Σ_k w_k·v_k, so the frozen query (which carries "a place
  comes next") chooses among the candidates. K=1 is exactly the old read (same code path).
- Retrieval loss with K>1 (train.retrieval_loss): multiple-choice learning, min over candidates of the InfoNCE loss + 0.05 ×
  the mean. Only the best candidate is pulled to the answer, so on cues that are ambiguous in TRAINING (the shared
  ambig templates such as "first opened their eyes in", used for both city and year) the candidates can split between
  relations instead of averaging them. The mean term keeps every candidate trained.
- Erase diagnostic with K>1: the "real" read per layer is the candidate with the largest attention weight (mean over
  heads); `any_ok:{kind}` reports whether ANY candidate read the right relation, i.e. the ceiling a perfect chooser reaches.
- Local CPU test (scratchpad tests/test_topk.py, fake Qwen attention): two identical candidates == one candidate with
  bias + ln 2 (max diff 1.6e-7); rows with no matched name get exactly the context-only output; gradients reach both
  candidate queries through the attention path and through retrieval_loss; MCL loss with identical candidates = 1.05 ×
  the single loss.
- Cost: K× the recall and slot projections at 3 layers; negligible next to the 0.8B core.
Planned screen: scr-top2 = scr-where config + `--n-cand 2`, then the erase diagnostic on its graft. Read: real_ok vs any_ok
for cloze city. If any_ok is high but real_ok is low, the candidates are right and the chooser is the problem; if any_ok is
low too, the candidates did not split. Given D28, run 2 seeds before concluding on one cell.

### 2026-11-21 — scr-top2, seeds 0 and 1 (runs/scr-top2-s0, runs/scr-top2-s1)
scr-where config + `--n-cand 2`, two training seeds, one T4 each. Both pass the bar. Generic loss is unchanged. Training
looks normal (ret .006 at step 800 on both, wgate ~.19).

Memory (strict), 8 / 32 / 128:
| cell | scr-where (s0) | top2 s0 | top2 s1 |
|---|---|---|---|
| all_single | .94 / .88 / .91 | .94 / .92 / .90 | .88 / .89 / .87 |
| cloze | .91 / .81 / .85 | .92 / .89 / .85 | .94 / .90 / .88 |
| qa | .96 / .94 / .97 | .95 / .96 / .95 | .82 / .87 / .86 |
| cloze city | .69 / .47 / .54 | .62 / .37 / .46 | **.92 / .89 / .81** |
| cloze year | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / .91 | .87 / .78 / .86 |
| qa city | .96 / .97 / .91 | .93 / .83 / .78 | .67 / .79 / .61 |
| qa employer | 1.00 / 1.00 / 1.00 | .96 / 1.00 / .96 | .73 / .95 / 1.00 |
| qa street | .86 / .74 / .93 | .93 / 1.00 / 1.00 | .83 / .61 / .75 |

Readout:
- The two seeds of one config land on OPPOSITE sides of the city/year trade-off. Seed 0 looks like scr-where (cloze city
  low, year 1.00, qa strong). Seed 1 looks like scr-ambig (cloze city .81–.92, but cloze year and qa city lower).
- Across every run so far (ambig, where, upbring, top2 ×2) the same seesaw appears: when held-out cloze city is high,
  cloze year and/or qa city are lower, and the reverse. Totals stay in a narrow band (all_single .87–.94). Which side a
  run lands on depends on the seed at least as much as on the change being tested.
- So the top-2 read does not systematically fix cloze city. With 2 seeds: mean cloze city .77 / .63 / .64, against a
  single scr-where run at .69 / .47 / .54. That is not distinguishable with this noise.
- What is not known yet: whether the two candidates split by relation at all. If they do (any_ok high) and the attention
  chooses wrong, the read is fine and the chooser is the problem; if they do not, MCL did not create diversity. The erase
  diagnostic on both grafts answers this (any_ok:cloze for city).
- Methodological point for the paper: these held-out-template cells sit on a trade-off whose side is set by training
  noise. A fix has to move BOTH sides (city and year high in the same run), and that must hold over seeds.

### 2026-11-23 — Erase diagnostic on both top-2 grafts (runs/erase-top2-s0, runs/erase-top2-s1)
Same protocol (5 episodes at 8 / 32 / 128). With K=2 the diagnostic records, per read layer, what each candidate reads
and the attention weight on each; `real` = the candidate with the larger weight, `any` = either candidate right.

| | s0: 8 / 32 / 128 | s1: 8 / 32 / 128 |
|---|---|---|
| city oracle | 1.00 / .98 / .98 | 1.00 / .99 / .99 |
| cloze city, real | .72 / .68 / .69 | .91 / .81 / .81 |
| cloze city, ANY candidate | **.97 / .98 / .97** | **1.00 / .98 / .99** |
| cloze year, real | .84 / .77 / .85 | .86 / .80 / .83 |
| cloze year, ANY candidate | **1.00 / 1.00 / .99** | **.99 / .94 / .96** |
| qa city, real / any | .80 / .84 / .73 — .95 / .97 / .90 | .77 / .74 / .61 — .84 / .84 / .71 |

Readout:
- The candidates DO split by relation. For cloze city questions the pair read is (city, year) in 115 of 213 layer-reads
  (s0) and 76 of 213 (s1); for cloze year questions (city, year) in 94 / 101 of ~240. So MCL created the diversity it was
  meant to create, exactly on the city/year confusion.
- A perfect chooser would give cloze city .97–.99 AND cloze year .94–1.00 in the SAME run, on BOTH seeds: the D29 success
  criterion is reachable by the read itself.
- The chooser is the problem. When the two candidates disagree and one is right, the attention picks the right one 213 of
  371 times (.57, s0) and 184 of 361 (.51, s1): chance. The memory slots also get little mass (mean weight .02 per slot).
  The frozen attention query does not separate "a place comes next" from "a year comes next" in the slot-key subspace,
  and the qa loss alone did not teach wk to expose that.
- This also explains the seed seesaw: with a chance-level chooser, which side wins is decided by small training-noise
  biases in the slot keys.

Next: a chooser that uses the frozen LM's prior directly. For each candidate, decode its readout to the nearest value
token, and score it by the base LM's own log-probability of that token at the query position (memory off). The base
model does not know the person, but after "{n} grew up in" it puts far more mass on city names than on years. No new
parameters, held-out templates are handled by the LM itself. It can be tested in the erase diagnostic on the existing
grafts (eval-only, no training).

### 2026-11-23 — LM-prior chooser, tested on both top-2 grafts (runs/lmchoose-s0, runs/lmchoose-s1)
Erase diagnostic + chooser: per read layer, decode each candidate's readout to its nearest vocab token (full vocabulary,
no access to the person's facts) and pick the candidate whose token the base model (memory off) rates most likely at the
query position. `lm_ok` next to `real_ok` (attention's choice) and `any_ok` (either candidate).

| | s0 cloze: real / any / LM | s1 cloze: real / any / LM |
|---|---|---|
| city @8 / 32 / 128 | .73 .99 **.45** / .67 .97 **.40** / .76 .91 **.51** | .87 1.00 **.67** / .77 1.00 **.49** / .78 1.00 **.59** |
| year @8 / 32 / 128 | .88 1.00 1.00 / .75 1.00 1.00 / .83 .99 .99 | .83 .97 .97 / .75 .94 .94 / .84 .96 .96 |
Other relations: the LM choice is about equal to the attention's choice (job, employer, street within a few points).
When the candidates disagree and one is right, the LM chooser is right 165 / 373 (.44, s0) and 193 / 363 (.53, s1): no
better than the attention.

Why: the year always wins. Qwen's tokenizer splits " 1978" into " " + digits, so every year candidate decodes to the
bare-space token " " (783 of 783 year candidates). The base model gives " " a log-prob of about −1.4 after the cloze city
cue, while a specific city name gets about −9.4. Comparing one specific city against the generic year-start token is
not a fair test of "place vs year": this is the surface-form competition problem (Holtzman et al., 2021, "Surface Form
Competition: Why the Highest Probability Answer Isn't Always Right"), made extreme by digit tokenization.
Side result: some candidate decodes to the exact answer token in .94–.95 of layer-reads, so the readouts are sharp.

Fixes to try (eval-only again, no training):
1. PMI scoring (Holtzman et al.'s domain-conditional PMI): score = log P(tok | prompt) − log P(tok | a neutral premise), so
   tokens that are likely everywhere (" ") lose their advantage.
2. Score the full value, not its first token: decode a candidate to its nearest stored VALUE STRING class by reading
   2–4 tokens with teacher forcing ("1978" vs "Dakar"), and compare the LM's sequence log-probs (also length-normalized).
3. Type-level mass: compare the LM's total probability on all city tokens vs all digit-start tokens (needs a type
   lexicon, so less general).
(1) is the cheapest and the standard answer in the literature.
