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
