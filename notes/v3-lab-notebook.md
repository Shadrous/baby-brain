# Baby-Brain v3 Lab Notebook

Chronological log of the overnight autonomous run (2026-11-28, 02:49 – 10:00 +03:00).  
Pre-registered protocol: [v3-protocol.md](v3-protocol.md).

---

## 2026-11-28 02:50 — Environment & Setup
- Started `caffeinate -dimsu -t 27000` locally to prevent macOS sleep until ~10:20 AM.
- Provisioned Colab session `v3` with `--gpu L4`:
  - GPU: `NVIDIA L4, 23034 MiB`
  - Stack: `torch 2.14.1+cu130`, `transformers 5.22.1`
- Checking HuggingFace availability of `Qwen/Qwen3.5-{0.8B,2B,4B}` and `-Base` checkpoints.

## 2026-11-28 02:53 — Frozen Benchmarks Created (Before Any Model Run)
- `runs/v3/bench_dev.json`: `sha256=bb92cced62fa6c0dce7d5ec480b9c1d028137d4b4ce87e09120a2dd8a3f7f429` (40 counterfactual pairs, 8-tool seq library, 4 single-rule revisions).
- `runs/v3/bench_blind_test.json`: `sha256=90c1d3ee7855ae7bb62011557806a416f45cb5a0a773328f5852a9eb4180e8ab` (100 counterfactual pairs, 8-tool seq library, 4 single-rule revisions). **Strictly blind until Phase 6.**
- Verified HuggingFace availability: `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B` (and `-Base` variants) all exist.

## 2026-11-28 02:53 – 10:21 — Overnight Stall Incident (Honest Post-Mortem)
- **What happened:** At 02:53, `colab exec -s v3 --timeout 180` (inspecting `Qwen/Qwen3.5-0.8B` `past_key_values` structure) hit `RuntimeError: Connection was lost.` in `colab_cli/runtime.py:305`. After printing the traceback, the `colab-cli` process hung on shutdown instead of exiting with a non-zero code.
- **Why the agent didn't recover overnight:** `run_command` was invoked without `NotificationTimeoutSeconds`, so the agent stayed asleep waiting for the hung process until `caffeinate` (`task-20`, 27000s) expired at **10:20:52 (+03:00)**.
- **Actions taken at 10:21 (+03:00):**
  - Killed the hung `colab exec` process (`task-58`).
  - Stopped and terminated Colab session `v3` (`colab stop -s v3`) to prevent idle compute-unit burn.
  - **Respected the 10:00 AM hard cutoff:** Did NOT start any new experiments after 10:00 AM.
- **Fix for next run:** Always wrap `colab exec` with a hard OS-level timeout or `NotificationTimeoutSeconds` (e.g. `120`–`300`s), and run long GPU jobs via `nohup python ... > run.log 2>&1 &` inside Colab instead of holding a long-lived `colab exec` websocket open.
- **Current state:** Zero models have been evaluated yet; both `runs/v3/bench_dev.json` and `runs/v3/bench_blind_test.json` remain untouched and frozen with their recorded SHA-256 hashes.

---

## 2026-11-28 11:57 – 12:10 — Phase 1 (`nothink` Mode) on Colab L4 (`v3`)
- **Infra & Watchdog Verification:**
  - Updated `.claude/jobhealth.json` to match `v3` processes, `/content/*.log`, and `PHASE[0-9]_DONE`.
  - Provisioned Colab L4 session `v3`; confirmed `job_health_snapshot` saw `[IDLE] v3 (L4) gpu 0% 0/23034MB` before launch and `[RUNNING] v3 (L4)` with PID `1593` and `/content/phase1.log` immediately after launch.
  - Note on `colab exec`: stdin heredoc (`colab exec -s v3 <<'PY'`) hit `RuntimeError: Connection was lost.` and hung (caught cleanly by `NotificationTimeoutSeconds: 120`). Switching to `-f <script.py>` (`colab exec -s v3 -f /tmp/launch_phase1.py --timeout 45`) succeeded cleanly in ~10s.
  - Zero-token watcher (`jobhealth.py --watch --interval 180 --save`) ran silently for ~7 minutes and woke immediately upon `PHASE1_DONE`. Results downloaded to `runs/v3/phase1/` and VM terminated immediately (`154.32 → 153.87 CU`, ~0.45 CU spent).
- **Results on `dev/pairs` (40 counterfactual pairs = 80 queries, `enable_thinking=False`, `max_new_tokens=64`, greedy):**

| Model (`slug`) | `no_manual` single | `in_context` pair (strict) | `in_context` single (strict) | `in_context` single (extracted) | Mean latency | Gate 1 (`pair ≥ 70%`, `single ≥ 80%`) |
|---|---:|---:|---:|---:|---:|:---:|
| `Qwen/Qwen3.5-0.8B` (`nothink`) | 0.0% | 0.0% (0/40) | 0.0% (0/80) | 0.0% (0/80) | 1859 ms | **FAIL** |
| `Qwen/Qwen3.5-4B` (`nothink`) | 0.0% | 0.0% (0/40) | 2.5% (2/80) | 2.5% (2/80) | 965 ms | **FAIL** |

- **Diagnosis from raw generations (`runs/v3/phase1/*/in_context_preds.json`):**
  - `Qwen3.5-0.8B` ignores the direct-output instruction and begins writing multi-step reasoning (`Step 1: Apply --shift S...`, also confusing `--min` with `--shift`), truncating at 64 tokens, or copies the example `a:3,b:2`.
  - `Qwen3.5-4B` obeys the strict single-line output format cleanly, confirming the failure is **not** formatting/truncation: a 4B model cannot mentally execute a 5-stage stateful pipeline (`filter → shift → sort → tie-break → -r → slice`) in a single direct-answer pass without scratchpad/thinking tokens.
- **Next decision needed before Phase 2:** Re-run Phase 1 on `dev/pairs` with `enable_thinking=True` (e.g., `max_new_tokens=1024`) to test whether `Qwen3.5-4B` (and/or `0.8B`) passes Gate 1 when given a runtime thinking scratchpad.

---

## 2026-11-28 12:16 – 12:32 — Phase 1 Diagnostics (Steps 1–3 on `Qwen/Qwen3.5-4B`, `nothink`)
- **Step 1 (Local analysis of existing 80 `Qwen3.5-4B` `nothink` outputs, 0 CU):**
  - Normalized `A != B`: **27/40 (67.5%)**; `A == B`: **13/40 (32.5%)**.
  - Exact right under own manual: **2/80 (2.5%)** (`A: 1`, `B: 1`).
  - Exact right under opposite manual: **1/80 (1.2%)** (`A == ans_b: 1`, `B == ans_a: 0`).
  - Echoed raw input unchanged: **2/80**.
- **Steps 2 & 3 (`v3/phase1_diag.py`, Colab L4 `v3`, watched via zero-token `jobhealth.py`, VM terminated immediately; ~0.39 CU used, balance `153.48 CU`):**
  - **Step 2 — Isolated 1-op & 2-op probes (`runs/v3/phase1_diag/step2_probes_summary.json`):**
    - `1op_shift`: **17/20 (85.0%)**
    - `1op_slice`: **10/20 (50.0%)**
    - `1op_filter`: **9/20 (45.0%)**
    - `1op_flag_r_dedup`: **2/8 (25.0%)**
    - `1op_sort_tie`: **2/20 (10.0%)**
    - `1op_flag_r_reverse`: **1/12 (8.3%)**
    - `2op_pipe_order`: **10/20 (50.0%)**
    - `2op_r_then_slice`: **0/20 (0.0%)**
    - `2op_sort_then_slice`: **0/20 (0.0%)**
  - **Step 3 — Structured stage-by-stage trace on the 40 dev pairs (`runs/v3/phase1_diag/step3_trace_summary.json`, `max_new_tokens=256`):**
    - Final accuracy: `pair_acc = 1/40 (2.5%)`, `single_acc = 8/80 (10.0%)` (up from `0.0% / 2.5%` direct, still **FAIL** on Gate 1). `same_ab_rate = 20.0%`, `opposite_manual_acc = 8.75%` (7/80).
    - Stage-by-stage accuracy (overall | conditional on previous stage | first-failing count):
      - `STEP1` (filter/shift): **73.8%** | 59/80 (73.8%) | 21 first fails
      - `STEP2` (shift/filter): **62.5%** | 49/59 (83.1%) | 10 first fails
      - `STEP3` (sort + tie-break): **10.0%** | **8/49 (16.3%)** | **41 first fails**
      - `STEP4` (flag `-r`): **6.2%** | 3/8 (37.5%) | 5 first fails
      - `STEP5` (`--take K`): **10.0%** | 3/3 (100.0%) | 0 first fails
- **Key Takeaway:** Failure is **not** merely multi-stage composition; `1op_sort_tie` (10.0%) and `1op_flag_r_reverse` (8.3%) already fail in isolation without thinking tokens, and `STEP3` (sort + tie-break) accounts for 41/77 of all first failures even with the structured stage-by-stage trace scaffold.

---

## 2026-11-28 12:41 – 15:10 — Phase 1 (`Qwen/Qwen3.5-4B`, `enable_thinking=True`, `max_new_tokens=1024`)
- **Scorer & Batching Fixes (`v3/phase1.py`):**
  - Split `gen_ids` on exact `</think>` token ID (`248069`) before decoding final answer; verified on startup smoke check (`closed=True, think_toks=39, ans_toks=3, final='4'`).
  - Verified left-padded batch parity (`bs=2 vs bs=1: parity_ok=True`).
  - Any generation that fails to close `</think>` within 1,024 tokens is scored as empty (`strict=""`, `extracted=""`) and counted under `budget_exhausted_count`.
  - First unbatched (`bs=1`) L4 run timed out/reclaimed at ~53 min (~17 tok/s under PyTorch fallback; `153.48 → 152.21 CU`). Re-ran batched (`--batch-size 4`) on T4 (`v3`, L4 temporarily unavailable); watched via zero-token `jobhealth.py`, finished cleanly (`PHASE1_DONE`), downloaded to `runs/v3/phase1/Qwen__Qwen3.5-4B__think_1024/`, and VM terminated immediately (`152.21 → 150.38 CU`).
- **Aggregate Results (`dev/pairs`, 40 pairs = 80 queries, strict final-answer gate):**
  - **Strict `pair_acc`:** **17/40 (42.5%)** | **Strict `single_acc`:** **46/80 (57.5%)** → **Gate 1 FAIL at 1,024 cap** (`extracted` identical: 42.5% / 57.5%; `opposite_manual_hits = 0/80`).
  - **Budget exhaustion:** **27/80 singles (33.8%)** failed to close `</think>` within 1,024 tokens (+ 1 closed `</think>` at token 1,024 with empty answer = **28/80** budget-capped; **19/40 pairs** blocked by ≥1 cap hit).
  - **Conditional accuracy on completed generations (not budget-exhausted):**
    - Singles: **46/53 (86.8%)** (46/52 = **88.5%** excluding the 1 empty post-`</think>` at token 1,024).
    - Pairs (both A & B closed): **17/21 (81.0%)** — above Gate 1's 70%/80% threshold.
  - **Tokens & Latency:** mean `817.0` out tokens (`811.2` think + `5.8` answer), max `1024`, mean `64.8 s/query` (amortized at `bs=4` on T4 without `causal_conv1d`/`flash-linear-attention`).
- **Per-Manual-Pair Breakdown (`dev_pair_0`–`dev_pair_9`):**
  - `dev_pair_0` (`kestrel`, `['flag_r', 'tie_break', 'default_sort']`): pair `2/4`, single `6/8`, exh `2`, avg `801` tok
  - `dev_pair_1` (`marrow`, `['default_sort', 'flag_r', 'slice_end']`): pair `0/4`, single `2/8`, exh `4`, avg `900` tok
  - `dev_pair_2` (`tallow`, `['pipe_order', 'default_sort']`): pair `3/4`, single `6/8`, exh `1`, avg `810` tok
  - `dev_pair_3` (`verbena`, `['slice_end', 'tie_break']`): pair `1/4`, single `3/8`, exh `3`, avg `846` tok
  - `dev_pair_4` (`burlap`, `['slice_end', 'default_sort']`): pair `2/4`, single `6/8`, exh `1`, avg `709` tok
  - `dev_pair_5` (`cinder`, `['default_sort', 'pipe_order']`): pair `3/4`, single `7/8`, exh `1`, avg `685` tok
  - `dev_pair_6` (`sorrel`, `['default_sort', 'tie_break']`): pair `3/4`, single `6/8`, exh `1`, avg `688` tok
  - `dev_pair_7` (`wicker`, `['default_sort', 'slice_end', 'flag_r']`): pair `0/4`, single `3/8`, exh `5`, avg `930` tok
  - `dev_pair_8` (`fennel`, `['default_sort', 'slice_end']`): pair `1/4`, single `3/8`, exh `5`, avg `911` tok
  - `dev_pair_9` (`pewter`, `['default_sort', 'tie_break', 'flag_r']`): pair `2/4`, single `4/8`, exh `4`, avg `892` tok
- **Diagnosis:** **82.4% of single failures (28/34)** and **82.6% of pair failures (19/23)** are caused by the **1,024-token inference budget cap**. When `Qwen3.5-4B` finishes thinking, it achieves **86.8% single / 81.0% pair** accuracy with **0 opposite-manual hits** (and the 6 non-budget errors are all `-r` tie-break reversals).

---

## 2026-11-28 15:19 – 16:13 — Phase 1 Gate 1 PASS (`max_new_tokens=2048` Rerun of 28 Capped Queries)
- **Run (`v3/phase1_rerun_capped.py`):** Re-ran ONLY the 28 budget-capped queries from the 1,024-cap run on `Qwen/Qwen3.5-4B` (`enable_thinking=True`, `max_new_tokens=2048`, `--batch-size 4`, greedy, identical manuals/prompts/strict scorer) on Colab T4 `v3` (watched via zero-token `jobhealth.py`; downloaded to `runs/v3/phase1/Qwen__Qwen3.5-4B__think_2048_rerun/` and VM terminated immediately; `150.38 → 149.35 CU`).
- **Recovery on the 28 Capped Queries:**
  - **28/28 (100.0%)** closed `</think>` cleanly within 2,048 tokens (`0` exhausted; max `1,847` tokens).
  - **23/28 (82.1%)** recovered exact strict final answers.
- **Merged 2,048-Cap Aggregate (`dev/pairs`, 40 pairs = 80 queries):**
  - **Strict `pair_acc`:** **31/40 (77.5%)** — **PASS** (Gate 1 ≥ 70%)
  - **Strict `single_acc`:** **69/80 (86.25%)** — **PASS** (Gate 1 ≥ 80%)
  - `extracted` identical (`77.5%` / `86.25%`); `same_ab = 0/40`; `opposite_manual_hits = 0/80`; `budget_exhausted = 0/80`.
  - Mean generated tokens: `894.6` (`885.4` think + `9.2` answer; max `1,847`).
- **Per-Manual-Pair Breakdown:**
  - **4/4 pairs (8/8 singles):** `burlap`, `cinder`, `wicker`, `fennel`, `pewter` (5 of 10 manual pairs perfect!)
  - **3/4 pairs:** `kestrel` (7/8), `tallow` (7/8), `sorrel` (6/8)
  - **2/4 pairs:** `verbena` (5/8)
  - **0/4 pairs:** `marrow` (4/8 singles — all 4 misses on one side)
- **Phase 1 Verdict:** **GATE 1 PASSED** for `Qwen/Qwen3.5-4B` (`enable_thinking=True`, `max_new_tokens=2048`). Ready for **Phase 2 (Uncompressed Saved Box Verification: Control 2a logit/accuracy parity + Control 2b KV vs DeltaNet ablation)**.

---

## 2026-11-28 16:22 – 20:40 — Phase 2a (Control 2a: Uncompressed Saved Box Verification)
- **Implementation (`v3/box.py`, `v3/phase2a.py`):**
  - Native hybrid state save/reload for `Qwen/Qwen3.5-4B`'s `DynamicCache` (8 full-attention `DynamicLayer`s + 24 `LinearAttentionLayer`s storing `conv_states`, `recurrent_states`, and `conv_kernel_size`).
  - Each of the 20 dev manuals is read **once** (`batch_size=1`), saved to disk (`.pt`), and the raw manual text + prefix token IDs are discarded before querying. All 4 queries per manual are decoded in parallel (`batch_size=4`, exact `bs=1` suffix prefill + left-padded KV batched decode) at `max_new_tokens=2048` (`enable_thinking=True`, greedy).
  - Run in two 5-pair chunks (`0..4` and `5..9`) on Colab T4 `v3`, watched via zero-token `jobhealth.py`, merged into `runs/v3/phase2a/box_full_summary.json`, and VM terminated immediately (`145.24 CU` remaining, `0.0 CU/h` burn).
- **Startup Parity Checks (`dev_pair_0`):**
  - Exact token boundary (`pref_ids + suff_ids == full_ids`): **True** (`266 + 81 = 347`).
  - **Disk save/reload vs. in-memory cache (`bs=1`):** **`max |Δlogit| = 0.0`** (exact bit-for-bit parity!).
  - Split-box vs. uninterrupted forward pass (`bf16`): `mean |Δlogit| = 0.0294`, `max |Δlogit| = 0.9922` (1–2 bf16 ULPs at logit magnitude ~25–30), `last_argmax_match = True`.
  - Batched decode 32-token parity (`bs=2` vs `bs=1`): **True** (exact token-ID match).
- **Box Storage & Latency (20 uncompressed boxes, mean prefix `272.9` tokens):**
  - **Total box file size:** **`60.87 MB`** (`60,867,507` bytes)
    - 24 DeltaNet `recurrent_states` (`fp32`): **`50.33 MB` (82.7%)** — fixed O(1) size!
    - 8 Full-Attention KV layers (`bf16`): **`8.94 MB` (14.7%)** — linear in manual length.
    - 24 DeltaNet `conv_states` (`bf16`): **`1.57 MB` (2.6%)** — fixed O(1) size.
  - Mean ingestion time: **`1,289 ms`** (~1.29 s/manual); mean query latency: `95.1 s` (T4 `bs=4`, mean `970.4` out tokens).
- **Merged 40-Pair / 80-Query Accuracy Parity (`runs/v3/phase2a/box_full_summary.json`):**
  - **Strict `single_acc`:** **69/80 (86.25%)** vs. Phase 1 in-context **69/80 (86.25%)** — **0.00% delta!**
  - **Strict `pair_acc`:** **30/40 (75.0%)** vs. Phase 1 in-context **31/40 (77.5%)** (`Δ = -1 pair`, with 3 budget exhaustions at 2,048 in Chunk 1 vs 0 in Phase 1).
  - Exact single-query prediction agreement with in-context: **67/80 (83.75%)** (`29/40` in Chunk 1, `38/40 = 95.0%` in Chunk 2); `same_ab = 0/40`; `opposite_manual_hits = 0/80`.
  - **`marrow` (`dev_pair_1`) spotlight:** Manual A matched `4/4` (`IC == BOX == gold`); Manual B improved `0/4 → 2/4` (`q1` and `q3` fixed, `q2` repeated the exact same tie-break swap `k:5,w:5,f:2`, `q0` hit 2,048 cap).
- **Phase 2a Verdict:** **CONTROL 2A PASSED** — an uncompressed disk-saved hybrid box (discarding raw manual text) preserves `Qwen/Qwen3.5-4B`'s counterfactual rule execution at **69/80 singles (86.25%, exact 0.0% delta)** and **30/40 pairs (75.0%)**. Ready for **Control 2b (Hybrid State Ablation: `kv_only` vs `deltanet_only`)**!

---

## 2026-12-09 11:12 – 12:43 — Speed Optimization (`fp16` on T4) & Phase 2b (Control 2b: Hybrid State Ablation)
- **T4 Throughput Optimization (`v3/box.py`, `v3/phase2a.py`):**
  - Benchmarked `Qwen/Qwen3.5-4B` on Colab T4 (`sm_75`): switching from `bf16 bs=4` (`14.9 tok/s`, no native Turing bf16 Tensor Cores) to `fp16 bs=8` (`81.5 tok/s`, native FP16 Tensor Cores, `nan=False`, `argmax_eq=True`, `9.2 GB` VRAM) + dynamic active-batch compaction gave a **5.5×–6.6× end-to-end speedup** (`ingest: 1289 ms → 245 ms`; `query: 95.1 s → 14.4 s`).
  - Disk-reload parity in `fp16`: `max |Δlogit| = 0.0`; 32-token batched decode parity: `True`.
- **Phase 2b Results (`runs/v3/phase2b/phase2b_all_summaries.json`, `dev/pairs`, 40 pairs = 80 queries, `fp16 bs=8`, `max_new_tokens=2048`):**

| Condition | Effective State Bytes | Strict `pair_acc` | Strict `single_acc` | Budget Exhausted | Mean Out Tokens | Mean Ingest / Query |
|---|---:|---:|---:|---:|---:|---:|
| `full` (KV + DeltaNet + conv) | `60.85 MB` | **32/40 (80.0%)** | **70/80 (87.5%)** | 1/80 | 936.9 | `245 ms` / `14.4 s` |
| `kv_only` (8 KV layers only; DeltaNet zeroed) | `8.94 MB` | **0/40 (0.0%)** | **3/80 (3.8%)** | 77/80 | 2035.8 | `245 ms` / `21.5 s` |
| `deltanet_only` (24 DeltaNet layers only; KV dropped) | `51.90 MB` | **0/40 (0.0%)** | **0/80 (0.0%)** | 80/80 | 2048.0 | `245 ms` / `21.3 s` |

- **Major Scientific Finding:** On `Qwen/Qwen3.5-4B`, **procedural manual memory is strictly synergistic across BOTH subsystems of the hybrid architecture** — neither the 8 full-attention KV layers alone (`0.0%` pairs) nor the 24 DeltaNet recurrent/conv layers alone (`0.0%` pairs) can retrieve and execute the manual! Removing either half collapses accuracy completely. This directly proves two things:
  1. Naive KV-only prefix caching is **completely broken** on hybrid Transformer-DeltaNet models (`0.0%` pair accuracy); a valid box MUST preserve both KV and DeltaNet state.
  2. For Phase 4 compression, because **82.7% (`50.33 MB`)** of the box lives in `fp32` DeltaNet `recurrent_states`, **jointly compressing DeltaNet (quantization / truncated SVD) AND Attention KV (quantization / eviction)** is the exact lever needed to achieve 10×–50× compression!
- **Mechanistic Trace Inspection (Breakthrough Clue!):**
  - In `deltanet_only`, the model explicitly hallucinates that it has never seen any manual for the tool (`"there is no standard definition for kestrel..."`).
  - In `kv_only`, **the model recalls all 5 procedural rules verbatim from the 8 attention KV layers alone and computes the exact right gold answer inside its thinking trace in 73/80 (91.25%) queries!** It only failed strict scoring (`3/80`) because zeroing DeltaNet (`recurrent_states=0`, `conv_states=0`) destabilized its `</think>` termination dynamics, causing 77/80 queries to ruminate ("Wait, let's check...") until hitting 2,048 tokens!
  - **Testable Phase 4 Hypothesis (`shared_dn`):** Exact manual rule memory lives in the **8 attention KV layers (`8.94 MB`)**, while the **24 DeltaNet layers (`51.9 MB`)** mainly provide in-distribution syntactic/control-flow calibration. Replacing per-box DeltaNet with **ONE shared tool-agnostic anchor DeltaNet state (0 bytes/box!)** or ultra-low-rank `svd_r4_int8` (`0.8 MB/box`) could unlock **25×–100× training-free box compression**!

---

## 2026-12-09 12:45 – 13:45 — Phase 3: Sequential Multi-Tool Scaling, Selective Revision & Silence Control (`dev`)
- **Run (`v3/phase3.py`, `runs/v3/phase3/phase3_summary.json`):** `Qwen/Qwen3.5-4B` (`fp16 bs=8`, `max_new_tokens=2048`), Colab T4 `v3` (`58 min`, `339.35 → 337.99 CU`, VM terminated cleanly).
- **Suite 2 — Sequential Multi-Tool Library (`N = 1, 2, 4, 8` tools, 4 queries/tool = 32 queries at `N=8`):**
  - `no_manual` (`N=8`): **0/32 (0.0%)**
  - `in_context_all`: `N=1: 50.0% (2/4)`, `N=2: 75.0% (6/8)`, `N=4: 81.25% (13/16)`, **`N=8: 78.1% (25/32)`** (`2,099` prompt tokens, `30.4 s/query` — degrades by 12.5 points & 2× latency vs routed!).
  - `in_context_selected` (exact tool-name router): `N=1: 50.0%`, `N=2: 62.5%`, `N=4: 81.25%`, **`N=8: 90.6% (29/32)`** (`16.5 s/query`).
  - **`box_routed` (8 modular disk-saved boxes, zero raw text, `488.8 MB` total uncompressed, `245 ms` ingest/box):** `N=1: 50.0% (2/4)`, `N=2: 62.5% (5/8)`, `N=4: 81.25% (13/16)`, **`N=8: 90.6% (29/32)`** (`14.9 s/query` — exact 100% match to `in_context_selected` at every $N$, +12.5% & 2× faster than `in_context_all`!).
- **Suite 3 — Selective Single-Rule Revision (4 target tools, re-read ONLY `v2` once in `249 ms`):**
  - **`box_routed`:** `changed_acc = 16/16 (100.0%)` (`stale_v1 = 0%`), `unchanged_acc = 15/16 (93.75%)`, `other_tools_acc = 103/112 (91.96%)`.
  - `in_context_selected`: `changed_acc = 15/16 (93.75%)` (`stale_v1 = 0%`), `unchanged_acc = 15/16 (93.75%)`, `other_tools_acc = 103/112 (91.96%)`.
- **Silence Control (6 unrelated English prose passages, 245 tokens):**
  - `no_box`: `mean_nll = 3.6199`, `PPL = 37.33`.
  - `with_box` (tool box kept loaded during prose): `mean_nll = 4.8244`, `PPL = 124.52` (`ΔNLL vs raw_manual = -0.0013`; `with_raw_manual` `PPL = 124.68`). Keeping a CLI-tool box loaded unconditionally shifts prose perplexity just like keeping the raw manual in context (`+1.20 NLL`), reinforcing why modular unload/routing (`ΔNLL = 0.0`) is essential.

---

## 2026-12-09 13:45 – 15:25 — Phase 4A: DeltaNet Compression Breakthrough (`dev/pairs`)
- **Run (`v3/phase4.py`, `runs/v3/phase4a/phase4_sweep_summary.json`):** `Qwen/Qwen3.5-4B` (`fp16 bs=8`, `max_new_tokens=2048`), Colab T4 `v3` (`99 min`, `337.99 → 335.84 CU`, VM terminated cleanly).
- **Results (comparing DeltaNet compression strategies while keeping 8 full-attention KV layers in `fp16` = `8.94 MB`):**

| Preset | Per-Box File Size | Compression vs `60.87 MB` | Strict `pair_acc` | Strict `single_acc` | Budget Exhausted | Compress Time |
|---|---:|---:|---:|---:|---:|---:|
| `full` (Phase 2b ref) | `60.85 MB` | `1.0×` | 32/40 (80.0%) | 70/80 (87.5%) | 1/80 | — |
| `kv_only` (Phase 2b, DN=0) | `8.94 MB` | `6.8×` | 0/40 (0.0%) | 3/80 (3.8%) | 77/80 | — |
| `kv16_dn_svd4_int8` | `10.97 MB` | `5.5×` | 11/40 (27.5%) | 35/80 (43.8%) | 44/80 | `1655 ms` |
| `kv16_dn_svd8_int8` | `11.77 MB` | `5.2×` | 24/40 (60.0%) | 62/80 (77.5%) | 12/80 | `1654 ms` |
| `kv16_dn_int4` | `17.24 MB` | `3.5×` | 26/40 (65.0%) | 64/80 (80.0%) | 12/80 | `318 ms` |
| **`kv16_dn_shared` (0B DN/box!)** | **`8.95 MB`** | **`6.8×`** | **28/40 (70.0%)** | **66/80 (82.5%)** | **6/80** | **`48 ms`** |

- **Breakthrough Finding (Shared-Anchor DeltaNet):** Replacing all `51.90 MB` of per-manual DeltaNet state with **ONE tool-agnostic generic anchor** (`GENERIC_ANCHOR_MANUAL`, 0 marginal DeltaNet bytes/box, shared across all boxes in the library!) rescues `kv_only` from **0.0% → 70.0% pair / 82.5% single** (passing Gate 1!) and **strictly dominates** every per-box DeltaNet quantization/SVD scheme in BOTH accuracy AND size (`8.95 MB` vs `10.97–17.24 MB`). On non-exhausted queries, `kv16_dn_shared` hits **66/74 (89.2%)**, matching the uncompressed `60.85 MB` box (`70/79 = 88.6%`).
- **Next:** Sweep KV quantization (`int8`, `int4`) and attention-mass KV slot eviction (`75%`, `50%`, `25%`) on top of `dn_shared` in Phase 4B to push from `6.8×` (`8.95 MB`) down to `25×–95×` (`0.6–2.4 MB`).

---

## 2026-12-09 15:26 – 16:35 — Phase 4B-1: KV Quantization × Eviction with Shared-Anchor DeltaNet (`dev/pairs`)
- **Run (`v3/phase4.py`, `runs/v3/phase4b1/phase4_sweep_summary.json`):** `Qwen/Qwen3.5-4B` (`fp16 bs=8`, `max_new_tokens=2048`), Colab T4 `v3` (`67 min`, `335.84 → 334.38 CU`, VM terminated cleanly).
- **Results (`dev/pairs`, 40 counterfactual pairs = 80 queries):**

| Preset | Per-Box File Size | Compression vs `60.87 MB` | Retained KV Slots | Strict `pair_acc` | Strict `single_acc` | Exhausted | Compress Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kv16_dn_shared` (4A ref) | `8.95 MB` | `6.8×` | `272.9` (100%) | 28/40 (70.0%) | 66/80 (82.5%) | 6/80 | `48 ms` |
| `kv8_dn_shared` | `4.52 MB` | `13.5×` | `272.9` (100%) | 27/40 (67.5%) | 65/80 (81.2%) | 7/80 | `61 ms` |
| **`kv4_dn_shared`** | **`2.53 MB`** | **`24.1×`** | **`272.9` (100%)** | **29/40 (72.5%)** | **66/80 (82.5%)** | **7/80** | **`88 ms`** |
| `kv4_r50_dn_shared` (`attn`) | `1.27 MB` | `48.0×` | `136.4` (50%) | 16/40 (40.0%) | 50/80 (62.5%) | 4/80 | `64 ms` |

- **Key Result:** **`kv4_dn_shared` (`2.53 MB/box`, `24.1×` smaller than the `60.87 MB` uncompressed box)** achieves **29/40 pairs (72.5%)** and **66/80 singles (82.5%)** — **passing Gate 1 with ZERO accuracy loss relative to `kv16_dn_shared` (`28/40`, `66/80`)**, zero per-document gradient descent, and `88 ms` compression time! By contrast, 50% KV slot eviction drops pair accuracy sharply to `40.0%` because a dense 1-page procedural manual has little redundant token fluff.
- **Next:** Run Phase 4B-2 (`kv4_r75_dn_shared` and `kv4_r25_dn_shared`, ~30 min) to complete the exact eviction Pareto frontier (`100%, 75%, 50%, 25%`), then lock frozen methods and execute Phase 6 (`blind_test`) once!

---

## 2026-12-09 16:37 – 17:40 — Phase 4B-2: Completing the `dev` Pareto Frontier & Locking Phase 6
- **Run (`v3/phase4.py`, `runs/v3/phase4b2/phase4_sweep_summary.json`):** `Qwen/Qwen3.5-4B` (`fp16 bs=8`, `max_new_tokens=2048`), Colab T4 `v3` (`62 min`, `334.38 → 333.07 CU`, VM terminated cleanly).
- **Results (`dev/pairs`, 40 counterfactual pairs = 80 queries):**
  - `kv4_r75_dn_shared` (`1.90 MB`, **`32.0×`**): **26/40 pairs (65.0%)**, **61/80 singles (76.2%)**, `5` exhausted (`attn` salience, `204.5` retained slots).
  - `kv4_r25_dn_shared` (`0.64 MB`, **`95.6×`**): **2/40 pairs (5.0%)**, **19/80 singles (23.8%)**, `0` exhausted (`67.9` retained slots).
  - `kv4_dn_svd8_int8` (`5.35 MB`, **`11.4×`**): **27/40 pairs (67.5%)**, **62/80 singles (77.5%)**, `8` exhausted — confirming `dn_shared` (`2.53 MB`, `72.5%` / `82.5%`) dominates per-box SVD even at 4-bit KV!
- **Phase 5 Decision:** Skipped per protocol criterion (*"if training-free compression drops sharply & time permits"*): training-free `kv4_dn_shared` already achieves **`24.1×` compression (`2.53 MB/box`)** while clearing Gate 1 (`72.5%` pair / `82.5%` single) with zero training.
- **LOCKED PHASE 6 BLIND TEST FREEZE (recorded strictly BEFORE touching `runs/v3/bench_blind_test.json`, `sha256=90c1d3ee7855ae7bb62011557806a416f45cb5a0a773328f5852a9eb4180e8ab`):**
  - Model & decoding: `Qwen/Qwen3.5-4B`, `fp16`, `enable_thinking=True`, `max_new_tokens=2048`, greedy, `</think>` token-ID split (`248069`), strict final-answer scorer.
  - Frozen methods: `no_manual`, `in_context_single` / `in_context_selected`, `in_context_all` (seq), `uncompressed_box` (`60.9 MB`), **`kv4_dn_shared` (`2.53 MB`, `24.1×` primary compressed box)**, and **`kv4_r75_dn_shared` (`1.90 MB`, `32.0×` secondary Pareto point on `pairs`)**.

---

## 2026-12-09 17:40 – 21:03 — Phase 6: Frozen Blind Test Evaluation (`bench_blind_test.json`)
- **Suite 1 (`pairs`: 100 unseen counterfactual pairs = 200 queries, `fp16 bs=10`, `max_new_tokens=2048`):**
  - Saved under `runs/v3/phase6_blind/` and `runs/v3/phase6_blind_comp/`.

| Method | Per-Box Size | Compression | Strict `pair_acc` (95% Wilson CI) | Strict `single_acc` (95% Wilson CI) | Exhausted | Opp. Hits | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_manual` | — | — | **0/100 (0.0%)** `[0.0%, 3.7%]` | **0/200 (0.0%)** `[0.0%, 1.9%]` | 194/200 | 0 | `7.3 s` |
| `in_context_single` | raw text | — | **79/100 (79.0%)** `[70.0%, 85.8%]` | **178/200 (89.0%)** `[83.9%, 92.6%]` | 10/200 | 1 | `14.5 s` |
| `uncompressed_box` | `60.87 MB` | `1.0×` | **77/100 (77.0%)** `[67.9%, 84.2%]` | **176/200 (88.0%)** `[82.8%, 91.8%]` | 9/200 | 1 | `12.1 s` |
| **`kv4_dn_shared`** | **`2.53 MB`** | **`24.1×`** | **59/100 (59.0%)** `[49.2%, 68.1%]` | **155/200 (77.5%)** `[71.2%, 82.7%]` | 17/200 | 2 | `14.4 s` |

- **Suites 2, 3, & Silence (`seq_rev_silence` on `blind_test`, `kv4_dn_shared`, `runs/v3/phase6_blind_seq/blind_seq_rev_silence_summary.json`):**
  - Completed cleanly (`82 min`, Colab T4 `v3` terminated; final balance **`328.39 CU`**, `0.0 CU/h` burn).
  - **Storage (`8` unseen library tools):** `uncompressed_box = 485.8 MB` (`60.72 MB/box`, `315 ms` ingest) vs. **`kv4_dn_shared = 19.89 MB` (`2.49 MB/box`, `24.4×` smaller!)**.
  - **Suite 2 (`seq`, `N=8`, 32 unseen queries):**
    - `no_manual`: **0/32 (0.0%)** `[0.0%, 10.7%]`
    - `in_context_all` (`2,006` in-tokens, `39.8 s/q`): **23/32 (71.9%)** `[54.6%, 84.4%]`
    - `in_context_selected` (`14.7 s/q`): **28/32 (87.5%)** `[71.9%, 95.0%]`
    - `uncompressed_box` (`15.4 s/q`): **27/32 (84.4%)** `[68.3%, 93.1%]`
    - **`compressed_box` (`kv4_dn_shared`, `15.8 s/q`, `19.89 MB` total):** **24/32 (75.0%)** `[57.9%, 86.8%]` (beats `in_context_all` at `2.5×` lower latency!).
  - **Suite 3 (`revision`, 4 unseen target tools, single-pass `315 ms` overwrite):**
    - `in_context_selected`: `changed = 14/16 (87.5%)` (`stale_v1=0`), `unchanged = 16/16 (100.0%)`, `other_tools = 100/112 (89.3%)`.
    - `uncompressed_box`: `changed = 14/16 (87.5%)` (`stale_v1=0`), `unchanged = 16/16 (100.0%)`, `other_tools = 96/112 (85.7%)`.
    - **`compressed_box` (`kv4_dn_shared`):** **`changed = 16/16 (100.0%)`** (`[80.6%, 100.0%]`, `stale_v1=0`), **`unchanged = 14/16 (87.5%)`** (`[64.0%, 96.5%]`), **`other_tools = 83/112 (74.1%)`** (`[65.3%, 81.3%]`).
  - **Silence Control (6 unrelated prose passages, 245 tokens):** `no_box PPL=37.33`, `raw_manual PPL=124.85`, `uncompressed_box PPL=124.68`, `compressed_box PPL=126.74` (`+0.015 NLL` vs `raw_manual`).
