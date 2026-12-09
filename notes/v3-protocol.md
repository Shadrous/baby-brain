# Baby-Brain v3: Pre-Registered Experimental Protocol

**Created:** 2026-11-28 02:53 (+03:00) — **written before any model evaluation or training.**  
**Hard stop for starting new experiments:** 2026-11-28 10:00 (+03:00).

---

## 1. Research Question

Can a small home-scale hybrid language model (`Qwen3.5-0.8B` / `Qwen3.5-4B`) read a novel procedural manual **once** (forward pass only, no per-document gradient descent), save the resulting representation as a modular **"box"** (discarding raw text), and later:
1. **Execute unseen commands** governed by that manual (verified via paired counterfactual manuals A/B where the same command must produce different outputs).
2. **Accumulate multiple boxes sequentially** (5–10 distinct tools) without degrading earlier tools or unrelated prose.
3. **Selectively revise one rule** in one manual (re-reading only the revised manual once) so the changed rule updates while unchanged rules and all other tools survive.
4. **Compress the box** substantially below raw KV size while preserving execution accuracy, measured honestly against raw-context and cached-prefix baselines on accuracy, persistent bytes, ingestion time, and query latency.

---

## 2. Anti-Eval-Hacking & Split Discipline (Auditable)

To prevent the failure mode identified in v2 (D19–D31 tuning against held-out templates):
1. **Three disjoint seed ranges, frozen at benchmark creation:**
   - `train` (for any meta-trained compressor, if reached): seeds `0..999`, tool names from `TRAIN_TOOLS`.
   - `dev` (prompt format, sanity checks, hyperparameter selection): seeds `1000..1099`, tool names from `DEV_TOOLS`.
   - `blind_test` (**strictly untouched during all development**): seeds `2000..2099`, tool names from `TEST_TOOLS`. Evaluated **only** on frozen methods after `dev` decisions are locked.
2. **Frozen benchmark artifacts:** Both `dev` and `blind_test` JSON files are generated once before any model runs, and their SHA-256 hashes are recorded in `notes/v3-lab-notebook.md`. Any change to the benchmark requires bumping the version and logging the reason.
3. **Fair baselines:** Whenever a learned/compressed box gets a module selector (e.g. tool-name routing), the raw-text and cached-prefix baselines receive the exact same selector.
4. **No silent cherry-picking:** Every run saves full per-example predictions, raw model generations, configs, and aggregate metrics under `runs/v3/<run_name>/`.

---

## 3. Benchmark Specification (`v3/dsl.py`, `v3/bench.py`)

### 3.1 The Invented CLI DSL
Each manual defines a single invented CLI tool (e.g. `kestrel`, `tallow`, `verbena`) that transforms a comma-separated list of `key:int` items (4–5 items, single-letter keys, integer values 1–9).
A command specifies optional flags: `--min M` (filter: keep items with value ≥ M), `--shift S` (transform: add S to every value), `-r` (tool-specific flag), and `--take K` (slice: keep K items after sorting).

Each manual independently randomizes **5 orthogonal procedural rules**:
1. `default_sort` ∈ `{ASC, DESC}` — default sort direction by value when `-r` does not invert it.
2. `flag_r` ∈ `{REVERSE_SORT, DEDUP_VALUES}` — meaning of `-r`: either reverse the sort direction, or remove duplicate values (keeping the first occurrence after sorting).
3. `pipe_order` ∈ `{FILTER_BEFORE_SHIFT, SHIFT_BEFORE_FILTER}` — whether `--min M` runs before or after `--shift S`.
4. `tie_break` ∈ `{KEY_ASC, KEY_DESC}` — how equal values are ordered during sorting.
5. `slice_end` ∈ `{FIRST_K, LAST_K}` — whether `--take K` keeps the first K or last K items.

A Python reference interpreter (`v3/dsl.py`) computes exact ground-truth outputs (`key:val,key:val,...`).

### 3.2 Three Benchmark Suites (Generated for both `dev` and `blind_test`)
1. **Suite 1 — Paired Counterfactual Single-Page Manuals (`pairs`):**
   - `dev`: 10 manual pairs (20 manuals) × 4 counterfactual queries/pair = 40 pairs (80 queries).
   - `blind_test`: 20 manual pairs (40 manuals) × 5 counterfactual queries/pair = 100 pairs (200 queries).
   - Each pair `(A, B)` uses the **same tool name** and flips 2–3 rules. Every query `(cmd, inp)` is guaranteed to satisfy `interp(A, cmd, inp) != interp(B, cmd, inp)`.
   - **Primary metric:** `pair_acc` — a pair is correct **only if** the model outputs the exact right answer under *both* A and B. Also report `single_acc`.
2. **Suite 2 — Sequential Multi-Tool Library (`seq`):**
   - 8 distinct tools added sequentially ($N = 1, 2, 4, 8$).
   - At each step, test queries on the newly added tool and all previously added tools (4 queries/tool = 32 queries at $N=8$).
   - Baselines: `no_manual`, `in_context_all` (all $N$ manuals in prompt), `in_context_selected` (exact tool-routed manual), `cached_prefix` (uncompressed saved box), and compressed/learned box methods.
3. **Suite 3 — Selective Single-Rule Revision (`revision`):**
   - Start with the 8-tool library. Pick 4 target tools (one revision trial each); flip **exactly 1 rule** in the target tool's manual (`v1 → v2`).
   - Measure three disjoint query sets after updating only the revised tool's box:
     - `changed_acc`: queries on the target tool where `interp(v1) != interp(v2)` (must follow `v2`).
     - `unchanged_acc`: queries on the target tool where `interp(v1) == interp(v2)` (must stay right).
     - `other_tools_acc`: queries on the other 7 untouched tools (must stay right).
4. **Silence Control (`silence`):**
   - Perplexity / mean NLL on held-out unrelated English prose with no box loaded vs. a tool box loaded.

---

## 4. Mandatory Experimental Order & Pass/Fail Gates

1. **Phase 1 — Model Floor Check (In-Context, Zero Training, `dev` only):**
   - Evaluate `Qwen3.5-0.8B` and `Qwen3.5-4B` (instruct checkpoints if available; check thinking-off mode for clean direct answers) on `dev/pairs` with `no_manual` and `in_context_single`.
   - **Gate 1:** A model must achieve **`pair_acc ≥ 70%`** (and `single_acc ≥ 80%`) with the single manual in context to be a valid testbed for box persistence. (If `0.8B` fails and `4B` passes, move all box experiments to `4B`; if both pass, keep `0.8B` for fast iteration and confirm on `4B`.)
2. **Phase 2 — Uncompressed Saved Box Verification (MANDATORY before any compression):**
   - Implement native full-state save/reload on the Qwen3.5 hybrid (`DynamicCache` / `Qwen3_5DynamicCache`: full-attention KV + DeltaNet recurrent state + short-conv state).
   - **Control 2a (Bit/Logit Parity):** Split a manual + query pass at the manual boundary; reload the uncompressed saved box and verify `max |Δlogit| < 1e-2` vs. uninterrupted forward pass, and **`pair_acc` matches `in_context_single` within 0–1%**.
   - **Control 2b (Hybrid State Ablation):** Compare `full_box` (KV + DeltaNet + conv) vs. `kv_only_box` (full-attention KV only, DeltaNet reset) vs. `deltanet_only_box` (DeltaNet only, KV dropped) on `dev/pairs`. This tells us empirically whether procedural rule execution on Qwen3.5 lives in attention KV, DeltaNet, or both!
   - **Gate 2:** Do NOT run any compression experiment until Control 2a passes (`max |Δlogit| < 1e-2` and exact accuracy parity).
3. **Phase 3 — Sequential Scaling & Selective Revision with Uncompressed Boxes (`dev`):**
   - Run `seq` ($N=1,2,4,8$) and `revision` comparing `in_context_all`, `in_context_selected`, and `uncompressed_box` (both routed single-box and concatenated multi-box if feasible). Measure exact accuracy, persistent bytes, ingestion time (ms), and query latency (ms).
4. **Phase 4 — Training-Free Box Compression Sweep (`dev` only):**
   - Compress saved boxes (without per-document gradient descent!) along two clean axes:
     - **Precision:** `bf16` vs `int8` per-channel/per-head KV quantization (2× smaller, training-free) vs `int4` (4× smaller).
     - **Slot Eviction / Pruning:** Keep sink tokens + top-$K$ salient KV slots (scored by attention mass during reading or key/value norm) at retention ratios `75%`, `50%`, `25%`, `12.5%`.
   - Record the full Pareto frontier: `pair_acc` vs. `persistent_bytes` vs. `query_latency_ms`.
5. **Phase 5 — Forward-Pass Learned KV Compressor (if training-free compression drops sharply & time permits before 10:00 AM):**
   - Meta-train a forward-pass Gist / Memory-token compressor (append $M \in \{32, 64\}$ learned summary tokens to the manual; keep *only* those $M$ tokens' KV states as the box; train ONLY on `train` manuals with `dev` early stopping).
6. **Phase 6 — Frozen Blind Test Evaluation (`blind_test`, run ONCE at the end):**
   - Lock all methods and hyperparameters from `dev`. Run the final comparison table (`no_manual`, `in_context_all`, `in_context_selected`, `uncompressed_box`, best `compressed_box` methods) on `blind_test` (`pairs`, `seq`, `revision`, `silence`) and report exact numbers with Wilson 95% CIs.
