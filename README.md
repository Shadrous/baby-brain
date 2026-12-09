# baby-brain

> **Status: Archived Research Study (Completed — Negative & Mechanistic Findings)**  
> **Full Scientific Write-Up:** [PAPER.md](PAPER.md)  
> **Checkpoints & Frozen Benchmarks (Hugging Face):** [huggingface.co/datasets/Shadrous/baby-brain](https://huggingface.co/datasets/Shadrous/baby-brain)

An independent, low-budget empirical investigation (free Kaggle T4s + consumer Colab units) into **persistent forward-pass memory on frozen small language models** — what happens when you try to make a small model read unseen knowledge once, discard the text, and recall or execute it later from saved neural states.

---

## The Original Vision (And Why This Project Exists)

This project did **not** start out trying to beat RAG at text storage. Plain UTF-8 text is already near-optimal entropy coding — for raw storage efficiency, nothing beats storing text and looking it up.

The original dream was more ambitious: **a small home-scale model (~4–5B) with a genuinely new architecture built around *flexible weights*** — where learned knowledge lives inside modular **"boxes" that are weights themselves**, created, named, nested, and routed by the model on its own. Instead of stuffing prompts with RAG chunks or writing brittle text notes, a small local model could read a real body of knowledge, absorb it into weight-space boxes without catastrophic forgetting or truth drift, stay completely silent when no box is open, and punch far above its parameter class.

Very quickly, that vision collided with reality on no-budget hardware:
- Training a brand-new continual-learning architecture from scratch requires pretraining-scale compute.
- Truly flexible self-modifying weights run straight into the two deepest unsolved problems in deep learning: **catastrophic forgetting** and **preserving 100% factual fidelity during online weight updates**.

Rather than quitting immediately, the project was steered (partly by AI research assistants trying to find a tractable proxy) through three concrete empirical iterations on existing open models (`Qwen2.5-0.5B`, `Qwen3.5-0.8B-Base`, `Qwen3.5-4B`) — first fast-weight grafts (`v1`, `v2`), then serialized hybrid `DynamicCache` state boxes (`v3`).

This repository archives the full, unvarnished record: the code, the frozen benchmarks, the raw evaluation JSONs, the decision logs, and the **hard mathematical and empirical limits** that brought the project to a clean conclusion.

---

## The Journey: `v1 → v2 → v3`

### v1 (`bb.py`) — Single-Layer MLP Fast-Weight Graft on Frozen `Qwen2.5-0.5B`
A 1.5M-parameter Titans/TTT-style MLP memory grafted at layer 12, taking one inner gradient step per 16 tokens while reading invented person biographies.
- **What worked:** Recall came alive at 8 people (**14%** vs. **2%** with no memory) after fixing per-chunk write averaging, readout scaling, and storing next-token embeddings.
- **Where it broke:** Capacity collapsed past ~8 people (**4%** @32, **3%** @128), paraphrased questions failed, and unconditional reads destroyed normal language modeling (`wikitext-2` loss **`2.8 → 13.8`**).

### v2 (`bb2/`) — Native DeltaNet & Factored Fast-Weight Memory on `Qwen3.5-0.8B-Base`
Switched to `Qwen3.5-0.8B-Base`, a pretrained 3:1 Gated DeltaNet / full-attention hybrid, to test both its native fast-weight recurrent states and meta-trained outer memories across 8–128 entities (~750–12,000 tokens).
- **Native DeltaNet states do not persist as standalone memory:** Saving all 18 DeltaNet layers without the 6 attention KV layers scored **0/1,000** single-fact recall and degraded `wikitext-2` loss (`2.83 → 4.88`).
- **Silence *is* solvable:** Routing outer-memory reads through position-free attention KV slots with foreign-memory KL-to-base regularization reduced generic prose damage from `+393%` to **`+0.01%`** (`≤0.8%` false recall).
- **Compositional addressing is the real bottleneck:** Flat fast-weight memory collapsed toward `0%` not from storage saturation, but because one dense query from a frozen model cannot simultaneously hash an unseen entity and pick a relation.
- **Entity-keyed factoring works — via symbolic indexing:** Partitioning memory into per-entity delta-rule blocks indexed by exact name identity gave flat recall (**84.4% / 85.6% / 84.2%** QA at 8/32/128 people, beating in-context `68.8%` `:cf` at 128) with `1.000` generic-text ratio — *but* relied on regex entity extraction and stored **`~512 KB`** per 5-fact entity (~5,000× raw text).
- **Three deeper failure modes still broke single-layer fast weights:** surface-cue collision & delta-rule write erasure (`city` vs. `year` keys at `"in"` had `cos = 0.71`, later writes overwrote earlier ones), chance-level frozen attention selection (`51–57%` despite `97–100%` top-2 recall), and tokenization surface-form competition (bare-space digit tokenization made years beat cities by ~8 nats).

### v3 (`v3/`) — Hybrid `DynamicCache` State Boxes on `Qwen3.5-4B`
Pivoted from single-layer associative grafts to persisting `Qwen3.5-4B`'s native hybrid state (`24` DeltaNet + `8` full-attention layers) on pre-registered, SHA-256-frozen suites of counterfactual 5-rule CLI manuals (`dev`: 40 pairs; `blind_test`: 100 pairs = 200 unseen queries).
- **Genuine mechanistic discovery (Phase 2b — Hybrid Split-Brain Asymmetry):** An uncompressed `Qwen3.5-4B` manual state is **`60.87 MB`** (`82.7%` = `50.33 MB` `fp32` DeltaNet recurrent state; `2.6%` conv; `14.7%` = `8.94 MB` 8-layer attention KV). Ablating either half collapses strict accuracy to `0.0%` pairs, *but* trace inspection exposed a sharp division of labor:
  - `deltanet_only` (`51.9 MB`) = **0/80**, recalls nothing.
  - `kv_only` (`8.94 MB`, DeltaNet zeroed) = recalls all 5 rules verbatim and **computes the exact gold output inside its thinking trace in 73/80 (91.25%)** dev queries, failing strict scoring (`3/80`) only because zeroing DeltaNet destabilizes `</think>` stopping (`77/80` hit the 2,048-token cap).
  - Replacing per-manual DeltaNet state with **one shared tool-agnostic anchor** (`51.92 MB` fixed overhead) plus 4-bit grouped KV quantization (`kv4_dn_shared`, `2.53 MB/box`, `24.1×` smaller than raw cache) rescued `dev` pair accuracy from `0% → 72.5%` and beat every per-box DeltaNet SVD/quantization scheme.
- **Honest post-mortem on why V3 is NOT a viable product or RAG replacement:**
  - **Storage inversion:** A blind-test manual is **`899 bytes`** of UTF-8 text (`6.91 KB` for 8 tools). Even after `24×` cache compression, `kv4_dn_shared` is **`2.53 MB/manual` (`2,811×` larger than raw text)** plus the **`51.92 MB`** shared anchor (`71.81 MB` total for an 8-tool library — **>10,000×** raw text).
  - **Blind-test generalization drop:** `kv4_dn_shared` fell from `72.5%` (dev) to **`59.0%` `[49.2%, 68.1%]`** on strictly blind test pairs — **20 points below `in_context_single` (`79.0%`)**, with `21` of `34` single-query regressions being completed-but-wrong reasoning errors rather than budget exhaustions.
  - **Non-silence & trivial routing:** Loading a box raises unrelated prose perplexity from `37.33 → 124.68` (`+1.20` NLL), and multi-tool/revision tests relied entirely on hardcoded tool-name routing (where `in_context_selected` reading `899 B` of raw text beat every box method in accuracy, storage, and speed).
  - **Dense rules resist eviction:** Attention-salience KV pruning collapsed accuracy (`72.5% → 65% → 40% → 5%` at `100/75/50/25%` on dev).

---

## Why This Project Ends Here (The Hard Limitations)

Across all three versions, the experiments ran into five structural walls that cannot be hacked around with clever small-scale prompts or single-pass grafts on frozen models:

1. **Query-blind compaction vs. query-conditioned lookup:** Novel facts and specs have high conditional entropy. Compacting them before seeing the query permanently discards information (Data Processing Inequality), whereas RAG stores lossless UTF-8 text and selects *after* seeing the query.
2. **Fixed-state capacity & superposition:** Recurrent and fast-weight matrices ($S \in \mathbb{R}^{d_k \times d_v}$) hit hard $O(d_k)$ rank/interference bounds and require $\Omega(N)$ state bits for exact arbitrary recall — confirmed empirically on Qwen3.5's DeltaNet at both `0.8B` and `4B`.
3. **Compositional addressing:** Frozen attention retrieves facts across multiple layers (token-level entity match $\to$ local relation extraction), which collapses when squeezed into a single dense read query.
4. **Frozen-core mismatch:** A frozen LM cannot re-inspect raw source text when uncertain and struggles to disambiguate injected neural slots (`51–57%` chance-level selection even when both right candidates are retrieved `97–100%` of the time).
5. **The modular-box paradox:** Keeping boxes small enough to avoid interference and stay editable requires an external router across thousands of boxes — which structurally reduces to RAG with a heavier, lossier, model-locked payload.

True flexible-weight continual learning remains an open frontier problem well beyond no-budget local hardware. For practical small language models (SLMs) today, the real leverage lies elsewhere: inference/serving systems (where our Phase 2b hybrid KV/DeltaNet split-brain finding *is* directly relevant for long-context prefix caching) and creative **SLM harnesses & verifier-backed tooling**.

---

## What *Is* Worth Taking Away

For researchers or engineers working on hybrid LMs (Qwen3.5 / Gated DeltaNet / Mamba-Transformer hybrids) or fast-weight memory:
- **Exact empirical disproof** that pretrained DeltaNet recurrent states work as standalone persistent memory (`0/1,000` at `0.8B`; `0/80` at `4B`).
- **A clean recipe for outer-memory silence** (`+0.01%` generic loss via position-free attention slots + foreign-memory KL regularization).
- **Mechanistic anatomy of why next-token fast-weight grafts break** (write-gate collapse, compositional addressing, preposition key collision/erasure, chance-level attention chooser, digit tokenization bias).
- **The `Qwen3.5-4B` hybrid split-brain finding:** verbatim rule recall lives in the 8 attention KV layers (`91.25%` trace accuracy even with DeltaNet zeroed), while the 24 DeltaNet layers (`82.7%` of cache bytes) act primarily as a `</think>` termination stabilizer that can be substituted by a single shared anchor.

See [PAPER.md](PAPER.md) for full tables, Wilson 95% confidence intervals, and references.

---

## Repository Map

| Path | Contents |
|---|---|
| [PAPER.md](PAPER.md) | Complete strictly scientific write-up covering all 6 mechanistic findings (`v1`, `v2`, `v3`). |
| [bb.py](bb.py) | v1 single-file prototype (`Qwen2.5-0.5B` + layer-12 MLP fast-weight graft, `run7`). |
| [bb2/](bb2/) | v2 modular package (`Qwen3.5-0.8B-Base`, native DeltaNet persistence, outer slots/gates, `EntityMemory`, synthetic world, diagnostics). |
| [v3/](v3/) | v3 pre-registered procedural CLI DSL, frozen benchmark generator, `Qwen3.5-4B` hybrid `DynamicCache` box serialization, compression sweep, and blind evaluation scripts. |
| [notes/](notes/) | Chronological research notebooks ([lab-notebook.md](notes/lab-notebook.md), [v3-lab-notebook.md](notes/v3-lab-notebook.md)), decision log ([decisions.md](notes/decisions.md)), pre-registered v3 protocol ([v3-protocol.md](notes/v3-protocol.md)), and literature survey ([related-work.md](notes/related-work.md)). |
| [runs/](runs/) | Reference checkpoints (`runs/run7/graft.pt`, `runs/ent-full/graft.pt`), frozen v3 benchmarks (`runs/v3/bench_dev.json`, `runs/v3/bench_blind_test.json`), and all raw evaluation JSONs and logs. |
| [tools/](tools/) | Kaggle/Colab remote runner and GPU job-health watchdog scripts. |

### Reproducing Key Evaluations

```bash
# v2: Verify EntityMemory checkpoint (runs/ent-full/graft.pt) on Qwen3.5-0.8B-Base
python -m bb2.train --eval-only --ckpt runs/ent-full/graft.pt --out runs/repro-ent

# v3: Verify frozen benchmark SHA-256 integrity
python -m v3.bench

# v3: Run Phase 2b hybrid state ablation (full vs kv_only vs deltanet_only) on Qwen3.5-4B
python -m v3.phase2a --dtype fp16 --ablations full kv_only deltanet_only

# v3: Run frozen blind-test pairs evaluation
python -m v3.phase6_blind --suite pairs --methods no_manual in_context_single uncompressed_box kv4_dn_shared
```

---

## License

MIT / Apache-2.0 compatible research release. Base model weights (`Qwen2.5`, `Qwen3.5`) remain subject to their respective upstream licenses.
