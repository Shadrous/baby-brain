# Learning by Reading? An Empirical Study of Persistent Fast-Weight Memory and Hybrid State Caching on Frozen Language Models

**Author:** Shadrous  
**Date:** December 2026  
**Code & Benchmarks:** [github.com/Shadrous/baby-brain](https://github.com/Shadrous/baby-brain)  
**Archived Checkpoints & Datasets:** [huggingface.co/datasets/Shadrous/baby-brain](https://huggingface.co/datasets/Shadrous/baby-brain)

---

## Abstract

Can a frozen language model acquire novel factual or procedural knowledge purely by reading it once—using forward passes only, with no test-time gradient fine-tuning and no raw text retained in context—and later recall or execute that knowledge from a persisted neural state? We investigate this question across two model scales and task regimes on the pretrained `Qwen3.5` 3:1 Gated DeltaNet / full-attention hybrid family: (i) **declarative fact recall** on `Qwen3.5-0.8B-Base` over a controlled synthetic world of invented entities, shared attributes, distractors, and held-out paraphrase templates across 8 to 128 entities (~750 to ~12,000 tokens); and (ii) **counterfactual procedural execution** on `Qwen3.5-4B` over pre-registered, SHA-256-frozen suites of invented CLI manuals (40 development pairs; 100 strictly blind test pairs).

Rather than presenting a single tuned benchmark score, we report **six mechanistic findings** that expose where persistent neural memory succeeds and where it hits structural limits:

1. **Native pretrained recurrent states do not persist as standalone memory at either scale.** Persisting and reloading `Qwen3.5`'s pretrained Gated DeltaNet states without the accompanying full-attention KV cache yields **0/1,000** single-fact recall on `0.8B-Base` (degrading `wikitext-2` loss from `2.83 → 4.88`) and **0/80** procedural execution accuracy on `4B`.
2. **Silence is solvable for outer grafted memory, but not natively for prefix states.** Unconditional fast-weight reads catastrophically damage unrelated prose (`2.8 → 13.8` loss in our `0.5B` baseline), whereas routing outer-memory reads through position-free attention KV slots with foreign-memory KL-to-base regularization eliminates language damage (`+0.01%` generic loss, `≤0.8%` false recall). By contrast, keeping a native prefix state loaded during unrelated prose degrades perplexity from `37.33 → 124.68` (`+1.20` NLL) unless unloaded externally.
3. **The bottleneck in flat fast-weight memory is compositional addressing, not write capacity.** Both MLP (Titans-style) and multi-head delta-rule memories collapse toward zero recall as entities scale—not because the matrix saturates, but because a single dense query from a frozen model cannot simultaneously hash an unseen entity and select a relation across thousands of tokens.
4. **Factoring addressing into Entity $\to$ Relation unlocks scale-invariant recall—with an important caveat.** Partitioning memory into per-entity delta-rule blocks indexed by exact name identity yields flat memory-only QA accuracy (**84.4% / 85.6% / 84.2%** at 8 / 32 / 128 entities), outperforming in-context reading at 128 entities (**68.8%** case-insensitive). However, this relies on symbolic entity extraction and stores ~512 KB per 5-fact entity (~5,000× raw text), showing that external indexing rather than neural routing drives the scaling win.
5. **Next-token fast-weight memories suffer from three deeper structural failure modes:** *surface-cue collision and write-side erasure* (keys computed before the answer collide on shared prepositions such as `"in"`, `cos = 0.71`, causing later writes to overwrite earlier facts), *read-side chooser blindness* (even when a top-2 candidate read retrieves both facts with **97–100%** recall, frozen attention selects between them at chance: **51–57%**), and *tokenization-driven surface-form competition* (when using the base LM's next-token prior to choose, bare-space digit tokenization causes years to beat specific cities by ~8 nats).
6. **Hybrid division of labor and the limits of training-free state boxes (`Qwen3.5-4B`).** Persisting the full native `DynamicCache` of a 1-page procedural manual (`60.87 MB`: `82.7%` `fp32` DeltaNet recurrent state, `2.6%` conv state, `14.7%` 8-layer attention KV) matches raw in-context execution on 100 strictly blind counterfactual pairs (**77.0%** `[67.9%, 84.2%]` vs. **79.0%** `[70.0%, 85.8%]`). Ablating either subsystem collapses strict pair accuracy to **0.0%**, yet trace inspection reveals a stark asymmetry: `deltanet_only` (`51.9 MB`) recalls nothing, whereas `kv_only` (`8.94 MB`) recalls all 5 rules verbatim and computes the exact gold answer inside its reasoning trace in **73/80 (91.25%)** development queries—failing strict scoring (`3/80`) only because zeroing DeltaNet destabilizes `</think>` termination (`77/80` budget-exhausted). Replacing per-manual DeltaNet state with a single tool-agnostic shared anchor (`51.92 MB` fixed) plus 4-bit grouped KV quantization shrinks marginal per-box size to **`2.53 MB` (`24.1×` below raw cache)** and recovers `72.5%` on dev, but drops to **59.0%** `[49.2%, 68.1%]` on blind test pairs (20 points below in-context), while remaining **2,811× larger** than the `899 B` raw UTF-8 manual.

We conclude that neither single-layer next-token fast-weight grafts nor training-free hybrid KV state snapshots provide a viable replacement for lossless text retrieval (RAG) on frozen small models, and we formalize the information-theoretic, linear-algebraic, and architectural constraints governing persistent neural memory.

---

## 1. Introduction: The "Learning by Reading" Problem

Standard language models incorporate external knowledge through two dominant mechanisms:

- **In-context / Retrieval-Augmented Generation (RAG):** Store source documents as lossless UTF-8 text and retrieve relevant passages into the prompt at query time. This preserves verbatim precision and requires zero write-time training, but degrades as context grows, repeats prefill computation across sessions, and relies on external text storage rather than internalizing knowledge into model state.
- **Parametric fine-tuning (SFT / LoRA):** Optimize model weights via gradient descent over target documents. This internalizes knowledge into parameters, but requires an explicit training loop at use time and introduces catastrophic forgetting, surface overfitting, and revision difficulty.

A third paradigm—**persistent forward-pass memory** (spanning fast weights, Test-Time Training, Titans, Gated DeltaNet, and serialized hybrid states)—proposes a middle ground: while a model reads a document in a single forward pass, its internal fast-weight or cache state absorbs the document's content. That state tensor is saved to disk as a modular "box," the raw text is discarded, and the frozen model later queries the reloaded state directly.

This study asks a focused, falsifiable empirical question across both declarative facts and procedural rules:

> **Can a frozen small hybrid language model read unseen facts or procedural rules in a single forward pass into a persistent neural state, discard the raw text, remain silent on unrelated text, and match its own in-context accuracy—without reducing to a heavier, lossier version of RAG?**

### Two Controlled Testbeds

To eliminate pretraining contamination while testing distinct memory regimes, we construct two synthetic worlds:

1. **Declarative Entity-Fact World (`bb2/`, `Qwen3.5-0.8B-Base`):** Documents describe 8 to 128 invented people (up to ~12,000 tokens), e.g.:
   > *"Records show that Kalo Venmira was born in Dakar. Kalo Venmira has spent years working as a surgeon. Kalo Venmira was born back in 1959. The firm that employs Kalo Venmira is Kestrel Foundry. The street where Kalo Venmira lives is Juniper Lane. Kalo Venmira is best friends with Torbel Draven."*
   
   After reading, the document is discarded and the model is evaluated on **cloze prompts** (document stem), **paraphrased QA prompts** (disjoint wording), **foreign-memory controls** (wrong episode loaded), and **generic-text controls** (`wikitext-2` perplexity).

2. **Counterfactual Procedural CLI World (`v3/`, `Qwen3.5-4B`):** Single-page manuals (~273 tokens, ~899 bytes UTF-8) define invented CLI tools (e.g., `anvil`, `kestrel`) operating on `key:int` lists via **5 orthogonal binary rules** (`default_sort`, `flag_r`, `pipe_order`, `tie_break`, `slice_end`). Every test query is evaluated on a **counterfactual pair** of manuals `(A, B)` sharing the exact same tool name with 2–3 rules flipped, guaranteeing distinct ground-truth outputs `exec(A, cmd, x) != exec(B, cmd, x)` under a Python reference interpreter. Strict **pair accuracy** requires exact output matches under *both* A and B.

---

## 2. Experimental Setup

### 2.1 Base Models
- **Phase 1–2 (Declarative Facts, `bb2/`):** `Qwen/Qwen3.5-0.8B-Base` (24 layers: 18 Gated DeltaNet linear-attention layers interleaved 3:1 with 6 full grouped-query attention layers at indices 3, 7, 11, 15, 19, 23; hidden size 1024; tied embeddings). For historical comparison, we also reference our earlier baseline (`bb.py`, `run7`) on `Qwen/Qwen2.5-0.5B` with a single 1.5M-parameter MLP fast-weight graft at layer 12.
- **Phase 3 (Procedural State Boxes, `v3/`):** `Qwen/Qwen3.5-4B` (32 layers: 24 Gated DeltaNet layers + 8 full-attention layers; hidden size 2560; native `DynamicCache` containing `fp32` DeltaNet recurrent states, `bf16`/`fp16` conv states, and 8 full-attention KV caches).

### 2.2 Declarative Synthetic World (`bb2/world.py`)
Every episode generates novel multi-syllable person names and five attributes: single-token `city`, `job`, and `year` (1900–1999), multi-token `employer` and `street`, plus a `best_friend` link for 2-hop tracking. Three design choices prevent shortcuts:
1. **Binding-hard value sharing:** Attribute pools are capped at half the number of entities, preventing bag-of-values memorization.
2. **Distractor sentences:** 30% of paragraphs append unrelated sentences mentioning episode values without binding them to any person.
3. **Disjoint train/test templates:** Evaluation document and question templates never appear during meta-training.

Headline `bb2` evaluations use **20 episodes × 75 questions per scale** (500 questions per kind at 8, 32, and 128 entities) with Wilson 95% confidence intervals. Because the in-context baseline frequently capitalizes job answers (`" Programmer"` vs. `" programmer"`), underestimating strict accuracy by 13–16 points at 8–32 entities, we report both strict and case-insensitive (`:cf`) scores when comparing against in-context reading.

### 2.3 Counterfactual Procedural Benchmark (`v3/dsl.py`, `v3/bench.py`)
To prevent iterative tuning against held-out items, all `v3` benchmarks were generated and frozen with SHA-256 verification *prior* to any model run, using strictly disjoint tool-name pools and RNG seeds:
- `dev` (`seed=1000`, `DEV_TOOLS`): `runs/v3/bench_dev.json` (`sha256=bb92cced...`), 10 manual pairs × 4 queries = 40 pairs (80 queries), 8-tool sequential library, 4 single-rule revisions, 6 unrelated English prose passages (245 tokens).
- `blind_test` (`seed=2000`, `TEST_TOOLS`): `runs/v3/bench_blind_test.json` (`sha256=90c1d3ee...`), 20 manual pairs × 5 queries = 100 pairs (200 queries), 8-tool library, 4 revisions, 6 prose passages—untouched until all development choices were frozen.

When `enable_thinking=True` is active, generated token IDs are split on the exact `</think>` token ID (`248069`); unclosed traces receive empty predictions (`strict=""`) and are counted as budget-exhausted.

---

## 3. Finding 1: Native Pretrained Recurrent States Do Not Persist as Standalone Fact Memory

A natural hypothesis is that a pretrained Gated DeltaNet hybrid already possesses persistent fast-weight memory: each linear layer maintains a matrix state $S \in \mathbb{R}^{d_k \times d_v}$ updated per token via the gated delta rule:

$$S_t = \alpha_t S_{t-1} + \beta_t k_t \bigl(v_t - S_{t-1}^\top k_t\bigr)^\top$$

We test whether `Qwen3.5-0.8B-Base`'s 18 native DeltaNet states can be captured after reading a document, persisted with the 6 full-attention KV caches discarded, and reloaded as the initial state for question answering. Plumbing verification confirmed that splitting a document at token 150 and injecting the saved DeltaNet state reproduces the uninterrupted layer-0 forward pass to within `0.0086` mean relative error after the 4-token convolution warm-up.

### Result
Across 500 questions per kind at 8 and 32 entities (`base08b`):

| Scale & Kind | Chance | No Memory | In-Context (Upper Bound) | **Persisted Native DeltaNet State** |
|---|---:|---:|---:|---:|
| 8 people — QA | 39% | 0.0% | 82.0% `[79, 85]` | **0.0%** `[0, 0.8]` |
| 8 people — Cloze | 39% | 0.0% | 94.0% `[92, 96]` | **0.0%** |
| 32 people — QA | 14% | 0.0% | 78.0% `[74, 81]` | **0.0%** |
| 32 people — Cloze | 14% | 0.0% | 85.0% `[81, 88]` | **0.0%** |

Across **1,000 single-fact questions**, persisted native DeltaNet states scored **0%**, induced prompt-copying loops, and degraded unrelated `wikitext-2` loss from **2.83 → 4.88**. During hybrid pretraining, full-attention layers handle exact long-range entity-to-fact retrieval while DeltaNet layers maintain co-adapted local working state; removing the attention KV cache leaves orphaned recurrent signals rather than standalone retrievable memory.

---

## 4. Finding 2: Silence Is Solvable for Outer Grafted Memory via Attention-Slot Routing and Foreign-Memory KL

Since native states fail as standalone memory, we attach a separate **outer fast-weight memory** grafted onto the frozen core and meta-train only the graft parameters.

In our earlier `run7` baseline (`Qwen2.5-0.5B` + a 2-layer MLP fast-weight graft at layer 12, updated via one inner gradient step per 16 tokens), recall emerged at 8 entities (**14%** vs. **2%** no-memory) but collapsed by 32 entities (**4%**) and severely damaged unrelated prose: `wikitext-2` loss rose from **2.8 → 13.8 (+393%)**. Because the graft was trained only with matching memories, it fired unconditionally on ordinary text.

We tested two read mechanisms on `Qwen3.5-0.8B-Base`:
1. **Attention-Slot Routing (`slots08b`):** Project the memory readout $r_t$ into one position-free KV slot $(k_{\text{mem}}, v_{\text{mem}})$ scored inside the frozen full-attention softmax with a learned negative bias prior (`-2` init):
   $$\text{out}_t = \frac{Z_{\text{ctx}} \, o_{\text{ctx}} + \exp(s_{\text{mem}}) \, v_{\text{mem}}}{Z_{\text{ctx}} + \exp(s_{\text{mem}})}$$
2. **Learned Residual Gate (`gate08b`):** $h_t \leftarrow h_t + \sigma(g(h_t)) \, W_o r_t$.

Both arms were trained with a three-term objective: (a) answer cross-entropy with the *correct* episode's memory loaded, (b) KL divergence to the untouched base model on the same questions with a *foreign* memory loaded, and (c) KL divergence to the base model on unrelated `wikitext-2` blocks with a foreign memory loaded.

### Result
After 2,000 meta-training steps (500 questions/kind):
- **Generic language damage vanished:** `wikitext-2` loss shifted from `3.4625` (plain) to `3.4628` (**+0.01%**) for attention slots and `3.4639` (**+0.04%**) for the gate (vs. `+393%` in `run7`).
- **Foreign-memory silence held:** False recall under foreign memories remained **≤0.8%**.
- **Flat recall still collapsed:** At 8 entities, slots reached **6.4%** QA / **9.0%** cloze (vs. 82% / 97% in-context); at 32 entities, both arms fell to **0.4%–1.4%**.

---

## 5. Finding 3: The Bottleneck in Flat Fast-Weight Memory Is Compositional Addressing, Not Write Capacity

To isolate why flat outer memory stalled at ~1% recall at 32 entities, we probed write storage, supervision, and read addressing independently.

### 5.1 Write Collapse Under End-to-End Loss
Querying the 2,000-step MLP memory with its **own exact write keys** yielded only **16–28%** self-retrieval at 1–4 entities and **0.1%** at 128 entities. Replacing the MLP with a higher-capacity multi-head linear delta-rule memory (`4 heads × 512 × 256`) yielded **54–64%** all-token self-retrieval immediately after initialization, yet after 800 steps of end-to-end training self-retrieval fell to **2–5%** as the write gate $\beta$ collapsed (`0.27 → 0.02–0.07`). Early in training, the sparse answer cross-entropy gradient through a frozen core is overwhelmed by dense foreign-memory and prose KL penalties, incentivizing the optimizer to turn writes off.

### 5.2 Direct Retrieval Supervision Stabilizes Storage Without Lifting QA
Adding a dense **InfoNCE retrieval loss** directly on the memory readout at answer positions (contrasting against all other document tokens) kept writes selective (`β = 0.20` on answers vs. `0.05` on filler) and stabilized self-retrieval **flat from 1 to 128 entities** (`ans_doc = 0.22–0.30`). Capacity was not the bottleneck—yet QA recall remained near zero (**2.4%** @8, **0.8%** @32). Readout probing showed the query retrieved the right token nearly as often under a *foreign* memory as under the *own* memory (`0.23` vs. `0.21` @32): the query learned a coarse attribute-type prior without binding to the asked entity.

### 5.3 Standalone Addressability Probes
Even supervising the read query directly against ground-truth fact positions yielded `0%` QA at 32 entities. Training standalone linear projections directly on frozen hidden states—and probing the frozen model's own native pre-RoPE $q \cdot k$ attention heads without training—exposed the ceiling:

| Addressing Method (Unrestricted Over All Document Positions) | Cloze @8 | Cloze @32 | QA @8 | QA @32 |
|---|---:|---:|---:|---:|
| Learned linear map (seen templates, unseen people) | 49% | 16% | 23% | 9% |
| Learned linear map (held-out templates, unseen people) | 23% | 5% | 13% | 6% |
| **Native frozen attention $q \cdot k$ (best head, seen templates)** | **23%** | **8%** | **≤4%** | **≤1%** |

In context, frozen transformers do **not** jump from `"A:"` to `"Dakar"` in one dot product; retrieval is **multi-step and compositional**: earlier attention layers match exact name tokens (`Kalo`, `Venmira`) by token identity, and later layers extract the relation span inside the matched paragraph. A single dense read vector from `"A:"` cannot simultaneously hash an unseen proper name among 128 entities and select one of 5 relations.

---

## 6. Finding 4: Factoring Addressing (Entity $\to$ Relation) Unlocks Scale-Invariant Recall—With a Caveat

Probing the two stages separately confirmed the bottleneck: exact name-token entity matching achieves **100%** recall at 8, 32, and 128 entities, and restricting a learned linear relation query to that entity's paragraph (~83 tokens) achieves **100%** top-1 on seen templates and **83–92%** on held-out paraphrase templates—**completely flat from 8 to 128 entities**.

We instantiated this factored design as `EntityMemory`: paragraphs are assigned to their majority-mentioned proper name and written into per-entity delta-rule blocks $S_e \in \mathbb{R}^{4 \times 128 \times 256}$ (layer-15 hidden keys $\to$ next-token embeddings), indexed by `{entity_name → block_id}`. At read time, only the queried entity's block is loaded and read via attention slots at layers 15, 19, and 23; prompts mentioning no stored name bypass memory completely.

### Full Pre-Registered Evaluation (`ent-full`, $n = 500$/kind)

| World & Scale | Memory QA | Context QA (Strict / `:cf`) | Memory Cloze | Context Cloze | Memory 2-Hop | Context 2-Hop |
|---|---:|---:|---:|---:|---:|---:|
| **v2 @ 8 people** (~750 tok) | **84.4%** `[81, 87]` | 81.2% / *94.4%* | 73.4% `[69, 77]` | 96.2% `[94, 98]` | 16.4% | 17.6% |
| **v2 @ 32 people** (~3k tok) | **85.6%** `[82, 88]` | 76.2% / *92.0%* | 75.0% `[71, 79]` | 82.2% `[79, 85]` | 3.8% | 5.2% |
| **v2 @ 128 people** (~12k tok) | **84.2%** `[81, 87]` | 63.2% / *68.8%* | **78.6%** `[75, 82]` | 58.6% `[54, 63]` | 2.4% | 4.4% |
| **run7 @ 8 / 32 / 128** | — | — | **100% / 100% / 100%** | 96.4% / 96.7% / 83.5% | — | — |

Foreign/empty memory recall was `0.0%` across all v2 cells, and `wikitext-2` loss remained unchanged (`3.4624` vs. `3.4624`, ratio `1.000`). While in-context accuracy decayed over ~12,000 tokens (`94.4% → 68.8%` `:cf` QA), memory-only accuracy stayed flat (`84–86%`).

### Caveat
Stage 1 is a **symbolic hash-table lookup** over regex-extracted proper nouns (`[A-Z][a-z]+(?: [A-Z][a-z]+)+`) with majority-mention ownership. Scale-invariance and zero foreign-memory interference therefore hold **by construction of the external index**, not because a neural router solved interference. Moreover, each 5-fact entity block consumes a `4 × 128 × 256` `fp32` tensor (**~512 KB**)—roughly **5,000× larger** than the ~100 bytes of plain text it replaces.

---

## 7. Finding 5: Three Structural Failure Modes of Next-Token Fast-Weight Memories

Even after isolating a single entity's 5 facts into a dedicated 512 KB matrix, accuracy plateaued at **75–92%**. Error analysis exposed three deeper structural failure modes:

### 7.1 Surface-Cue Collision and Write-Side Erasure
Almost all residual errors occurred on `city`, where the memory returned **the same person's birth year** (`53–62%` of cloze city errors). Because the fast-weight write binds `key(h_t) → next_token` at the token *immediately preceding* the answer, both `"was born in Dakar"` and `"was born back in 1959"` compute their keys at the preposition `"in"` before observing the value.
- **Key collision:** Mean cosine similarity between `city` and `year` write keys was **0.71** (vs. `0.06–0.30` for all other relation pairs).
- **Order-dependent delta-rule erasure:** Under the delta rule, whichever fact appeared later in the paragraph overwrote the earlier one: oracle `year` recall dropped from **98–100% → 65–76%** when `city` followed `year`, and oracle `city` recall symmetrically dropped to **63–67%** when `year` followed `city`.
- Switching to a non-erasing additive (Hebbian) write removed order dependence but degraded overall recall (`qa city` fell to **48%** @128) due to unchecked superposition crosstalk.

### 7.2 Read-Side Chooser Blindness
Even after resolving write-side erasure (raising oracle `city` recall to **95–98%**), held-out prompts like `"X grew up in"` still triggered `year` readouts `26–42%` of the time, exhibiting a seed-dependent city/year seesaw. Giving each read layer **top-2 candidate queries** injected as two attention slots revealed that retrieval succeeded while selection failed:

| Diagnostic Metric (Top-2 Read, 8 / 32 / 128 entities) | Seed 0 | Seed 1 |
|---|---|---|
| Cloze `city` — **either candidate right** (`any_ok`) | **97% / 98% / 97%** | **100% / 98% / 99%** |
| Cloze `year` — **either candidate right** (`any_ok`) | **100% / 100% / 99%** | **99% / 94% / 96%** |
| Cloze `city` — candidate chosen by frozen attention | 72% / 68% / 69% | 91% / 81% / 81% |
| **Attention chooser accuracy when candidates disagree** | **57%** (213/371) | **51%** (184/361) |

The two candidate slots cleanly captured `(city, year)` at **94–100%** recall on both seeds, yet the frozen attention layer selected between them at **chance (51–57%)**.

### 7.3 Tokenization-Driven Surface-Form Competition
Decoding each top-2 candidate to its nearest vocabulary token and using the **base LM's own next-token log-probability** to choose also failed (**44% / 53%** accuracy on disagreements; cloze `city` fell to `40–67%` while `year` hit `94–100%`). Qwen's tokenizer splits `" 1978"` into a bare space token `" "` followed by single digits, so **783/783** year candidates decoded to `" "`. After `"X grew up in"`, the base model scores `" "` at approximately `-1.4` nats (covering every digit-starting continuation) versus `-9.4` nats for a specific city such as `" Dakar"`—an extreme case of surface-form competition (Holtzman et al., 2021).

Additionally, multi-token generation suffered from **continuation loops** (the loaded memory slot re-injecting the answer on subsequent steps, e.g., `"Juniper Street Street Street"`), and 2-hop queries scored **2.4%** @128 (4.4% in-context on `0.8B`).

---

## 8. Finding 6: Hybrid Division of Labor and the Limits of Training-Free State Boxes (`Qwen3.5-4B`)

Findings 1–5 showed that single-layer `h_t → next_token` associative grafts behave as brittle lexical prefix tables. A natural follow-up—explicitly motivated in our `bb2` discussion—is to bypass single-layer grafts altogether and **persist the hybrid model's own native multi-layer cache (`DynamicCache`)** after reading a procedural manual once, discarding the raw text and letting full multi-layer attention handle compositional rule execution natively.

We evaluate this hypothesis on `Qwen/Qwen3.5-4B` using the pre-registered, SHA-256-frozen counterfactual CLI DSL (`v3/`).

### 8.1 Model Floor Check: Procedural Execution Requires Chain-of-Thought
Without thinking tokens (`enable_thinking=False`, `max_new_tokens=64`), both `Qwen3.5-0.8B` (**0/40** pairs, **0/80** singles) and `Qwen3.5-4B` (**0/40** pairs, **2/80** singles) fail completely on `dev/pairs`. Isolated 1-op probes on `4B` (`v3/phase1_diag.py`) show that even single-step sorting with tie-breaks (`1op_sort_tie = 2/20 = 10.0%`) and flag-reversed sorting (`1op_flag_r_reverse = 1/12 = 8.3%`) fail without scratchpad tokens.

Enabling `enable_thinking=True` recovers execution once the token budget accommodates reasoning: at `max_new_tokens=1024`, `Qwen3.5-4B` reaches `17/40` pairs (`42.5%`) with `28/80` budget-capped queries; raising the cap to `2048` (`v3/phase1_rerun_capped.py`) yields **31/40 pairs (77.5%)** and **69/80 singles (86.25%)** with `0` exhaustions (mean `894.6` output tokens).

### 8.2 Native Hybrid State Parity and Split-Brain Ablation (`dev/pairs`)
For each of the 20 dev manuals (mean prefix `272.9` tokens; **899 bytes** raw UTF-8), we run a single forward pass, serialize the complete `DynamicCache` to disk (`.pt`), discard all manual text and prefix token IDs, and reload strictly from disk (`v3/box.py`, `v3/phase2a.py`). Disk reload matches the in-memory cache bit-for-bit (`max |Δlogit| = 0.0`).

An uncompressed `Qwen3.5-4B` state box occupies **`60.87 MB`** on disk:
- **24 Gated DeltaNet `recurrent_states` (`fp32`):** `50.33 MB` (**82.7%**, fixed $O(1)$ size)
- **8 Full-Attention KV layers (`fp16`/`bf16`):** `8.94 MB` (**14.7%**, linear in manual length)
- **24 Gated DeltaNet `conv_states` (`fp16`/`bf16`):** `1.57 MB` (**2.6%**, fixed $O(1)$ size)

Ablating the two halves on `dev/pairs` (`fp16`, `max_new_tokens=2048`, greedy, `runs/v3/phase2b/`):

| Condition (`dev/pairs`, `Qwen3.5-4B` `fp16`) | Effective State Bytes | Strict `pair_acc` | Strict `single_acc` | Budget Exh. | Exact Gold in Raw Trace |
|---|---:|---:|---:|---:|---:|
| `full` (KV + DeltaNet + conv) | `60.85 MB` | **32/40 (80.0%)** | **70/80 (87.5%)** | 1/80 | — |
| `deltanet_only` (24 linear layers; KV dropped) | `51.90 MB` | **0/40 (0.0%)** | **0/80 (0.0%)** | 80/80 | — (hallucinates tool undefined) |
| `kv_only` (8 KV layers; DeltaNet zeroed) | `8.94 MB` | **0/40 (0.0%)** | **3/80 (3.8%)** | 77/80 | **73/80 (91.25%)** |

**Mechanistic finding:** Although DeltaNet states account for **82.7%** of cache memory, they carry **zero usable verbatim manual recall** on `4B`—reproducing Finding 1 at 5× larger scale on procedural rules. Conversely, the **8 attention KV layers alone (`14.7%` of bytes)** store all five rules verbatim and enable the model to compute the exact gold output inside its thinking trace in **73/80 (91.25%)** queries. `kv_only` fails strict scoring (`3/80`) almost exclusively because zeroing the 24 DeltaNet states destabilizes `</think>` termination, trapping the model in verification loops until the 2,048-token cap (`77/80`).

### 8.3 Training-Free Compression Sweep (`dev/pairs`) and Shared-Anchor DeltaNet
Motivated by the Phase 2b asymmetry, we tested whether the `51.90 MB` of per-manual DeltaNet state can be compressed via per-box quantization (`int4`), truncated SVD (`svd_r8_int8`, `svd_r4_int8`), or replaced entirely by **one tool-agnostic shared DeltaNet anchor** (`dn_shared`, computed once from a 67-token generic placeholder prompt: `51.92 MB` fixed overhead, `0` marginal DeltaNet bytes/manual), combined with 8-bit / 4-bit grouped KV quantization (`group_size=32`) and attention-mass KV slot eviction (`v3/compress.py`, `v3/phase4.py`):

| Preset (`dev/pairs`, 40 pairs = 80 queries) | Marginal File Size / Box | Ratio vs. `60.87 MB` | Retained KV Slots | Strict `pair_acc` | Strict `single_acc` | Exh. |
|---|---:|---:|---:|---:|---:|---:|
| `full` (`fp16` reference) | `60.85 MB` | `1.0×` | 272.9 (100%) | **32/40 (80.0%)** | **70/80 (87.5%)** | 1 |
| `kv16_dn_int4` | `17.24 MB` | `3.5×` | 272.9 (100%) | 26/40 (65.0%) | 64/80 (80.0%) | 12 |
| `kv16_dn_svd8_int8` | `11.77 MB` | `5.2×` | 272.9 (100%) | 24/40 (60.0%) | 62/80 (77.5%) | 12 |
| `kv16_dn_svd4_int8` | `10.97 MB` | `5.5×` | 272.9 (100%) | 11/40 (27.5%) | 35/80 (43.8%) | 44 |
| `kv16_dn_shared` (+`51.9 MB` shared anchor) | `8.95 MB` | `6.8×` | 272.9 (100%) | 28/40 (70.0%) | 66/80 (82.5%) | 6 |
| `kv4_dn_svd8_int8` | `5.35 MB` | `11.4×` | 272.9 (100%) | 27/40 (67.5%) | 62/80 (77.5%) | 8 |
| `kv8_dn_shared` (+`51.9 MB` shared anchor) | `4.52 MB` | `13.5×` | 272.9 (100%) | 27/40 (67.5%) | 65/80 (81.2%) | 7 |
| `kv4_dn_shared` (+`51.9 MB` shared anchor) | `2.53 MB` | `24.1×` | 272.9 (100%) | 29/40 (72.5%) | 66/80 (82.5%) | 7 |
| `kv4_r75_dn_shared` (`attn` eviction) | `1.90 MB` | `32.0×` | 204.5 (75%) | 26/40 (65.0%) | 61/80 (76.2%) | 5 |
| `kv4_r50_dn_shared` (`attn` eviction) | `1.27 MB` | `48.0×` | 136.4 (50%) | 16/40 (40.0%) | 50/80 (62.5%) | 4 |
| `kv4_r25_dn_shared` (`attn` eviction) | `0.64 MB` | `95.6×` | 67.9 (25%) | 2/40 (5.0%) | 19/80 (23.8%) | 0 |

Two clear patterns emerge on `dev`:
1. **Shared-Anchor DeltaNet dominates per-box DeltaNet compression:** Replacing per-manual DeltaNet states with a single generic anchor rescues `kv_only` from `0.0% → 70.0%` pairs and outperforms per-box `int4` (`65.0%`) and `svd8_int8` (`60.0%`) at a fraction of the marginal footprint.
2. **Dense procedural manuals resist training-free KV eviction:** Pruning KV slots by reading attention mass degrades pair accuracy sharply (`72.5% → 65.0% → 40.0% → 5.0%` from `100% → 25%` retention), because almost every clause in a 1-page specification is load-bearing.

### 8.4 Strictly Blind Test Evaluation (`bench_blind_test.json`) and Honest Audit
Freezing hyperparameters on `dev` and evaluating once on the 100 unseen counterfactual pairs (200 queries) and 8-tool library in `bench_blind_test.json` (`runs/v3/phase6_blind*`):

#### Suite 1 — Counterfactual Pairs (`100` pairs = `200` queries, Wilson 95% CIs)

| Method | Marginal Storage / Manual | Ratio vs. Raw Text (`899 B`) | Strict `pair_acc` (95% CI) | Strict `single_acc` (95% CI) | Exh. | Completed Acc. |
|---|---:|---:|---:|---:|---:|---:|
| `no_manual` | `0 B` | — | **0.0%** `[0.0%, 3.7%]` | **0.0%** `[0.0%, 1.9%]` | 194 | — |
| `in_context_single` (raw text) | `899 B` | `1.0×` | **79.0%** `[70.0%, 85.8%]` | **89.0%** `[83.9%, 92.6%]` | 10 | 93.7% (178/190) |
| `uncompressed_box` | `60.87 MB` | `67,700×` | **77.0%** `[67.9%, 84.2%]` | **88.0%** `[82.8%, 91.8%]` | 9 | 92.1% (176/191) |
| `kv4_dn_shared` (+`51.92 MB` anchor) | `2.53 MB` | `2,811×` | **59.0%** `[49.2%, 68.1%]` | **77.5%** `[71.2%, 82.7%]` | 17 | 84.7% (155/183) |

*(A second pre-registered compressed preset, `kv4_r75_dn_shared`, began running on `blind_test`—scoring `1/5` pairs and `6/10` singles on pair 0 with `2` exhaustions—before the session terminated early; its partial predictions remain preserved in `runs/v3/phase6_blind_comp/pairs_kv4_r75_dn_shared_preds.json`.)*

#### Suite 2 — 8-Tool Sequential Library (`N = 8`, `32` unseen queries, `6.91 KB` total raw text)

| Method (`blind_test/seq`, `N=8`) | Total Storage on Disk | Accuracy (95% CI) | Mean Latency (T4 `fp16`) |
|---|---:|---:|---:|
| `no_manual` | `0 B` | **0.0%** `[0.0%, 10.7%]` | — |
| `in_context_all` (all 8 manuals concatenated, `2,006` in-tok) | `6.91 KB` | **71.9%** `[54.6%, 84.4%]` | `39.8 s`* |
| `in_context_selected` (tool-name router $\to$ raw `.txt`) | `6.91 KB` | **87.5%** `[71.9%, 95.0%]` | `14.7 s` |
| `uncompressed_box` (tool-name router $\to$ `.pt` cache) | `485.8 MB` | **84.4%** `[68.3%, 93.1%]` | `15.4 s` |
| `kv4_dn_shared` (tool-name router $\to$ `.pt` + shared anchor) | `71.81 MB` (`19.89 MB` + `51.92 MB`) | **75.0%** `[57.9%, 86.8%]` | `15.8 s` |

*\*Methodological note on latency:* `in_context_all` at `N=8` ran at `batch_size=4` via uncompacted `model.generate()`, whereas box methods ran at `batch_size=8` with custom dynamic active-batch compaction (`_compact_cache`). Even with that implementation advantage, `in_context_selected` (reading `899 B` of raw text per query in ~315 ms) outperformed both box methods in both accuracy and latency.

#### Critical Negative Takeaways from Blind Evaluation
1. **Dev selection overfit + genuine quantization/anchor degradation:** `kv4_dn_shared` peaked on the small 40-pair dev set (`72.5%`, slightly above `kv8`/`kv16` by sampling noise) and fell **13.5 points** on the 100-pair blind test (`59.0%` pairs, 20 points below `in_context_single`). Of the `34` single-query regressions relative to `uncompressed_box`, only `13` were budget exhaustions; `21` were completed-but-wrong reasoning errors (`84.7%` vs. `92.1%` on completed queries), showing that 4-bit KV quantization + anchor mismatch subtly perturbs multi-step CoT execution.
2. **Storage inversion vs. raw text:** Even after `24.1×` cache compression, `kv4_dn_shared` consumes **2,811× more storage per manual** than raw UTF-8 text (and **10,142× more** for the 8-tool library once the `51.92 MB` shared anchor is counted), while saving only ~`315 ms` of prefill against `~14,500 ms` of thinking-token decode (~2% of query runtime).
3. **Non-silence and trivial revision:** Keeping any manual box loaded during unrelated English prose (6 passages, 245 tokens) raised perplexity from **`37.33` (`no_box`) to `124.68` (`uncompressed_box`) / `126.74` (`kv4_dn_shared`)**, matching keeping the raw manual in context (`124.85`, $\Delta\text{NLL} = -0.0013$ vs. raw; note also that `no_box` omits the CLI system-prompt wrapper). Similarly, single-rule revision (`v3/phase6_blind.py`) succeeds with `0%` stale v1 (`14/16` uncompressed, `16/16` compressed, `14/16` in-context) purely by construction: each tool is an independent `.pt` file deleted and re-prefilled via external routing, functionally identical to editing a `.txt` file prior to RAG.

---

## 9. Synthesis: Fundamental Limits of Persistent Forward-Pass Memory on Frozen Models

Combining our `0.8B` fast-weight graft study (Findings 1–5) and our `4B` hybrid state-box study (Finding 6) exposes five general constraints that explain why single-pass neural "boxes" on frozen small models fail to replace lossless text retrieval:

1. **Query-Blind Compaction vs. Query-Conditioned Retrieval (Information Theory):**
   Novel technical specs and arbitrary entity-attribute bindings carry high conditional entropy $H(D \mid \text{core})$. Compacting $D \to Z$ at write time before knowing the future query $q$ is strictly bounded by the Data Processing Inequality ($I(Z; A \mid q) \le I(D; A \mid q)$). Lossless UTF-8 storage + query-time RAG defers selection until $q$ is known, avoiding write-time information loss at ~1 byte/character.
2. **Fixed-State Rank and Superposition Bounds (Linear Algebra & Communication Complexity):**
   A fixed-size recurrent or fast-weight matrix $S \in \mathbb{R}^{d_k \times d_v}$ can store at most $O(d_k)$ mutually orthogonal associations without interference; overlapping write keys cause either superposition crosstalk (Hebbian writes) or order-dependent erasure (delta-rule writes, Finding 5.1). Consistent with communication-complexity lower bounds requiring $\Omega(N)$ state bits for exact arbitrary recall (Jelassi et al., 2024), pretrained DeltaNet states fail completely as standalone memory at both `0.8B` and `4B`.
3. **Compositional Addressing Cannot Collapse to One Dense Query:**
   Frozen transformers retrieve facts via multi-layer compositional circuits (exact token-level entity induction followed by local relation extraction). Collapsing this into a single layer's dense dot product fails at scale (Finding 3).
4. **Frozen-Core Representation Mismatch and Inability to Re-Read:**
   A frozen core lacks circuits for disambiguating injected neural slots (Finding 5.2: `51–57%` chance-level selection despite `97–100%` top-2 recall) and cannot re-attend to verbatim source text when reasoning ambiguities arise.
5. **The Modular-Box Paradox:**
   Avoiding superposition collapse while maintaining silence and editability forces partitioning knowledge into many small, isolated boxes selected by an external router. Structurally, `{partition corpus → index → route top-k at query time → feed to model}` **is RAG**—differing only by replacing lossless, model-agnostic UTF-8 text with a `2,800×–5,000×` larger, lossy, model-locked tensor payload.

### Where Neural State Persistence *Does* Retain a Valid Niche
Our results narrow the legitimate application space to two concrete regimes—neither of which replaces lossless RAG for exact short-document lookup:
- **Hybrid Long-Context Prefix-Cache Serving (Systems):** On long coupled contexts (`16k–128k` tokens) where prefill latency dominates time-to-first-token (TTFT), our Phase 2b **Shared-Anchor DeltaNet** observation suggests that hybrid Transformer/DeltaNet serving engines (`vLLM`, `SGLang`, `llama.cpp`) may not need to persist `50+ MB` of `fp32` recurrent state per cached prefix if a domain/length-matched anchor preserves generation stability while exact recall remains in the sparse full-attention KV layers. Testing whether this holds at `16k–64k` tokens with optimized kernels (`flash-linear-attention`, `causal_conv1d`) is a clean, concrete systems follow-up.
- **Offline Iterative Consolidation (Not Single-Pass Frozen Writes):** Internalizing global structure across large coupled corpora (`10k–100k` tokens) into compact working memory (`128–512` KV slots or lightweight LoRA weights) likely requires offline context distillation / self-study (e.g., Cartridges-style consolidation) rather than a single forward pass on a frozen core—and works best *paired with* lossless RAG for verbatim lookup rather than replacing it.

---

## 10. Summary of Experimental Evidence

| Experiment / Artifact | Backbone | Core Question Tested | Key Quantitative Result | Takeaway |
|---|---|---|---|---|
| **Native DeltaNet persistence** (`runs/base08b`) | `Qwen3.5-0.8B-Base` | Do pretrained DeltaNet states carry standalone fact recall? | **0/1,000** single-fact recall @8/32; `wikitext-2` loss `2.83 → 4.88` | Hybrid recurrent states fail without attention KV. |
| **Foreign-memory KL + Slots/Gate** (`runs/slots08b`, `gate08b`) | `Qwen3.5-0.8B-Base` | Can grafted outer memory stay silent on unrelated text? | Generic loss **`+0.01%`** (vs. `+393%` in `run7`); foreign `≤0.8%`; QA @32 `0.4%` | Silence is solved; flat recall is blocked elsewhere. |
| **Write-rule & retrieval screens** (`runs/diag08b`, `scr-d4ret`) | `Qwen3.5-0.8B-Base` | Is write capacity the bottleneck? | End-to-end training collapses $\beta$ (`0.27 → 0.02`); InfoNCE stabilizes storage flat to 128 (`0.22–0.30`), QA ≈ `0%` | Capacity is not the limit; read addressing is. |
| **Addressability probes** (`runs/addrprobe`, `nat-*`, `ent-test`) | `Qwen3.5-0.8B-Base` | Can one dense query locate a fact among 128 entities? | Unrestricted held-out top-1: `23% → 2%`; native $q \cdot k$ QA `≤4%`; within-entity top-1: **83–92% flat** | Frozen retrieval is compositional (`entity → relation`). |
| **Factored `EntityMemory`** (`runs/ent-full`, $n=500$/kind) | `Qwen3.5-0.8B-Base` | Does symbolic entity factoring unlock flat scaling? | Memory QA **84.4 / 85.6 / 84.2%** vs. Context `:cf` `94.4 / 92.0 / 68.8%` @8/32/128; generic `1.000` | Flat scaling achieved via external symbolic index (~512 KB/entity). |
| **Erase & Top-2 diagnostics** (`runs/erase-*`, `lmchoose-*`) | `Qwen3.5-0.8B-Base` | Why do `city`/`year` fail inside a 5-fact block? | Key `cos = 0.71`; order erasure (`100% → 65%`); top-2 `any_ok` **97–100%**, attn chooser **51–57%**, LM prior **44–53%** | Next-token fast weights hit surface collision, chooser blindness, and tokenization bias. |
| **Hybrid State Ablation** (`runs/v3/phase2b`, `dev/pairs`) | `Qwen3.5-4B` | Where does procedural rule memory live in a 3:1 hybrid? | `full` **80.0%** pairs (`60.85 MB`); `deltanet_only` **0.0%** (`51.9 MB`); `kv_only` **0.0%** strict (`8.94 MB`) yet **73/80 (91.25%)** exact gold in trace | Verbatim rules live in the 8 KV layers; 24 DeltaNet layers stabilize `</think>` termination. |
| **Training-Free Box Compression** (`runs/v3/phase4*`, `dev`) | `Qwen3.5-4B` | Can shared DeltaNet + KV quant/eviction compress boxes? | `kv4_dn_shared`: **72.5%** pairs (`2.53 MB` + `51.9 MB` anchor); KV eviction `75/50/25%` $\to$ `65/40/5%` | Shared anchor beats per-box DN SVD/int4; dense rules resist KV eviction. |
| **Frozen Blind Test** (`runs/v3/phase6_blind*`, `100` pairs) | `Qwen3.5-4B` | Does `kv4_dn_shared` generalize and compete with raw text? | `in_context` **79.0%** (`899 B`); `uncompressed_box` **77.0%** (`60.87 MB`); `kv4_dn_shared` **59.0%** `[49.2, 68.1]` (`2.53 MB` + `51.9 MB`); silence PPL `37.3 → 124.7` | 20-pt blind-test drop and `2,811×` storage overhead vs. raw UTF-8 text. |

---

## Reproducibility & Artifacts

All code, frozen benchmarks, decision logs, and raw per-example prediction JSONs are archived in the repository:
- **v1 baseline (`run7`):** `bb.py`, `runs/run7/graft.pt`
- **v2 declarative fast-weight memory (`bb2/`):** `bb2/{core,memory,slots,entity,world,train,eval}.py`, reference checkpoint `runs/ent-full/graft.pt`, chronological notebook `notes/lab-notebook.md` and decision log `notes/decisions.md`
- **v3 counterfactual procedural boxes (`v3/`):** `v3/{dsl,bench,box,compress,phase1,phase1_diag,phase1_rerun_capped,phase2a,phase3,phase4,phase6_blind}.py`, pre-registered protocol `notes/v3-protocol.md`, frozen benchmarks `runs/v3/bench_dev.json` (`sha256=bb92cced62fa6c0dce7d5ec480b9c1d028137d4b4ce87e09120a2dd8a3f7f429`) and `runs/v3/bench_blind_test.json` (`sha256=90c1d3ee7855ae7bb62011557806a416f45cb5a0a773328f5852a9eb4180e8ab`), and full raw outputs under `runs/v3/`

---

## References

- Behrouz, A., Zhong, P., & Mirrokni, V. (2024). *Titans: Learning to Memorize at Test Time.* arXiv:2501.00663.
- Chevalier, A., Wettig, A., Ajith, A., & Chen, D. (2023). *Adapting Language Models to Compress Contexts (AutoCompressors).* EMNLP 2023.
- Ge, T., Hu, J., Wang, L., Wang, X., Chen, S.-Q., & Wei, F. (2024). *In-Context Autoencoder for Context Compression in a Large Language Model (ICAE).* ICLR 2024.
- Holtzman, A., West, P., Shwartz, V., Choi, Y., & Zettlemoyer, L. (2021). *Surface Form Competition: Why the Highest Probability Answer Isn't Always Right.* EMNLP 2021.
- Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). *Repeat After Me: Transformers are Better than State Space Models at Copying.* ICML 2024.
- Mu, J., Li, X., & Goodman, N. (2023). *Learning to Compress Prompts with Gist Tokens.* NeurIPS 2023.
- Schmidhuber, J. (1992). *Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks.* Neural Computation.
- Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). *Learning to (Learn at Test Time): RNNs with Expressive Hidden States.* ICML 2024.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025.
