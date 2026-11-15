# Related work (literature scan, 2026-11-13)

Scope: alternatives to the standard KV-cache context, and persistent fast-weight memory, as they bear on baby-brain's question: can a pretrained LM learn facts **by reading** (forward passes only), keep them in a saved memory state, and recall them later with the text out of context?

How to read this file
- Every arXiv ID below was checked on 2026-11-13 by fetching `arxiv.org/abs/<id>` and matching the title. Summaries come from the abstract (and the paper where noted); numbers are the authors' own claims unless marked otherwise.
- "Open weights" was checked against the Hugging Face API on 2026-11-13 where it says **verified**. "Not checked" means we did not confirm a checkpoint; do not cite it as available.
- "Relation" says what the work means for baby-brain. Our own judgments are marked as such.
- Companion file: [context-arch-track.md](context-arch-track.md) (gaps, candidate architectures, Kaggle test specs).

## 0. The three findings that matter most for phase 2

1. **On Qwen3.5 itself, exact facts live in the attention KV cache, not in the recurrent (DeltaNet) state.** Afendulev et al. split prompts and keep only the KV cache or only the recurrent state: factual recall keeps 64-98% of full accuracy through attention and **drops to zero through the recurrent state**; language and persona survive mostly through the recurrent state; a state-swap experiment shows content comes from the KV side and phrasing from the recurrent side. Models: Qwen3.5 and Falcon-H1 (sizes not stated on the abstract page). [arXiv 2609.04434](https://arxiv.org/abs/2609.04434) (Findings of EMNLP 2026). Consistent with Lee et al., who find in pretrained GLA/GDN models that "in hybrid models ... the memory supporting recall shifts mostly to the full-attention KV state" (paraphrase of abstract) [arXiv 2609.33093](https://arxiv.org/abs/2609.33093).
   *Relation:* this predicts that decision D4 step 1 (persist native DeltaNet states, no training) will give near-zero memory-only fact recall, and supports D5's choice of entering memory through the full-attention layers. It does not show the facts are *absent* from the state, only that the pretrained model does not *read* them from it; that distinction is untested (gap G5 in the track file).
2. **Loading a pre-computed state instead of re-reading the text already works in other settings**: for skills/tasks in Mamba (State Soup, [2406.08423](https://arxiv.org/abs/2406.08423)), for retrieved documents in SSMs (PICASO, [2502.17605](https://arxiv.org/abs/2502.17605); document souping, [2505.24033](https://arxiv.org/abs/2505.24033); PRECOG, [2608.02560](https://arxiv.org/abs/2608.02560)), and for corpora as trained KV caches (Cartridges, [2506.06266](https://arxiv.org/abs/2506.06266)). None of these is a pretrained delta-rule hybrid storing new facts for later recall.
3. **Forward-only "read once, answer later without the text" exists, but through generated adapters**: Generative Adapter ([2411.05877](https://arxiv.org/abs/2411.05877)) and Doc-to-LoRA ([2602.15902](https://arxiv.org/abs/2602.15902)) map a document to weight deltas in one forward pass. They are the closest prior art to "learning by reading" and the baseline reviewers will ask about.

---

## 1. Delta-rule family (linear attention as an online fast-weight learner)

**Linear Transformers Are Secretly Fast Weight Programmers** (Schlag, Irie, Schmidhuber, 2021). [arXiv 2102.11174](https://arxiv.org/abs/2102.11174)
Shows linear attention is equivalent to a fast-weight programmer whose weight matrix is written with outer products, and proposes the delta-rule update (subtract the current read before writing) to fix capacity/overwrite problems.
*Relation:* the theoretical root of treating DeltaNet's state as a weight-like memory. Code only; no LM checkpoints relevant to us.

**DeltaNet, parallelized** (Yang et al., 2024). [arXiv 2406.06484](https://arxiv.org/abs/2406.06484)
Makes delta-rule linear transformers trainable at scale with a chunkwise parallel (WY-representation) algorithm; trains 1.3B models on 100B tokens.
*Relation:* the kernel family Qwen3.5 uses. Open weights: **verified** `fla-hub/delta_net-1.3B-100B`, `fla-hub/delta_net-2.7B-100B` on Hugging Face (research-scale, not instruction-tuned).

**Gated DeltaNet** (Yang, Kautz, Hatamizadeh, 2024). [arXiv 2412.06464](https://arxiv.org/abs/2412.06464)
Adds Mamba-2-style scalar gated decay to the delta rule: the state can both forget quickly (gate) and edit precisely (delta). Hybrids with sliding-window/full attention outperform pure variants.
*Relation:* this is the linear layer inside Qwen3.5 and Qwen3-Next. Per head, the update is affine in the previous state (S_t = S_{t-1}·α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ in the paper's notation), which is what makes the "affine document operator" idea in the track file possible. FLA reference checkpoint `fla-hub/gated_deltanet-1.3B-100B` returned HTTP 401 (gated/private) on 2026-11-13: treat as not openly available.

**Qwen3.5 small models** (Qwen team, Feb 2026). Model cards: [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), [2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base), [4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base).
Repeating blocks of 3 Gated DeltaNet layers + 1 gated full-attention layer; Apache 2.0; multimodal wrapper. Exact dims are in [setup-facts.md](setup-facts.md) (from config.json).
*Relation:* our core (D3). Open weights: **verified** (all three Base repos exist).

**Qwen3-Next** (Qwen team, 2025). [Qwen/Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)
Earlier 3:1 Gated DeltaNet / gated attention MoE hybrid that Qwen3.5 inherits. *Relation:* same mechanism at 80B; too large for us. Open weights: **verified**.

**Kimi Linear / Kimi Delta Attention (KDA)** (Kimi Team, 2025). [arXiv 2510.26692](https://arxiv.org/abs/2510.26692)
KDA refines Gated DeltaNet with channel-wise (finer-grained) gating; interleaved 3:1 with full attention (MLA). Claims up to 75% KV-cache reduction and up to 6× decoding throughput at 1M context vs full attention.
*Relation:* evidence that the 3:1 delta-rule hybrid is converging as an industry design, so findings on Qwen3.5 should transfer. Open weights: **verified** [moonshotai/Kimi-Linear-48B-A3B-Base](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base) (48B MoE; too large for Kaggle).

**Gated DeltaNet-2** (2026). [arXiv 2605.22791](https://arxiv.org/abs/2605.22791)
Separates the delta rule's single scalar into a channel-wise *erase* gate and a channel-wise *write* gate; reduces to KDA and to Gated DeltaNet as special cases. Accepted at NeurIPS 2026 (per search result; not verified on the venue site).
*Relation:* a decoupled erase/write gate is exactly the control a persistent memory needs (write new facts without erasing old ones). No open pretrained checkpoint found (not checked further).

**DeltaProduct** (Siems et al., 2025). [arXiv 2502.10297](https://arxiv.org/abs/2502.10297)
Takes several delta-rule (Householder) steps per token for more expressive state transitions (state tracking). *Relation:* background on richer write operators; no checkpoint we need.

**RWKV-7 "Goose"** (Peng et al., 2025). [arXiv 2503.14456](https://arxiv.org/abs/2503.14456)
Attention-free RNN with a generalized delta rule (vector-valued gating, in-context learning rates); 0.19-2.9B World models trained on multilingual data; Apache 2.0.
*Relation:* the only **pure** recurrent delta-rule family with open weights across our size range, so it is the natural "no full attention at all" control for the context-architecture question. Open weights: **verified** e.g. [RWKV/RWKV7-Goose-World3-1.5B-HF](https://huggingface.co/RWKV/RWKV7-Goose-World3-1.5B-HF), `RWKV7-Goose-World2.9-0.4B-HF`, plus newer G1-series checkpoints (1.5B-13.3B, dated 2026) under the RWKV and fla-hub orgs.

**State tuning (RWKV / SSMs).** RWKV community "state tuning" trains only the initial recurrent state ([RWKV wiki](https://wiki.rwkv.com/RWKV-Fine-Tuning/State-Tuning.html)); MIDI-RWKV reports initial-state tuning beating LoRA in low-sample adaptation ([arXiv 2506.13001](https://arxiv.org/abs/2506.13001)); State-offset Tuning reports initial-state tuning trails other PEFT on SSMs and proposes a per-timestep offset ([arXiv 2503.03499](https://arxiv.org/abs/2503.03499)).
*Relation:* the recurrent state is a usable parameter slot that can hold task information, but these methods write it by **gradient descent**, not by reading. Useful as an upper bound for "how much can a DeltaNet state hold if written optimally".

## 2. Test-time training and deep fast-weight memories

**TTT layers** (Sun et al., 2024). [arXiv 2407.04620](https://arxiv.org/abs/2407.04620)
The hidden state is itself a model (TTT-Linear, TTT-MLP) updated by a gradient step on a self-supervised loss per token/mini-batch; 125M-1.3B experiments.
*Relation:* the conceptual parent of run7's graft (an MLP updated by inner-loop gradient). Code released; no general-purpose LM checkpoint we could use (not checked).

**Titans** (Behrouz, Zhong, Mirrokni, 2024). [arXiv 2501.00663](https://arxiv.org/abs/2501.00663)
A neural long-term memory (MLP) written at test time by a "surprise" gradient with momentum and weight-decay forgetting, combined with attention as short-term memory (MAC/MAG/MAL variants).
*Relation:* run7's design is Titans-like. No official weights: search found no Google release, only an unofficial PyPI implementation ([search summary of press coverage](https://the-decoder.com/google-outlines-miras-and-titans-a-possible-path-toward-continuously-learning-ai/); confirms our lab-notebook note).

**MIRAS / "It's All Connected"** (Behrouz et al., 2025). [arXiv 2504.13173](https://arxiv.org/abs/2504.13173)
Frames sequence models as test-time associative memories defined by four choices (memory architecture, attentional bias/objective, retention gate, online optimizer); derives Moneta/Yaad/Memora. *Relation:* vocabulary for describing our candidates (each one is a choice on these four axes). No weights.

**ATLAS** (Behrouz et al., 2025). [arXiv 2505.23735](https://arxiv.org/abs/2505.23735)
Memory optimized over a sliding window of past tokens (the "Omega rule") rather than the last token only, with higher-capacity feature maps and a second-order-style optimizer. *Relation:* argues the write rule, not just memory size, limits recall; relevant to run7's collapse past ~8 people. No weights (not found).

**Test-time regression** (Wang et al., 2025). [arXiv 2501.12352](https://arxiv.org/abs/2501.12352)
Unifies linear attention, SSMs, DeltaNet and softmax attention as (weighted) regression from keys to values solved online. *Relation:* justifies candidate C2 in the track file: replacing a KV cache with a closed-form regression memory over the same keys/values is a principled approximation, not an ad-hoc hack.

**LaCT: Test-Time Training Done Right** (Zhang et al., 2025; ICLR 2026). [arXiv 2505.23884](https://arxiv.org/abs/2505.23884)
Updates fast weights on very large chunks (2K-1M tokens) with window attention inside chunks; reaches high GPU utilization and nonlinear fast-weight state up to 40% of model parameters.
*Relation:* large-chunk writes are what a "read a whole document, then store" memory needs; also answers run7's lab-notebook issue 6 (per-chunk create_graph cost). Code released (not checked for weights).

**In-Place TTT** (Feng et al., 2026; ICLR 2026 oral). [arXiv 2604.06169](https://arxiv.org/abs/2604.06169)
Retrofits TTT to existing LLMs by treating each MLP block's final projection (W_down) as fast weights, with a next-token-aligned objective and chunk-wise updates; reported on a 4B model to 128k context. Code at ByteDance-Seed/In-Place-TTT (per arXiv comments).
*Relation:* the strongest evidence that a pretrained model's own weights can be the fast-weight store without breaking it. Still gradient-based writes at test time. Weights: not checked.

**Test-Time Training with Next-Token Prediction** (2026). [arXiv 2606.21803](https://arxiv.org/abs/2606.21803)
Follow-up to in-place TTT that uses the next position's hidden state at the same layer as the update target. *Relation:* a write target that aligns memory with what the model will need to predict, analogous to our recall objective.

**End-to-End Test-Time Training for Long Context (TTT-E2E)** (Tandon et al., 2025). [arXiv 2512.23675](https://arxiv.org/abs/2512.23675)
Sliding-window Transformer that keeps learning on its context at test time by next-token prediction, with meta-learned initialization; 3B on 164B tokens; claims it scales with context like full attention while Mamba 2 and Gated DeltaNet do not, at constant latency.
*Relation:* the closest existing instance of "context is fast weights all the way down" (only a sliding window of exact tokens). Trained from scratch; we cannot afford that, hence candidate C2 retrofits the idea onto Qwen3.5. Weights: not checked.

**Nested Learning / Hope** (Behrouz, Razaviyayn, Zhong, Mirrokni; NeurIPS 2025). [arXiv 2512.24695](https://arxiv.org/abs/2512.24695)
Views a model as nested optimization problems at different update frequencies; proposes a Continuum Memory System (chain of MLP memories updated at different rates) and the Hope architecture (self-modifying sequence model + CMS), with reported gains on continual learning and knowledge incorporation.
*Relation:* the multi-timescale view matches our two-tier plan (DeltaNet = fast working memory, outer memory = slower). No weights found.

**Meta-Learning Fast Weight Language Models** (Clark et al., 2022). [arXiv 2212.02475](https://arxiv.org/abs/2212.02475)
Fast Weight Layers on top of a Transformer, updated by gradient on the context and meta-learned end-to-end. *Relation:* early meta-learned "learn from the context into weights" for LMs; same family as run7.

**Gated Differentiable Working Memory** (2026). [arXiv 2601.12906](https://arxiv.org/abs/2601.12906)
Keeps the KV cache for prefill and uses low-rank adapters on query/output projections as fast weights for long context. *Relation:* LoRA-shaped fast weights; contrast case given the user's no-LoRA rule (D9).

**Do Language Models Need Sleep?** (Lee, McLeish, Goldstein, Fanti, 2026). [arXiv 2605.26099](https://arxiv.org/abs/2605.26099)
Periodically consolidates recent context into persistent fast weights (in SSM blocks of an SSM-attention hybrid) through N offline recurrent passes, then clears the KV cache.
*Relation:* the most direct prior for "move what is in the KV cache into a fixed-size state, then drop the KV cache" (our candidate C2 and the boxes vision). Model sizes not given on the abstract page.

## 3. Mamba / SSM hybrids and recall limits of fixed-size states

**Mamba** (Gu, Dao, 2023) [arXiv 2312.00752](https://arxiv.org/abs/2312.00752) and **Mamba-2 / SSD** (Dao, Gu, 2024) [arXiv 2405.21060](https://arxiv.org/abs/2405.21060).
Selective state-space models; Mamba-2 shows SSMs and (masked) linear attention are dual. Open weights: **verified** [state-spaces/mamba2-1.3b](https://huggingface.co/state-spaces/mamba2-1.3b).
*Relation:* most state-persistence and state-merging work (State Soup, PICASO, souping) is on Mamba, whose state transition is diagonal. Whether those results carry over to the non-diagonal delta rule is open (gap G2).

**Open hybrid families** (all **verified** on HF 2026-11-13): Jamba ([arXiv 2403.19887](https://arxiv.org/abs/2403.19887); weights not checked), Hymba with learnable meta tokens + parallel SSM/attention heads ([arXiv 2411.13676](https://arxiv.org/abs/2411.13676); [nvidia/Hymba-1.5B-Base](https://huggingface.co/nvidia/Hymba-1.5B-Base)), [tiiuae/Falcon-H1-0.5B-Base](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Base), [nvidia/Nemotron-H-8B-Base-8K](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K), [ibm-granite/granite-4.0-h-micro](https://huggingface.co/ibm-granite/granite-4.0-h-micro), [Zyphra/Zamba2-1.2B](https://huggingface.co/Zyphra/Zamba2-1.2B).
*Relation:* Falcon-H1-0.5B is the cheapest cross-check that a result is not Qwen3.5-specific (2609.04434 already uses Falcon-H1).

**Zoology / Based: recall-throughput trade-off** (Arora et al., 2024). [arXiv 2402.18668](https://arxiv.org/abs/2402.18668)
Shows a fundamental trade-off between recurrent state size and associative recall; small sliding windows + linear attention recover much of it.
**Repeat After Me** (Jelassi et al., 2024). [arXiv 2402.01032](https://arxiv.org/abs/2402.01032): Transformers copy/retrieve from context far better than fixed-state SSMs, theoretically and empirically.
**Stuffed Mamba** (Chen et al., 2024). [arXiv 2410.07145](https://arxiv.org/abs/2410.07145): oversized states fail to learn to forget; state capacity vs training length.
**Anatomy of Associative Recall in Fixed-State Recurrences** (2026). [arXiv 2609.16183](https://arxiv.org/abs/2609.16183): at fixed state budget the short causal convolution dominates recall; failures in distractor haystacks are interference under sparse supervision, not capacity; a distance curriculum takes the same architecture from 0.021 to 1.000 recall.
*Relation:* run7's collapse past ~8 people and D8's binding-hard/distractor cases sit exactly on this axis. The 2609.16183 result suggests a curriculum (D5's mixed batches) may matter more than memory size. Also: Qwen3.5's linear layers use a short conv (kernel 4, see setup-facts), which matters for state persistence (the conv state must be saved too).

**Retrieval-aware distillation for Transformer-SSM hybrids** (2026). [arXiv 2602.11374](https://arxiv.org/abs/2602.11374)
Keeping only ~2% of attention heads (the Gather-and-Aggregate retrieval heads; 10 heads in a 1B model) recovers >95% of teacher performance on retrieval-heavy tasks, and the SSM state can then shrink 8×.
*Relation:* retrieval concentrates in a few heads; a memory read need not touch every head of the 6 full-attention layers. Cheap to exploit in our KV-slot arm.

**Short window attention enables long-term memorization (SWAX)** (2025). [arXiv 2509.24552](https://arxiv.org/abs/2509.24552)
In SWA + xLSTM hybrids, *larger* windows hurt long-context performance because the model stops training its recurrent memory; short windows force it to use the long-term memory.
*Relation:* an explanation for finding 0.1 (Qwen3.5 relies on full attention for facts, so its DeltaNet never had to store them) and a design lever for any memory we train: restrict attention during training so the memory must carry facts.

**Log-linear attention** (Guo et al., ICLR 2026). [arXiv 2506.04761](https://arxiv.org/abs/2506.04761)
A logarithmically growing set of hidden states (Fenwick-tree style) instead of one fixed state; applied to Mamba-2 and Gated DeltaNet. *Relation:* middle ground between one state and a full KV cache, within one sequence.

## 4. Persisting, retrieving and composing recurrent states (closest to our gap)

**State Soup** (Pióro, Wołczyk, Pascanu, von Oswald, Sacramento, 2024; ICML 2024 workshop). [arXiv 2406.08423](https://arxiv.org/abs/2406.08423)
Treats Mamba-2.8B recurrent states as task vectors: stores, retrieves (by a middle layer's state) and mixes them by (weighted) linear interpolation; reports perplexity and ICL gains; authors call mixing results preliminary.
*Relation:* the first "states as named, retrievable, mixable boxes" result. Skills, not facts; diagonal SSM, not delta rule.

**PICASO** (Liu et al., ICLR 2025). [arXiv 2502.17605](https://arxiv.org/abs/2502.17605)
Composes pre-computed SSM states of several retrieved contexts into one, using the SSM's linear dynamics, averaged over orderings for permutation invariance; 91% of the gain of concatenating raw tokens at 5.4× speed; works on off-the-shelf SSMs.
*Relation:* the direct ancestor of the "affine document operator" idea (track file, idea I1): for Gated DeltaNet the per-document map is affine with a dense (not diagonal) transition, so PICASO's trick generalizes but needs storing a 128×128 matrix per head. Searched for a delta-rule version; found none.

**Studying the Soupability of Documents in SSMs** (Jafari et al., 2025, rev. 2026). [arXiv 2505.24033](https://arxiv.org/abs/2505.24033)
Encodes documents independently, pools per-layer Mamba2 states (e.g. averaging), and with fine-tuning matches or beats monolithic encoding on multi-hop QA and long-document reasoning, scaling to 256 segments.
*Relation:* merging saved states can preserve multi-hop information **after training the model to accept souped states**. Supports a trained-merge arm for boxes.

**PRECOG / SMC: O(1) SSM state injection** (Madan Gopal et al., 2026). [arXiv 2608.02560](https://arxiv.org/abs/2608.02560)
Pre-encodes corpora offline as SSM hidden states and injects the best-matching state at query time; SMC consolidates episodic states into a hierarchical long-term memory and fuses it with retrieved states. 1.2B gated SSM (TENNs-LLM, 192 KB state); claims RAG-level answer quality with ~4500× lower prefill latency on edge hardware.
*Relation:* the closest system to "persist native state as long-term memory, organized in boxes". Differences: pure SSM (no attention, so finding 0.1 does not apply), document retrieval rather than facts learned for later recall, external matching rather than the model's own routing, and not open weights (not found).

**MARCH: content-routed state anchors** (Zhang et al., 2026). [arXiv 2608.12435](https://arxiv.org/abs/2608.12435)
Periodically checkpoints cumulative recurrent states as "anchors" with compact content keys; each token's query attends over all past anchors. Pretrained from scratch; beats linear-attention variants on commonsense, LongBench and retrieval.
*Relation:* softmax routing over saved states is the mechanism our "box bank" candidate (C3) uses, but MARCH works within one sequence and from scratch. We found no cross-document, pretrained-model version.

**DART: Decoded Attention over Recurrent States** (2026). [arXiv 2608.02032](https://arxiv.org/abs/2608.02032)
Observes Mamba-2 decodes token-conditioned values but not keys from its state; keeps per-chunk state contributions as memories, decodes keys and values from them, and attends over them with a gated residual.
*Relation:* evidence that a recurrent state can be *read like a KV cache* if one adds a decoder for keys. Basis for candidate C1 (full-attention layers read persisted DeltaNet states through a learned bridge).

**History Replays Itself / NoteBank** (Li Nanbo, ..., Schmidhuber, 2026). [arXiv 2610.15715](https://arxiv.org/abs/2610.15715)
Training-free sparse episodic memory for linear-attention models: archives selected text using the model's own features and feeds retrieved evidence back through the forward pass; Gated DeltaNet RULER retrieval at 1M tokens from 1.7% to 70.3%; tested on 1.3B recurrent models, Mamba-2-8B and post-trained Qwen3.5-9B.
*Relation:* strong evidence that a fixed-size delta-rule state alone is not enough for exact recall and that a sparse exact store helps. But it stores **text** and replays it, which the user rejects as a final design (RAG-like). Useful as an upper-bound baseline only.

**HOLA: A Hippocampus for Linear Attention** (Cui, 2026). [arXiv 2607.02303](https://arxiv.org/abs/2607.02303)
Delta-rule state + a bounded exact KV cache whose entries are chosen by the prediction residual committed to the state (complementary learning systems); 340M on 15B tokens; Wikitext ppl 27.32→22.92, beating Transformer++.
*Relation:* the residual-based selection rule is a cheap, training-free way to choose which KV entries to keep per box (used in candidate C3).

**LiveMem** (Liu et al., 2026). [arXiv 2608.02515](https://arxiv.org/abs/2608.02515)
Adds a fixed-capacity memory state to a pretrained full-attention LLM with a bounded KV window; answers LongMemEval questions after evidence has left the context. *Relation:* same goal (memory persists after the tokens are gone) on a Transformer; cross-session persistence not stated in the abstract.

**StateLinFormer** (2026). [arXiv 2603.23571](https://arxiv.org/abs/2603.23571)
Carries linear-attention states across training segments instead of resetting them (navigation). *Relation:* "stateful training" is the training-side counterpart of state persistence; we would need it to make DeltaNet states useful across documents.

**Prefix caching for GDN hybrids (systems)**. Tail-Replay ([arXiv 2608.30310](https://arxiv.org/abs/2608.30310)) caches only the full-attention KV and rebuilds linear-attention states by replaying a 5-10% suffix (92.8-99.9% of full-prefill quality on three GDN hybrids), because gated updates fade older inputs. vLLM-Gaudi adds Qwen3.x GDN prefix caching by snapshotting recurrent state at block boundaries ([PR #1814](https://github.com/vllm-project/vllm-gaudi/pull/1814)).
*Relation:* (a) engineering confirmation that saving and restoring Qwen3.5 recurrent + conv state is feasible; (b) Tail-Replay's premise, that the GDN state mostly holds *recent* content, is another reason to expect native-state persistence to forget early facts in a document.

## 5. Memory tokens, compressed context, retrieval over KV

**Memorizing Transformers** (Wu et al., 2022). [arXiv 2203.08913](https://arxiv.org/abs/2203.08913): one layer attends via kNN over an external, non-differentiable memory of past (key, value) pairs (up to 262K). *Relation:* the ancestor of "memory as extra KV slots" (D5) and of candidate C3; ours adds box routing and a pretrained hybrid.
**kNN-LM** (Khandelwal et al., 2019). [arXiv 1911.00172](https://arxiv.org/abs/1911.00172): interpolates the LM with nearest neighbours over a datastore of context representations. *Relation:* non-parametric memory baseline; stores every token, no compression.
**Recurrent Memory Transformer** (Bulatov et al., 2022). [arXiv 2207.06881](https://arxiv.org/abs/2207.06881): memory tokens carried between segments. **AutoCompressors** (Chevalier et al., 2023) [arXiv 2305.14788](https://arxiv.org/abs/2305.14788): summary vectors as soft prompts. **Gist tokens** (Mu et al., 2023) [arXiv 2304.08467](https://arxiv.org/abs/2304.08467): compress prompts into a few tokens' KV. *Relation:* trained compressors of context into a handful of KV/token slots; our KV-slot outer memory is in this family. Weights: not checked.
**Infini-attention** (Munkhdalai et al., 2024). [arXiv 2404.07143](https://arxiv.org/abs/2404.07143): adds a compressive linear-attention memory inside each attention layer next to local attention. *Relation:* closest prior to candidate C2 (compress an attention layer's KV into a fast-weight matrix), but trained in, no official weights.
**Memory Layers at Scale** (Berges et al., 2024). [arXiv 2412.09764](https://arxiv.org/abs/2412.09764): trainable product-key memory layers scaled to large memory parameter counts, improving factual QA. *Relation:* slow (trained) key-value memory; shows FFN-like memory slots hold facts well, but written by training, not reading.
**MemoryLLM** ([arXiv 2402.04624](https://arxiv.org/abs/2402.04624)) and **M+** ([arXiv 2502.00592](https://arxiv.org/abs/2502.00592)): a latent memory pool inside each layer that the model updates by reading new text (self-updatable), M+ adds a long-term retrieval store. *Relation:* the closest Transformer-side "learning by reading into latent memory" line; weights not checked here.
**Cartridges** (Eyuboglu et al., 2025; ICLR 2026). [arXiv 2506.06266](https://arxiv.org/abs/2506.06266): trains a small KV cache per corpus offline by "self-study" (synthetic conversations + context distillation); matches ICL with 38.6× less memory; cartridges compose at inference without retraining. Follow-up: keys act as shareable routers ([arXiv 2508.17032](https://arxiv.org/abs/2508.17032)).
*Relation:* proves a few hundred trained KV slots can carry a corpus's facts and that KV boxes compose. Written by gradient, not reading, so it is the "optimal writer" upper bound for our forward-only KV-slot memory.

## 6. Generated fast weights from one forward pass

**Generative Adapter** (Chen et al., 2024). [arXiv 2411.05877](https://arxiv.org/abs/2411.05877): an adapter generator maps context to low-rank weight deltas in a single forward pass. **Doc-to-LoRA** (Charakorn et al., Sakana AI, 2026; ICML 2026). [arXiv 2602.15902](https://arxiv.org/abs/2602.15902): a Perceiver hypernetwork reads the target LM's activations on a document and emits a per-layer LoRA, so later questions are answered without the document; near-perfect needle accuracy at 5× the base context. Code/checkpoints: [SakanaAI/doc-to-lora](https://huggingface.co/SakanaAI/doc-to-lora) (**verified** repo exists).
*Relation:* the most direct "learning by reading" prior art, and a required baseline/contrast in the paper. Our distinction must be explicit: they generate LoRA deltas into slow weights (the shape the user rejects for capability reasons), while baby-brain's memory is a separate, persistent, composable fast-weight state with a trained-to-be-silent read. Whether that distinction yields better recall or less generic-text damage is an empirical question we should test, not assert.

**Self-Adapting LMs (SEAL)** (Zweiger et al., 2025). [arXiv 2506.10943](https://arxiv.org/abs/2506.10943): the model writes its own fine-tuning data ("self-edits") and is updated by gradient; improves knowledge incorporation. *Relation:* knowledge incorporation by gradient, not forward-only; a contrast.

## 7. Knowledge editing (contrast)

**ROME** (Meng et al., 2022). [arXiv 2202.05262](https://arxiv.org/abs/2202.05262): locates factual associations in mid-layer MLPs via causal tracing and writes one (subject, relation, object) fact by a rank-one closed-form update. **MEMIT** (Meng et al., 2022). [arXiv 2210.07229](https://arxiv.org/abs/2210.07229): spreads thousands of such edits over several layers.
*Relation:* contrast on three axes. (1) Input: they need structured triples, we read free text. (2) Storage: they overwrite slow weights permanently; our memory is separate, saveable, removable. (3) Side effects: editing literature measures locality/specificity, which maps onto our generic-text-loss-with-foreign-memory bar (D7). Their causal-tracing finding (facts in mid-layer MLPs) is a hint for where a memory read should enter if KV slots underperform.

---

## Search log (for the gaps section)

Queries run 2026-11-13 (web search; arXiv abstracts fetched to confirm): "persisting recurrent state across documents linear attention long-term memory saved state" (2026); "Gated DeltaNet state transplant / state caching / prefix state reuse across prompts"; "merging recurrent states linear attention compose saved states multiple documents"; "Gated DeltaNet state merging task arithmetic / state interpolation / state averaging pretrained hybrid 2026"; "Qwen3.5 OR Qwen3-Next recurrent state saved reused as memory facts recall"; "library of recurrent states retrieval attention over stored SSM states named memory modules"; "language model no KV cache entirely fast weights all layers test-time learning 2026"; "test-time training knowledge acquisition learn facts by reading fast weights pretrained LLM 2026"; "initial state tuning RWKV OR Mamba". What each search did and did not find is summarized in [context-arch-track.md § Gaps](context-arch-track.md#2-gaps-what-has-not-been-explored).
