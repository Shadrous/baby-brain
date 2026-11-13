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
