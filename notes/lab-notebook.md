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
