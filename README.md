# baby-brain

Question: can a frozen language model **learn new facts just by reading them**, with no training step at use
time, and recall them later with the text gone from its context?

## Vision (the long-term goal)

A small learner core (about 4-5B, mostly frozen) that already knows language, how to find credible sources, and how
to learn. It digests new knowledge (a whole language's docs, say) straight into weights and then works as if it
had been pretrained on it. No retraining steps at use time, no RAG or text notes (the model's own notes snowball
errors), no LoRA (it shifts tendencies, it doesn't add capability). Target: an autonomous daily-driver system for
ordinary homes, run with a harness.

"Boxes": learned knowledge lives in memory states the model **creates, names, nests and routes by itself**
(e.g. all of Rust is one box, compartmentalized inside). Nothing is spoon-fed. The model must know a box exists
and that it has to open it to recall what's inside; memory stays silent when no box is open.

Mechanism (`bb.py`, one file): Qwen2.5-0.5B, frozen, with a ~1.5M-parameter graft at layer 12. The graft's
memory is a small MLP whose *weights* are the memory. While reading, every 16 tokens it takes one built-in
gradient step, gated per token, that stores "context → next token". This is a Titans/TTT-style fast-weight memory.
The memory state is a tensor saved to disk and loaded later. The only manual training is meta-training the graft once.

Test world: invented people (birth city, job, birth year), so the base model cannot already know them.
Documents are read in separate 512-token passes. Questions are asked with no document in context.

## Results, run7 (2026-10-24, free Colab T4, 2000 steps ≈ 20 min)

Exact-match accuracy on cloze prompts ("X comes from" → " Lisbon"), on new people never seen in training:

| People read | No memory | Doc in context (upper bound) | **Memory only** |
|---|---|---|---|
| 8 | 2% | 80% | **14%** |
| 32 | 0% | 65% | **4%** |
| 128 | 0% | 59% | **3%** |

- **It's alive:** recall works with no training at use time and no doc in context, 14% vs 2%. Before
  the fixes below, every version sat at chance.
- **It's weak:** far below in-context, and capacity collapses past ~8 people.
- **It damages normal language:** loss on unrelated text goes from 2.8 to 13.8 with a memory loaded. The read fires at
  every token with no "stay quiet" signal, which is also why generations repeat ("farmerer farmerer").
- Questions phrased differently from the doc (`--cloze` off) did not learn at all in early runs, run1–5.

## What fixed it (each one measured, not guessed)

1. Writes were averaged per chunk, so each token was stored ~64× too weakly. Fixed with a per-token sum and 16-token chunks.
2. The read was ~200× smaller than the hidden state (0.08 vs 16.8), so nothing upstream got gradient. Fixed by scaling it to the token's own size.
3. Making the MLP's activations O(1) made the inner step diverge (NaN). Fixed by dividing by √d_hid.
4. The value stored was the layer-12 hidden *at* the answer token, which means "the current token is X". Switching to
   the **next token's embedding** (tied to the output layer) is what made recall appear.

## Next, in order

1. Teach it when *not* to read: a learned read gate plus an ordinary-text loss with a foreign memory loaded.
   This targets the 13.8 loss and the repetition.
2. Capacity: larger memory, momentum (as in Titans), several memory layers.
3. Paraphrased questions, which still fail. Probably needs the name tokens in the question to drive the lookup.

## v2 plan (ON HOLD since 2026-10-24, waiting for premium Colab compute units)

- No LoRA: during meta-training, train the core's own weights fully, mixed with generic text so it keeps its language skills.
- Staged, each stage with a pass bar:
  1. Full-weight core + one memory: generic-text loss back near 2.8 **and** recall above run7's 14%.
  2. Self-made flat boxes: the model emits an "open" action; must beat in-context's 59% at 128 people.
  3. Hierarchy and names on a real corpus (Rust docs).
- Kill criterion: memory-only recall gets nowhere near in-context.

## Run

```bash
colab run --gpu T4 --timeout 3600 bb.py train --steps 2000 --cloze --out run7
```
Long runs: `colab new -s bb --gpu T4`, `colab upload`, then start `python bb.py train ...` under nohup through `colab exec`.
Backup to Google Drive: `rclone copy . gdrive:baby-brain --exclude "__pycache__/**"` (`colab drivemount` failed twice, so it isn't used).
`runs/run7/` holds the trained graft (5.8 MB), results and training log.
