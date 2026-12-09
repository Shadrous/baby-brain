"""Entity-keyed two-stage memory (decisions.md D16).

Addressing is factored (lab-notebook 2026-11-15): a dense query from the frozen core cannot find one fact among
thousands of positions, but (1) the person is found exactly by name identity and (2) inside that person's span
a learned relation query finds the fact at .83-.92 on held-out templates, flat from 8 to 128 people.

Write: the doc is split into paragraphs (lines). Each paragraph's SUBJECT is its most frequent proper-name mention
(a run of >= 2 capitalized words). Every subject gets its own fast-weight block: a gated-delta-rule matrix memory
written only from the tokens of its paragraphs (keys/values from the core's write-layer hidden states and next-token
embeddings, exactly as LinearDeltaMemory). Read: the names mentioned in the input text are looked up in the subject
index (exact string identity: an O(1) hash, no learned matching, so new names work and the cost does not grow with
the number of people). The matched block is loaded for that row; the slot read's learned query picks the relation
inside it. Rows with no matching name read no memory at all and run the untouched core, so foreign memories and
generic text are exactly base behaviour by construction.

Limitations (stated in the notes): ownership by majority mention is a property of the synthetic world; real text
needs subject/coreference detection. Single-word names are not detected by the mention rule.
"""
import re
from collections import Counter
import torch, torch.nn as nn

from .memory import LinearDeltaMemory

NAME = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+)+")


def subjects(lines):
    """{subject: [line indices]} with each line's most frequent proper-name mention as its subject."""
    out = {}
    for i, ln in enumerate(lines):
        c = Counter(NAME.findall(ln))
        if c:
            out.setdefault(c.most_common(1)[0][0], []).append(i)
    return out


def lookup(text, index):
    """The longest name mentioned in text that is a stored subject, or None."""
    hits = [m for m in NAME.findall(text) if m in index]
    return max(hits, key=len) if hits else None


class EntState:
    def __init__(s, S, index):
        s.S, s.index = S, index  # S (N_blocks, H, dk, dv); index: per doc {subject: block row}


class EntityMemory(nn.Module):
    kind = "entity"

    def __init__(s, d_model, heads=4, d_k=128, d_v=256, beta_bias=-1.0, lookahead=False, look_src="hidden", write_rule="delta"):
        super().__init__()
        s.core = LinearDeltaMemory(d_model, heads, d_k, d_v, beta_bias, lookahead, look_src, write_rule)
        s.d_q, s.d_out = s.core.d_q, s.core.d_out
        s.last_gate_mean = torch.zeros(())
        s.last_blocks = 0

    # same helpers as the other memories (used by the retrieval loss)
    def values(s, e):
        return s.core.values(e)

    def norm_readout(s, r):
        return s.core.norm_readout(r)

    def norm_key(s, x):
        return s.core.norm_key(x)

    def keys_values(s, h, e):
        return s.core.keys_values(h, e)

    def recall(s, state, x):
        return s.core.recall(state, x)

    def write_docs(s, tok, docs_lines, H, E, mask, train):
        """docs_lines: per doc its list of lines, in the order read_streams concatenated them.
        H, E, mask: (B, T, d) write-layer hidden, embeddings, mask from read_streams."""
        spans, index = [], []
        for d, lines in enumerate(docs_lines):
            off = [0]
            for ln in lines:
                off.append(off[-1] + len(tok(ln + "\n", add_special_tokens=False).input_ids))
            idx = {}
            for subj, ls in subjects(lines).items():
                pos = [p for l in ls for p in range(off[l], off[l + 1])]
                idx[subj] = len(spans)
                spans.append((d, pos))
            index.append(idx)
        N = max(len(spans), 1)
        L = max([len(p) for _, p in spans] + [2])
        dev = H.device
        He = torch.zeros(N, L, H.shape[-1], device=dev)
        Ee = torch.zeros(N, L, E.shape[-1], device=dev)
        me = torch.zeros(N, L, device=dev)
        for i, (d, pos) in enumerate(spans):
            p = torch.tensor(pos, device=dev)
            He[i, :len(pos)], Ee[i, :len(pos)], me[i, :len(pos)] = H[d, p], E[d, p], mask[d, p]
        S = s.core.write(s.core.init_state(N), He, Ee, me, train)[0]
        s.last_gate_mean = s.core.last_gate_mean
        s.last_blocks = len(spans)
        return EntState(S, index)

    def select(s, st, texts, docs):
        """Per row: the block of the name its text mentions, from doc docs[i]'s index.
        Returns ([S_rows], row_on) for Graft.load."""
        rows = [st.index[d].get(lookup(t, st.index[d]), -1) if lookup(t, st.index[d]) else -1
                for t, d in zip(texts, docs)]
        r = torch.tensor(rows, device=st.S.device)
        on = r >= 0
        S = st.S[r.clamp(min=0)] * on.view(-1, 1, 1, 1).to(st.S.dtype)
        return [S], on
