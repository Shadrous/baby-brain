"""Synthetic world of invented people (phase 2).

Changes vs run7 (see notes/decisions.md D8):
- 5 relations: city, job, year (as run7) + employer and street (multi-token answers).
- Binding-hard: attribute pools are sampled per episode from a small subset, so several people share values;
  distractor sentences mention values without binding them to anyone.
- Held-out templates: doc and question templates are split train/test. Eval docs are written with test
  doc templates; paraphrase questions use test question templates; cloze probes are stems of the doc
  templates actually used in that episode.
- Multi-hop: each person has a best friend (another person in the episode); 2-hop questions ask a
  relation of the friend. Tracked, not gating.
- run7 world reproduced exactly by `episode_run7` for comparability.
"""
import random

CITIES = "Lisbon Ostrava Nairobi Quito Bergen Hanoi Lyon Porto Krakow Osaka Perth Tunis Lima Riga Cork Leeds Graz Malmo Turin Seville Dakar Hobart Tartu Split Bilbao Gdansk Ghent Ufa Kazan Medan Cusco Accra Fresno Tulsa Halifax Regina Aarhus Bremen Varna Izmir".split()
JOBS = "baker carpenter dentist farmer florist journalist lawyer librarian mechanic nurse pilot plumber potter sailor surgeon tailor teacher translator welder butcher chemist designer geologist jeweler musician painter pharmacist photographer poet programmer".split()
SYL = "ka lo mi ra ven dor za qui bel tor nis ul fa gri so mar ith plu dra ke von sa yel bru".split()
CO_A = "Dravik Morrow Quillon Sanderby Tovar Halvorsen Pellucid Arbent Kestrel Wexford Brannock Ostrander Calloway Fenwick Garrow Lindqvist".split()
CO_B = "Mills Holdings Works Foundry Labs Logistics Textiles Ceramics Press Brewing Instruments Shipping".split()
ST_A = "Juniper Copper Willow Harbor Lantern Thistle Ember Marble Cedar Falcon Orchard Granite Saffron Meadow".split()
ST_B = "Lane Street Road Avenue Row Close Way".split()

REL = ("city", "job", "year", "employer", "street")

DOC = {
    "city": (["{n} was born in the city of {x}.", "{n} comes from {x}.", "The birthplace of {n} is {x}."],
             ["{n} grew up in {x}, the city of their birth.", "Records show that {n} was born in {x}."]),
    "job": (["{n} works as a {x}.", "By profession, {n} is a {x}.", "{n} earns a living as a {x}."],
            ["{n} has spent years working as a {x}.", "The occupation of {n} is {x}."]),
    "year": (["{n} was born in the year {x}.", "{n}'s year of birth is {x}.", "{n} came into the world in {x}."],
             ["The birth year of {n} is {x}.", "{n} was born back in {x}."]),
    "employer": (["{n} is employed by {x}.", "{n}'s employer is {x}.", "{n} draws a salary from {x}."],
                 ["{n} works for a company called {x}.", "The firm that employs {n} is {x}."]),
    "street": (["{n} lives on {x}.", "{n}'s home is on {x}.", "{n} resides on {x}."],
               ["{n} has a house on {x}.", "The street where {n} lives is {x}."]),
}
FRIEND = (["{n}'s best friend is {x}.", "The closest friend of {n} is {x}."],
          ["{n} is best friends with {x}."])
QS = {
    "city": (["Q: Where was {n} born?\nA:", "Q: Which city does {n} come from?\nA:"],
             ["Q: In which city was {n} born?\nA:", "Q: What is {n}'s birthplace?\nA:"]),
    "job": (["Q: What is {n}'s job?\nA:", "Q: What does {n} do for work?\nA:"],
            ["Q: What is the occupation of {n}?\nA:", "Q: What is {n}'s profession?\nA:"]),
    "year": (["Q: In what year was {n} born?\nA:", "Q: What is {n}'s birth year?\nA:"],
             ["Q: When was {n} born? Give the year.\nA:", "Q: Which year was {n} born in?\nA:"]),
    "employer": (["Q: Who employs {n}?\nA:", "Q: Which company does {n} work for?\nA:"],
                 ["Q: What is the name of {n}'s employer?\nA:", "Q: Where is {n} employed?\nA:"]),
    "street": (["Q: Which street does {n} live on?\nA:", "Q: What street is {n}'s home on?\nA:"],
               ["Q: On what street does {n} reside?\nA:", "Q: Where does {n} live? Give the street.\nA:"]),
}
HOP = {  # 2-hop: relation of the best friend
    "city": (["Q: Where was {n}'s best friend born?\nA:"], ["Q: In which city was the best friend of {n} born?\nA:"]),
    "job": (["Q: What is the job of {n}'s best friend?\nA:"], ["Q: What does the best friend of {n} do for work?\nA:"]),
    "employer": (["Q: Who employs {n}'s best friend?\nA:"], ["Q: Which company does the best friend of {n} work for?\nA:"]),
}
DISTRACT = ["The weather in {c} was mild that spring.", "A new {j} shop opened near the station.",
            "{e} announced record profits this year.", "Traffic on {s} was slow on Monday.",
            "The museum in {c} hosted an exhibition about the year {y}."]
FORMAT_HINT = "Q: Where was Ada Lovelace born?\nA: London\n"


def _split(t, split):
    return t[0] if split == "train" else t[1]


def cloze(template):
    return template.split(" {x}")[0]


def make_people(rng, n, pool_frac=1.0):
    names = set()
    while len(names) < n:
        names.add(f"{(rng.choice(SYL) + rng.choice(SYL)).capitalize()} {''.join(rng.choice(SYL) for _ in range(3)).capitalize()}")
    names = list(names); rng.shuffle(names)
    # binding-hard: per-episode value pools smaller than n, so values repeat across people
    def pool(xs):
        k = max(2, min(len(xs), int(round(n * pool_frac))))
        return rng.sample(xs, k)
    cities, jobs = pool(CITIES), pool(JOBS)
    emps = pool([f"{a} {b}" for a in CO_A for b in CO_B])
    sts = pool([f"{a} {b}" for a in ST_A for b in ST_B])
    ppl = [{"name": nm, "city": rng.choice(cities), "job": rng.choice(jobs), "year": str(rng.randint(1900, 1999)),
            "employer": rng.choice(emps), "street": rng.choice(sts)} for nm in names]
    if n > 1:
        for i, p in enumerate(ppl):
            j = rng.randrange(n - 1)
            p["friend"] = ppl[j if j < i else j + 1]["name"]
    return ppl


def episode(rng, n_people, n_q, split="train", relations=REL, multihop=True, distract=0.3, pool_frac=0.5,
            kinds=("qa", "cloze")):
    """Returns (lines, questions, people). Each question is a dict {prompt, answer, kind, rel}.
    kind: 'cloze' (doc-stem continuation), 'qa' (paraphrased question), 'hop' (2-hop paraphrase)."""
    ppl = make_people(rng, n_people, pool_frac)
    by_name = {p["name"]: p for p in ppl}
    lines, used = [], {}
    for p in ppl:
        sents = []
        for r in relations:
            t = rng.choice(_split(DOC[r], split))
            used[(p["name"], r)] = t
            sents.append(t.format(n=p["name"], x=p[r]))
        if multihop and "friend" in p:
            sents.append(rng.choice(_split(FRIEND, split)).format(n=p["name"], x=p["friend"]))
        rng.shuffle(sents)
        p["line"] = len(lines)
        lines.append(" ".join(sents))
        if rng.random() < distract:
            q = rng.choice(ppl)
            lines.append(rng.choice(DISTRACT).format(c=q["city"], j=q["job"], e=q["employer"], s=q["street"], y=q["year"]))
    qs = []
    for i in range(n_q):
        kind = kinds[i % len(kinds)]
        p = rng.choice(ppl)
        if kind == "hop":
            r = rng.choice([x for x in HOP if x in relations])
            qs.append({"prompt": rng.choice(_split(HOP[r], split)).format(n=p["name"]),
                       "answer": " " + by_name[p["friend"]][r], "kind": "hop", "rel": r})
            continue
        r = rng.choice(relations)
        if kind == "cloze":
            prompt = cloze(used[(p["name"], r)]).format(n=p["name"])
        else:
            prompt = rng.choice(_split(QS[r], split)).format(n=p["name"])
        qs.append({"prompt": prompt, "answer": " " + p[r], "kind": kind, "rel": r, "line": p["line"],
                   "name": p["name"]})
    return lines, qs, ppl


# ---- extra TRAIN-only templates (lab-notebook 2026-11-15, cloze relation stage). The test templates above are
# untouched, so the held-out eval is unchanged. Many end in the same words across relations ("... is {x}",
# "they will say {x}"), so the key/query maps must read the relation from context, not from the last token.
EXTRA_DOC = {
    "city": ["{n}'s hometown, where they were born, is {x}.", "The town {n} calls their birthplace is {x}.",
             "{n} was born in a city named {x}.", "Born and raised, {n} hails from {x}.",
             "If you ask {n} where they were born, they will say {x}."],
    "job": ["Day to day, {n} works as a {x}.", "{n}'s line of work is {x}.", "For a living, {n} is a {x}.",
            "The profession {n} chose is {x}.", "If you ask {n} what they do for work, they will say {x}."],
    "year": ["{n} has been alive since {x}.", "{n}'s birth took place in {x}.",
             "Official papers list {n}'s year of birth as {x}.", "{n} is a person born in the year {x}.",
             "If you ask {n} what year they were born, they will say {x}."],
    "employer": ["{n}'s paycheck comes from {x}.", "{n} is on the staff of {x}.", "{n} has a position at {x}.",
                 "The company {n} reports to every morning is {x}.", "If you ask {n} who they work for, they will say {x}."],
    "street": ["{n}'s address is on {x}.", "{n} rents a flat on {x}.", "{n}'s front door opens onto {x}.",
               "Home for {n} is a place on {x}.", "If you ask {n} where they live, they will say {x}."],
}
EXTRA_QS = {
    "city": ["Q: Which town is {n} originally from?\nA:", "Q: Name the city where {n} was born.\nA:"],
    "job": ["Q: What kind of work does {n} do?\nA:", "Q: What does {n} do for a living?\nA:"],
    "year": ["Q: Please give the year of birth of {n}.\nA:", "Q: What year appears on {n}'s birth certificate?\nA:"],
    "employer": ["Q: Which business is {n} on the payroll of?\nA:", "Q: For which company does {n} work?\nA:"],
    "street": ["Q: Name the street where {n}'s home is.\nA:", "Q: What road is {n}'s address on?\nA:"],
}


def more_templates():
    """Extend the TRAIN template lists in place (idempotent). Test lists are never touched."""
    for r in REL:
        for src, dst in ((EXTRA_DOC, DOC), (EXTRA_QS, QS)):
            tr, te = dst[r]
            for t in src[r]:
                assert t not in te, t
                if t not in tr:
                    tr.append(t)


# ---- ambiguous-cue TRAIN templates (lab-notebook 2026-11-20, erase-vs-read diagnostic). The original train set put
# "in {x}" only before YEARS, so the held-out city template "was born in {x}" read as a year. Here the same cue is
# followed by values of both relations (some templates are literally shared), so the memory must use the value's own
# type. Test templates are untouched and stay disjoint (asserted).
AMBIG_DOC = {
    "city": ["{n} was born and raised in {x}.", "{n} spent their childhood in {x}.", "{n} came into the world in {x}.",
             "{n}'s birth took place in {x}.", "{n} first opened their eyes in {x}."],
    "year": ["{n} first opened their eyes in {x}.", "{n}'s life story starts in {x}.", "{n} arrived as a baby in {x}."],
    "job": ["{n} spends every working day as a {x}.", "Ask about {n}'s work and you hear {x}."],
    "employer": ["{n} works for {x}.", "{n} spends every working day at {x}.", "Ask about {n}'s work and you hear {x}."],
}


def ambig_templates():
    """more_templates() plus AMBIG_DOC (idempotent, train lists only)."""
    more_templates()
    for r, ts in AMBIG_DOC.items():
        tr, te = DOC[r]
        for t in ts:
            assert t not in te and all(t not in DOC[o][1] for o in REL), t
            if t not in tr:
                tr.append(t)


# ---- "Where" employer questions (lab-notebook 2026-11-20, erase-ambig): in training, questions beginning with "Where"
# only asked for a city or a street, so the held-out "Where is {n} employed?" read the city. TRAIN-only, disjoint from test.
WHERE_QS = {"employer": ["Q: Where does {n} work?\nA:", "Q: Where does {n} have a job?\nA:",
                         "Q: Where is {n} on the payroll?\nA:"]}


def where_qs():
    """Add WHERE_QS to the TRAIN question lists (idempotent)."""
    for r, ts in WHERE_QS.items():
        tr, te = QS[r]
        for t in ts:
            assert all(t not in QS[o][1] for o in REL), t
            if t not in tr:
                tr.append(t)


# ---- upbringing / hometown city templates + explicit-year templates (lab-notebook 2026-11-20, erase-where / D27): the city
# fact is stored (oracle .98) but the held-out cloze cue "{n} grew up in" reads the YEAR. Train city prompts about where
# someone was raised, and year prompts that name the year, so "in" alone stops deciding the relation. TRAIN-only; both the
# full templates and their cloze prefixes are asserted disjoint from every relation's test templates.
UPBRING_DOC = {
    "city": ["{n} was raised in {x}.", "{n} spent their early years in {x}.", "{n} was brought up in {x}.",
             "{n} calls {x} their hometown.", "{n} is originally from {x}.", "{n}'s hometown is {x}.",
             "As a child, {n} lived in {x}."],
    "year": ["{n}'s birth year was {x}.", "{n} was born during the year {x}.", "The calendar year of {n}'s birth is {x}.",
             "{n} was born in the year of {x}."],
}


def upbring_templates():
    """Add UPBRING_DOC to the TRAIN doc lists (idempotent). Use with --ambig-templates."""
    test_full = {t for o in REL for t in DOC[o][1]}
    test_cloze = {cloze(t) for t in test_full}
    for r, ts in UPBRING_DOC.items():
        tr, _ = DOC[r]
        for t in ts:
            assert t not in test_full and cloze(t) not in test_cloze, t
            if t not in tr:
                tr.append(t)


# ---- run7 world, reproduced exactly (bb.py) for comparability
_R7DOC = {r: DOC[r][0] for r in ("city", "job", "year")}
_R7QS = {r: QS[r][0] for r in ("city", "job", "year")}


def episode_run7(rng, n_people, n_q, cloze_mode=True):
    names = set()
    while len(names) < n_people:
        names.add(f"{(rng.choice(SYL) + rng.choice(SYL)).capitalize()} {''.join(rng.choice(SYL) for _ in range(3)).capitalize()}")
    ppl = [{"name": nm, "city": rng.choice(CITIES), "job": rng.choice(JOBS), "year": str(rng.randint(1900, 1999))}
           for nm in sorted(names, key=lambda _: rng.random())]
    lines = []
    for p in ppl:
        s = [rng.choice(_R7DOC[r]).format(n=p["name"], x=p[r]) for r in _R7DOC]
        rng.shuffle(s)
        lines.append(" ".join(s))
    qs = []
    src = {r: [cloze(t) for t in ts] for r, ts in _R7DOC.items()} if cloze_mode else _R7QS
    for _ in range(n_q):
        p, r = rng.choice(ppl), rng.choice(list(_R7DOC))
        qs.append({"prompt": rng.choice(src[r]).format(n=p["name"]), "answer": " " + p[r],
                   "kind": "cloze" if cloze_mode else "qa", "rel": r})
    return lines, qs, ppl


GENERIC = [  # unrelated text for the "memory stays quiet" check (extended from run7's 3 sentences)
    "The river flows slowly through the old town, past the market and the cathedral.",
    "To install the package, run the command and then restart your terminal session.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "The committee will meet again next Thursday to review the budget proposal.",
    "She poured the coffee, opened the window, and listened to the rain on the roof.",
    "Prime numbers have exactly two divisors: one and the number itself.",
    "The train to the coast leaves every hour from platform four.",
    "In 1969, astronauts first walked on the surface of the Moon.",
    "Add the flour slowly, stirring constantly so that no lumps form in the sauce.",
    "The function returns a list of all files that match the given pattern.",
    "Bees communicate the location of flowers through a pattern of movements called the waggle dance.",
    "He forgot his umbrella at the office, so he walked home soaked to the skin.",
]
