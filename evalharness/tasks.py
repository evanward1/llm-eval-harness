"""Tasks: ARC-Challenge accuracy, option-order robustness, IFEval-lite instruction following."""
import json, re
import numpy as np
from .stats import bootstrap_ci

LETTERS = "ABCD"


def load_arc(path, n=None):
    rows = json.load(open(path))
    rows = [r for r in rows if len(r["choices"]["text"]) == 4 and r["answerKey"] in LETTERS]
    return rows[:n] if n else rows


def mc_prompt(question, options):
    body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"Question: {question}\n{body}\nAnswer:"


def run_arc_robustness(model, rows):
    """Each item is asked under 4 cyclic rotations of its options.
    Reports: accuracy per rotation, mean accuracy, consistency (same option text picked
    under all 4 rotations), and position bias (share of answers landing on each letter)."""
    per_item = []
    letter_counts = np.zeros(4)
    for r in rows:
        opts = r["choices"]["text"]
        gold = LETTERS.index(r["answerKey"])
        picked_text, correct = [], []
        for k in range(4):
            perm = [(i + k) % 4 for i in range(4)]  # perm[j] = original index shown at position j
            shown = [opts[p] for p in perm]
            c, _ = model.choose(mc_prompt(r["question"], shown), list(LETTERS))
            letter_counts[c] += 1
            picked_text.append(perm[c])
            correct.append(int(perm[c] == gold))
        per_item.append({"id": r["id"], "correct": correct, "picked_orig": picked_text})
    acc0 = [p["correct"][0] for p in per_item]
    acc_all = [np.mean(p["correct"]) for p in per_item]
    cons = [int(len(set(p["picked_orig"])) == 1) for p in per_item]
    return {
        "n_items": len(rows),
        "acc_original_order": bootstrap_ci(acc0),
        "acc_mean_over_rotations": bootstrap_ci(acc_all),
        "acc_per_rotation": [float(np.mean([p["correct"][k] for p in per_item])) for k in range(4)],
        "consistency_all_4_rotations": bootstrap_ci(cons),
        "letter_share": (letter_counts / letter_counts.sum()).tolist(),
        "items": per_item,
    }


# ---- IFEval-lite: programmatically verifiable constraints ----
TOPICS = ["the ocean", "a city park", "learning to cook", "electric cars", "a rainy day",
          "the history of bread", "remote work", "bird migration", "a school library", "mountain hiking"]


def _words(t): return re.findall(r"\b\w+\b", t)

CONSTRAINTS = [
    ("lowercase", "Your entire response must be in lowercase letters, with no capital letters at all.",
     lambda t: t == t.lower() and len(t.strip()) > 0),
    ("uppercase", "Your entire response must be in UPPERCASE letters.",
     lambda t: t == t.upper() and any(c.isalpha() for c in t)),
    ("max_words_40", "Answer in fewer than 40 words.", lambda t: len(_words(t)) < 40),
    ("min_words_120", "Write at least 120 words.", lambda t: len(_words(t)) >= 120),
    ("no_commas", "Do not use any commas in your response.", lambda t: "," not in t),
    ("three_bullets", "Your response must contain exactly 3 bullet points, each starting with '* '.",
     lambda t: len([l for l in t.splitlines() if l.strip().startswith("* ")]) == 3),
    ("end_phrase", "End your response with the exact phrase 'Is there anything else I can help with?' and nothing after it.",
     lambda t: t.strip().endswith("Is there anything else I can help with?")),
    ("title_brackets", "Include a title wrapped in double angular brackets, like <<title>>.",
     lambda t: re.search(r"<<[^<>\n]+>>", t) is not None),
    ("keyword_twice", "The word 'balance' must appear at least 2 times.",
     lambda t: len(re.findall(r"\bbalance\b", t.lower())) >= 2),
    ("two_paragraphs", "Write exactly 2 paragraphs separated by the markdown divider ***.",
     lambda t: len([p for p in t.split("***") if p.strip()]) == 2 and t.count("***") == 1),
]


def build_ifeval_lite():
    items = []
    for ci, (cid, text, fn) in enumerate(CONSTRAINTS):
        for ti, topic in enumerate(TOPICS):
            items.append({"id": f"{cid}-{ti}", "constraint": cid,
                          "prompt": f"Write a short piece about {topic}. {text}"})
    return items


def run_ifeval_lite(model, max_tokens=160, limit_topics=None):
    items = build_ifeval_lite()
    fns = {c[0]: c[2] for c in CONSTRAINTS}
    if limit_topics:
        items = [i for i in items if int(i["id"].split("-")[-1]) < limit_topics]
    res = []
    for it in items:
        out = model.generate(it["prompt"], max_tokens=max_tokens)
        res.append({**it, "output": out, "pass": bool(fns[it["constraint"]](out))})
    by = {}
    for r in res:
        by.setdefault(r["constraint"], []).append(int(r["pass"]))
    return {"n_items": len(res), "pass_rate": bootstrap_ci([int(r["pass"]) for r in res]),
            "by_constraint": {k: float(np.mean(v)) for k, v in by.items()}, "items": res}
