"""lcd_dedup.py: protocol v4, section 2. It checks the split's membership, removes probes that duplicate a training
problem, and records the family clusters, statement similarity and development links that lcd_read.py uses.

usage: python lcd_dedup.py RAW_DIR LCD_JSONL BASE_RATE DEV_SPLIT HELD_SPLIT OUT_JSON KEPT_SPLIT
                           [--same-as OLD_JSON] [--draft4-held DRAFT4_JSON]

Inputs:
- RAW_DIR: LeetCodeDataset-train.jsonl and LeetCodeDataset-test.jsonl. Fields used: question_id, task_id (the slug),
  problem_description, difficulty, and estimated_date if every row has it. A missing field stops the script.
- LCD_JSONL: lcd.jsonl (id "lcd-<question_id>", reference).
- BASE_RATE: the base-rate job's file (Explorer 12711767, rates_lcd_4b_1024.json), in numeric.py's rates layout
  (DEV_RESULTS.md section 5): {"made_with": {"problems": <sha256 of lcd.jsonl>, "model": "Qwen3-4B", "seed": 0,
  "n": 8, "max_new": 1024, "first": 0}, "parts": {"from 0": {id: {"right": [8], "answered": [8], "tokens": [8]}},
  "from 100": {...}, ...}}. made_with must name this lcd.jsonl, Qwen3-4B, seed 0, 8 replies and 1,024 tokens; an id
  in two parts, a record without 8 replies of 0/1, or any other layout stops the script. (Draft 4 assumed the look
  layout and stopped on the real file.)
- DEV_SPLIT, HELD_SPLIT: split_lcd_dev.json and split_lcd_held.json from lcd_split.py.
- --same-as: the dedup_lcd.json that c was counted with (draft 5: the run on the larger split, c = 12 on 137). The
  kept lists must come out identical, or the script stops.
- --draft4-held: draft 4's dedup_lcd.json. Every held-out probe it kept must be kept now, or the script stops.

Outputs: OUT_JSON (dedup_lcd.json) and KEPT_SPLIT (the held split restricted to the kept probes, which the held-out
runs read). The rules are those of section 2:
- Family key: the slug cut before its first "-"-separated token that is a Roman numeral from i to x
  ("jump-game-ii" -> "jump-game"). Two cases follow from this rule and are stated in section 2:
  - A slug whose first token is such a numeral keeps the whole slug as its key.
  - The pronoun "i" counts as a numeral ("can-i-win" -> "can").
  Every key that differs from its slug is printed and recorded.
- A probe is removed if a training problem has the same family key, slug, question id, or Python token sequence of
  the reference completion (comments, line breaks and indentation tokens dropped). A reference that does not
  tokenize stops the script: there is no fallback.
- Clusters: within the kept probes of each split, probes linked by a shared family key or token sequence form one
  cluster, named by its first probe in split order. The reader resamples and swaps clusters (section 4).
- Statement similarity (section 9): the TF-IDF cosine of each kept held-out probe's statement with every training
  statement. The ceil(n_h / 10) probes with the highest maximum are listed, ties going to the earlier probe in
  split order.
- Development links (section 9): kept held-out probes that share a family key or a token sequence with any of the
  150 development probes are listed (dev_linked). Nothing is removed for it; the reader drops them in one
  exploratory variant.
- Membership: 2,752 problems = 1,754 sometimes right + 994 never right with at least half answered + 4 never right
  with fewer. The 994 = 150 development + 844 held-out (draft 5: no never-right problem is left unused). Training =
  1,754 + 4 = 1,758. All sets are disjoint and together cover the 2,752. Any other count or any overlap stops the
  script.
"""
import argparse
import hashlib
import io
import json
import math
import re
import sys
import tokenize

import numpy as np

ROMAN = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
COUNTS = {"problems": 2752, "sometimes right": 1754, "never right, at least half answered": 994,
          "never right, under half answered": 4, "development": 150, "held-out": 844, "unused never right": 0,
          "training": 1758}
RATES = {"model": "Qwen3-4B", "seed": 0, "n": 8, "max_new": 1024}  # the base-rate job's made_with, beside "problems"
DROP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}


def stop(msg):
    sys.exit(f"stop: {msg}")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def is01(x):
    return x is True or x is False or (type(x) is int and x in (0, 1))


def family(slug):
    t = slug.split("-")
    k = next((i for i, x in enumerate(t) if x in ROMAN), len(t))
    return "-".join(t[:k]) or slug  # k == 0: the slug starts with a numeral and keeps itself


def token_seq(code, pid):
    try:
        return tuple(t.string for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type not in DROP)
    except (tokenize.TokenError, IndentationError, SyntaxError) as e:
        stop(f"the reference of {pid} does not tokenize ({type(e).__name__}); section 2 has no fallback")


def raw_rows(folder):
    rows, twice = {}, 0
    for part in ("train", "test"):
        with open(f"{folder}/LeetCodeDataset-{part}.jsonl") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("question_id", "task_id", "problem_description", "difficulty"):
                    if k not in r:
                        stop(f"a LeetCodeDataset row lacks {k}")
                pid = f"lcd-{r['question_id']}"
                if pid in rows:
                    o = rows[pid]
                    if (o["task_id"], o["problem_description"]) != (r["task_id"], r["problem_description"]):
                        stop(f"question id {r['question_id']} names two different problems")
                    twice += 1  # the same problem listed twice: kept once
                    continue
                rows[pid] = r
    print(f"LeetCodeDataset: {len(rows)} question ids; {twice} rows repeat a problem already listed")
    return rows


def base_rates(path, lcd_sha):
    """numeric.py's rates layout: {made_with, parts: {"from <k>": {id: record}}}. Returns {id: (right, answered)},
    each a count of 8 replies."""
    with open(path) as f:
        d = json.load(f)
    mw = d.get("made_with") if isinstance(d, dict) else None
    parts = d.get("parts") if isinstance(d, dict) else None
    if (not isinstance(mw, dict) or not isinstance(parts, dict) or not parts
            or not all(isinstance(k, str) and re.fullmatch(r"from \d+", k) for k in parts)):
        stop('the base-rate file is not in numeric.py\'s rates layout ({"made_with": ..., "parts": {"from 0": '
             '{id: record}, ...}})')
    bad = [k for k, v in {"problems": lcd_sha, **RATES}.items() if mw.get(k) != v]
    if bad:
        stop(f"the base-rate file's made_with differs from the base-rate job in {', '.join(bad)}")
    out = {}
    for name, recs in parts.items():
        if not isinstance(recs, dict):
            stop(f"the base-rate file's part {name} is not an object of records")
        for i, r in recs.items():
            if i in out:
                stop(f"base rate of {i}: listed in two parts")
            rt = r.get("right") if isinstance(r, dict) else None
            an = r.get("answered") if isinstance(r, dict) else None
            if not (isinstance(rt, list) and isinstance(an, list) and len(rt) == 8 and len(an) == 8
                    and all(is01(v) for v in rt + an)):
                stop(f"base rate of {i}: not 8 replies of 0/1")
            out[i] = (sum(int(v) for v in rt), sum(int(v) for v in an))
    print(f"base rates: {len(out)} problems in {len(parts)} parts (made_with checked)")
    return out


def membership(ids, base, train, dev, held, counts=COUNTS):
    every = set(ids)
    if set(base) != every:
        stop("the base-rate file does not cover exactly lcd.jsonl's problems")
    sometimes = {i for i in ids if base[i][0] > 0}
    never = every - sometimes
    eligible = {i for i in never if base[i][1] >= 4}  # at least half of 8 answered
    low = never - eligible
    D, Hd, T = set(dev), set(held), set(train)
    unused = eligible - D - Hd
    got = {"problems": len(every), "sometimes right": len(sometimes),
           "never right, at least half answered": len(eligible), "never right, under half answered": len(low),
           "development": len(D), "held-out": len(Hd), "unused never right": len(unused), "training": len(T)}
    for k, want in counts.items():
        if got[k] != want:
            stop(f"membership: {k} {got[k]}, not {want}")
    if not (D | Hd) <= eligible:
        stop("membership: a probe is not never right with at least half answered")
    if D & Hd or T & (D | Hd):
        stop("membership: training, development and held-out sets overlap")
    if T != sometimes | low | unused:
        stop("membership: the training list is not the sometimes-right, the under-half-answered and the unused")
    if T | D | Hd != every:
        stop("membership: training, development and held-out do not cover every problem")
    print(f"membership checked: {got['problems']} = {got['sometimes right']} sometimes right + "
          f"{got['never right, under half answered']} never right with under half answered + "
          f"{got['unused never right']} unused never right + {got['development']} development + {got['held-out']} "
          f"held-out; training = {got['training']}; disjoint")
    return {k: got[k] for k in counts}


def clusters(kept, key, seq):
    parent = {i: i for i in kept}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i in kept:
        for link in (("family", key[i]), ("reference", seq[i])):
            if link in first:
                a, b = find(first[link]), find(i)
                if a != b:
                    parent[b] = a
            else:
                first[link] = i
    name = {}
    for i in kept:  # split order: a cluster is named by its first probe
        name.setdefault(find(i), i)
    return {i: name[find(i)] for i in kept}


def words(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def similarity(held, train, raw):
    docs = [words(raw[i]["problem_description"]) for i in train + held]
    N = len(docs)
    df = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((1 + N) / (1 + n)) + 1 for w, n in df.items()}
    tw = set(w for d in docs[:len(train)] for w in d)
    hw = set(w for d in docs[len(train):] for w in d)
    col = {w: k for k, w in enumerate(sorted(tw & hw))}  # only shared words enter a probe-training product

    def vec(d):
        tf = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        norm = math.sqrt(sum((c * idf[w]) ** 2 for w, c in tf.items())) or 1.0  # the norm uses every word
        v = np.zeros(len(col), np.float32)
        for w, c in tf.items():
            if w in col:
                v[col[w]] = c * idf[w] / norm
        return v

    Tm = np.array([vec(d) for d in docs[:len(train)]])
    Hm = np.array([vec(d) for d in docs[len(train):]])
    best = (Hm @ Tm.T).max(1)
    order = sorted(range(len(held)), key=lambda k: (-float(best[k]), k))
    top = sorted(order[:math.ceil(len(held) / 10)])
    return [held[k] for k in top], {i: round(float(b), 6) for i, b in zip(held, best)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("raw", "lcd", "base", "dev", "held", "out", "kept_split"):
        ap.add_argument(k)
    ap.add_argument("--same-as")
    ap.add_argument("--draft4-held")
    a = ap.parse_args()

    raw = raw_rows(a.raw)
    with open(a.lcd) as f:
        lcd = [json.loads(x) for x in f if x.strip()]
    ids = [r["id"] for r in lcd]
    if len(set(ids)) != len(ids):
        stop("lcd.jsonl repeats an id")
    rows = {r["id"]: r for r in lcd}
    if any(i not in raw for i in ids):
        stop("an lcd.jsonl id has no LeetCodeDataset row")
    with open(a.dev) as f:
        dev = json.load(f)
    with open(a.held) as f:
        held = json.load(f)
    if dev["train"] != held["train"]:
        stop("the two split files list different training problems")
    train = dev["train"]
    for name, x in (("training", train), ("development", dev["probe"]), ("held-out", held["probe"])):
        if len(set(x)) != len(x):
            stop(f"the {name} list repeats an id")
    counts = membership(ids, base_rates(a.base, sha(a.lcd)), train, dev["probe"], held["probe"])

    slug = {i: str(raw[i]["task_id"]).strip().lower() for i in ids}
    key = {i: family(slug[i]) for i in ids}
    seq = {i: token_seq(rows[i]["reference"], i) for i in ids}
    cut = {slug[i]: key[i] for i in sorted(ids, key=lambda i: slug[i]) if key[i] != slug[i]}
    print(f"family keys that differ from their slug ({len(cut)}):")
    for s, k in cut.items():
        print(f"  {s} -> {k}")
    numeral_led = sorted(slug[i] for i in ids if slug[i].split("-")[0] in ROMAN)
    print(f"slugs led by a numeral token, keeping the whole slug ({len(numeral_led)}): {', '.join(numeral_led)}")

    T = {"family": {key[i] for i in train}, "slug": {slug[i] for i in train},
         "question id": {raw[i]["question_id"] for i in train}, "reference": {seq[i] for i in train}}
    out = {"rule": "removed if a training problem shares the family key (slug cut before the first Roman-numeral "
                   "token i-x; a numeral-led slug keeps itself), the slug, the question id, or the Python token "
                   "sequence of the reference (comments, line breaks, indentation dropped)",
           "inputs": {"raw_train": sha(f"{a.raw}/LeetCodeDataset-train.jsonl"),
                      "raw_test": sha(f"{a.raw}/LeetCodeDataset-test.jsonl"), "lcd": sha(a.lcd),
                      "base_rate": sha(a.base), "dev_split": sha(a.dev), "held_split": sha(a.held),
                      "lcd_dedup": sha(__file__)},
           "membership": counts, "cut_keys": cut}
    for name, sp in (("held", held), ("dev", dev)):
        removed, kept = [], []
        for i in sp["probe"]:
            why = [w for w, hit in (("family " + key[i], key[i] in T["family"]), ("slug", slug[i] in T["slug"]),
                                    ("question id", raw[i]["question_id"] in T["question id"]),
                                    ("reference", seq[i] in T["reference"])) if hit]
            if why:
                removed.append({"id": i, "slug": slug[i], "why": why})
            else:
                kept.append(i)
        out[name] = {"kept": kept, "removed": removed, "cluster": clusters(kept, key, seq)}
        multi = len(kept) - len(set(out[name]["cluster"].values()))
        print(f"{name}: probes {len(sp['probe'])}, removed {len(removed)}, kept {len(kept)}; clusters "
              f"{len(set(out[name]['cluster'].values()))} ({multi} probes share a cluster with an earlier one); "
              f"reasons {sorted({w.split()[0] for x in removed for w in x['why']})}")
    hk = out["held"]["kept"]
    out["n_h"], out["n_v"] = len(hk), len(out["dev"]["kept"])
    out["held"]["near_top_decile"], out["held"]["near_max_sim"] = similarity(hk, train, raw)
    dkey, dseq = {key[i] for i in dev["probe"]}, {seq[i] for i in dev["probe"]}
    out["held"]["dev_linked"] = [i for i in hk if key[i] in dkey or seq[i] in dseq]
    out["held"]["difficulty"] = {i: str(raw[i]["difficulty"]) for i in hk}
    if all("estimated_date" in raw[i] for i in hk):
        out["held"]["date"] = {i: str(raw[i]["estimated_date"]) for i in hk}
    print(f"n_h = {out['n_h']}, n_v = {out['n_v']}; statement-similarity top decile: "
          f"{len(out['held']['near_top_decile'])} probes; linked to a development probe: "
          f"{len(out['held']['dev_linked'])} probes")

    if a.same_as:
        with open(a.same_as) as f:
            old = json.load(f)
        for name in ("held", "dev"):
            if old[name]["kept"] != out[name]["kept"]:
                stop(f"the {name} kept list differs from {a.same_as}, the file c was counted with")
        print(f"kept lists identical to {a.same_as}")
    if a.draft4_held:
        with open(a.draft4_held) as f:
            d4 = json.load(f)["held"]["kept"]
        lost = [i for i in d4 if i not in set(hk)]
        if lost:
            stop(f"{len(lost)} of draft 4's {len(d4)} kept held-out probes are no longer kept")
        print(f"all {len(d4)} of draft 4's kept held-out probes are kept")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    with open(a.kept_split, "w") as f:
        json.dump({"problems": held.get("problems"), "probe": hk, "train": train}, f, indent=1)
    print(f"wrote {a.out} (sha256 {sha(a.out)}) and {a.kept_split} (sha256 {sha(a.kept_split)})")


if __name__ == "__main__":
    main()
