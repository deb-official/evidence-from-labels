"""Power of protocol v4 draft 4's permutation test at LeetCode's size, by resampling MBPP's probes with their observed
scores: solved probes drawn with replacement to m, unsolved to n - m (n = 359), then the test (probes swapped alone,
4,000 permutations, p < .025). Power = share of sets read "Beats". Uses MBPP's observed differences (one look seed;
LeetCode has three, so the look's own noise is overstated here, and the observed differences may be inflated by
selection). args: archive/nat folder, folder holding lcd_read.py (draft 4), sets per cell"""
import json, sys
import numpy as np
A, R, SETS = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, R)
import lcd_read  # noqa: E402
G = f"{A}/gate"
probe = json.load(open(f"{G}/split_mbpp.json"))["probe"]
end = [json.load(open(f"{G}/{r}/evals/0100.json")) for r in ("train_mbpp_4b_5e-5", "train_mbpp_4b_5e-5_s2", "train_mbpp_4b_5e-5_s3")]
y = np.array([int(sum(e[i]["right"] for e in end) >= 2) for i in probe])


def look(path):
    P = json.load(open(path))["parts"]; assert P["ids"] == probe
    return np.array([sum(np.mean(P[f"at {m}"][j]["right"]) for m in (2, 4, 8, 16)) / 4 for j in range(len(probe))])


def es(d, k=None):
    e = json.load(open(f"{d}/end_sample.json"))
    return np.array([np.mean(e[i]["right"][:k] if k else e[i]["right"]) for i in probe])


L = look(f"{G}/look_mbpp.json")
rivals = {"H1 matched short runs": [np.mean([es(f"{A}/short_mbpp_s{s}_u{u}") for u in (2, 4, 8)] + [es(f"{A}/short_mbpp_s{s}", 16)], 0)
                                    for s in (11, 12, 13)],
          "H3 shuffled-reward look": [look(f"{A}/look_mbpp_shuf.json")],
          "H2 Llama end share": [es(f"{A}/train_mbpp_llama8b_s1")]}
n = int(sys.argv[4]) if len(sys.argv) > 4 else 359
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
P = lcd_read.perm_swaps([str(j) for j in range(n)])
rng = np.random.default_rng(20261219)
print(f"MBPP: {len(pos)} solved of {len(y)}; resampled to n = {n}; {SETS} sets per cell")
for name, S in rivals.items():
    row = []
    for m in ([int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else (16, 20, 25, 30, 40)):
        hit = 0
        for _ in range(SETS):
            i = np.r_[rng.choice(pos, m), rng.choice(neg, n - m)]
            yy = y[i]
            _, pb, _ = lcd_read.perm_test([L[i]] * len(S), [s[i] for s in S], yy, P)
            hit += pb < .025
        row.append(f"m {m}: {hit / SETS:.2f}")
    print(f"{name}: " + ", ".join(row))
