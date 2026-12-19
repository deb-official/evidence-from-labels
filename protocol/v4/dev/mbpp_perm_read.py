"""A re-reading of the MBPP development rivals with protocol v4 draft 4's one-sided paired permutation test (probes
swapped alone, 4,000 permutations, seed 1, p < .025), after its null calibration passed. Not fixed before the runs:
the scores are those each rival's reader used; this only changes the test. A rival with three seeds enters as its
seed-mean score, since the look has one seed, so the swap exchanges the look's score with that mean (approximate).
args: archive/nat folder, folder holding lcd_read.py (draft 4)"""
import json, sys
import numpy as np
A, R = sys.argv[1:3]
sys.path.insert(0, R)
import lcd_read  # noqa: E402
auc = lambda s, y: lcd_read.auc(s, y)[0]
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


def at0(path):
    P = json.load(open(path))["parts"]; assert P["ids"] == probe
    return np.array([np.mean(P["at 0"][j]["right"]) for j in range(len(probe))])


L = look(f"{G}/look_mbpp.json")
rivals = {}
rivals["end-only short runs (mean of 3)"] = np.mean([es(f"{A}/short_mbpp_s{s}") for s in (11, 12, 13)], 0)
rivals["matched short runs (mean of 3)"] = np.mean([np.mean([es(f"{A}/short_mbpp_s{s}_u{u}") for u in (2, 4, 8)]
                                                            + [es(f"{A}/short_mbpp_s{s}", 16)], 0) for s in (11, 12, 13)], 0)
rivals["Llama end share"] = es(f"{A}/train_mbpp_llama8b_s1")
rivals["shuffled-reward look"] = look(f"{A}/look_mbpp_shuf.json")
rivals["heat .5"] = at0(f"{A}/heat_mbpp_0.5.json")
rivals["heat .7"] = at0(f"{A}/heat_mbpp_0.7.json")
Rs = json.load(open(f"{A}/refshift_mbpp.json")); assert Rs["ids"] == probe
rivals["reference shift"] = np.mean([np.array(Rs[f"at {m}"]) - np.array(Rs["at 0"]) for m in (2, 4, 8, 16)], 0)
rivals["random direction"] = look(f"{G}/look_mbpp_random.json")
st = json.load(open(f"{G}/rates_mbpp_start64.json")); got = {}
for part in st["parts"].values(): got.update(part)
rivals["64 more starting replies"] = np.array([sum(got[i]["right"]) / len(got[i]["right"]) for i in probe])
P = lcd_read.perm_swaps([str(j) for j in range(len(y))])
rng = np.random.default_rng(0); idx = [rng.integers(0, len(y), len(y)) for _ in range(4000)]
idx = [i for i in idx if 0 < y[i].sum() < len(y)]
print(f"probes {len(y)}, solved {int(y.sum())}; look area {auc(L, y):.3f}")
for name, S in rivals.items():
    d, pb, pw = lcd_read.perm_test([L], [S], y, P)
    lo, hi = np.percentile([auc(L[i], y[i]) - auc(S[i], y[i]) for i in idx], [2.5, 97.5])
    v = "BEATS" if pb < .025 else ("LOSES" if pw < .025 else "does not beat")
    print(f"{name}: area {auc(S, y):.3f}; look less it {d:+.3f}; permutation p (look better) {pb:.4f}, "
          f"(rival better) {pw:.4f} -> the look {v} it | old percentile bootstrap {lo:+.3f} to {hi:+.3f}")
# The original statistic for the three-seed rivals: the look's area less the mean of the rival seeds' areas. The look
# is paired with each rival seed (repeated), and a swapped probe exchanges the look's score with every seed's at once.
seeds = {"end-only short runs": [es(f"{A}/short_mbpp_s{s}") for s in (11, 12, 13)],
         "matched short runs": [np.mean([es(f"{A}/short_mbpp_s{s}_u{u}") for u in (2, 4, 8)] + [es(f"{A}/short_mbpp_s{s}", 16)], 0)
                                for s in (11, 12, 13)]}
for name, Ss in seeds.items():
    d, pb, pw = lcd_read.perm_test([L] * 3, Ss, y, P)
    v = "BEATS" if pb < .025 else ("LOSES" if pw < .025 else "does not beat")
    print(f"{name}, per-seed areas {[round(auc(s, y), 3) for s in Ss]} (mean {np.mean([auc(s, y) for s in Ss]):.3f}); "
          f"look less the mean {d:+.3f}; permutation p (look better) {pb:.4f}, (rival better) {pw:.4f} -> the look {v} it")
