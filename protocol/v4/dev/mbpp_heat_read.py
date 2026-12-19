"""Lower-temperature sampling rivals on MBPP, read by the rule fixed in DEV_FORECAST before their runs.
args: gate folder (split, look, runs s1-s3), shuffled look json, heat jsons (comma)"""
import json,sys
import numpy as np
G,SHUF,HEATS=sys.argv[1:4]
probe=json.load(open(f"{G}/split_mbpp.json"))["probe"]
end=[json.load(open(f"{G}/{r}/evals/0100.json")) for r in ("train_mbpp_4b_5e-5","train_mbpp_4b_5e-5_s2","train_mbpp_4b_5e-5_s3")]
y=np.array([int(sum(e[i]["right"] for e in end)>=2) for i in probe])
def look(path):
    P=json.load(open(path))["parts"]; assert P["ids"]==probe
    return np.array([sum(np.mean(P[f"at {m}"][j]["right"]) for m in (2,4,8,16))/4 for j in range(len(probe))])
def at0(path):
    d=json.load(open(path)); P=d["parts"]; assert P["ids"]==probe
    return np.array([np.mean(P["at 0"][j]["right"]) for j in range(len(probe))]),d.get("made_with",{}).get("heat")
def auc(s,y):
    p=s[y==1][:,None]; n=s[y==0][None]; return float(((p>n)+.5*(p==n)).mean())
L=look(f"{G}/look_mbpp.json"); SH=look(SHUF)
print("look %.3f | shuffled-reward look %.3f"%(auc(L,y),auc(SH,y)))
rng=np.random.default_rng(0); idx=[rng.integers(0,len(y),len(y)) for _ in range(4000)]
for path in HEATS.split(","):
    H,heat=at0(path)
    d=[auc(L[i],y[i])-auc(H[i],y[i]) for i in idx if 0<y[i].sum()<len(y)]
    ds=[auc(SH[i],y[i])-auc(H[i],y[i]) for i in idx if 0<y[i].sum()<len(y)]
    lo,hi=np.percentile(d,[2.5,97.5]); v="BEATS" if lo>0 else ("LOSES" if hi<0 else "TIES")
    print("heat %s: area %.3f, share passing %.3f; look less it %+.3f to %+.3f -> the look %s it; shuffled less it %+.3f to %+.3f"%(heat,auc(H,y),H.mean(),lo,hi,v,*np.percentile(ds,[2.5,97.5])))
