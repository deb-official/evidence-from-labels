"""The matched short run on MBPP, read by the rule fixed in DEV_FORECAST before its runs: per seed (11, 12, 13), the
mean share passing over 16 replies a probe after updates 2, 4 and 8 (runs short_mbpp_s<seed>_u<u>) and the first 16
of the 64 replies after update 16 (short_mbpp_s<seed>); its ROC area; the look's area less the mean over seeds, paired
bootstrap over probes (4,000 draws, 95%). args: gate folder, folder holding the short-run folders"""
import json,sys
import numpy as np
G,F=sys.argv[1:3]
probe=json.load(open(f"{G}/split_mbpp.json"))["probe"]
end=[json.load(open(f"{G}/{r}/evals/0100.json")) for r in ("train_mbpp_4b_5e-5","train_mbpp_4b_5e-5_s2","train_mbpp_4b_5e-5_s3")]
y=np.array([int(sum(e[i]["right"] for e in end)>=2) for i in probe])
P=json.load(open(f"{G}/look_mbpp.json"))["parts"]; assert P["ids"]==probe
L=np.array([sum(np.mean(P[f"at {m}"][j]["right"]) for m in (2,4,8,16))/4 for j in range(len(probe))])
def auc(s,y):
    p=s[y==1][:,None]; n=s[y==0][None]; return float(((p>n)+.5*(p==n)).mean())
S=[]
for s in (11,12,13):
    parts=[]
    for u in (2,4,8):
        c=json.load(open(f"{F}/short_mbpp_s{s}_u{u}/config.json")); assert c["steps"]==u and c["seed"]==s and c["end_sample"]==16
        es=json.load(open(f"{F}/short_mbpp_s{s}_u{u}/end_sample.json")); assert all(len(es[i]["right"])==16 for i in probe)
        parts.append(np.array([np.mean(es[i]["right"]) for i in probe]))
    es=json.load(open(f"{F}/short_mbpp_s{s}/end_sample.json")); parts.append(np.array([np.mean(es[i]["right"][:16]) for i in probe]))
    S.append(np.mean(parts,0)); print(f"seed {s}: areas by update (2, 4, 8, 16)",[round(auc(p,y),3) for p in parts],"matched score %.3f"%auc(S[-1],y))
print("look %.3f | matched short runs %s (mean %.3f)"%(auc(L,y),[round(auc(s,y),3) for s in S],np.mean([auc(s,y) for s in S])))
rng=np.random.default_rng(0); d=[]
for _ in range(4000):
    i=rng.integers(0,len(y),len(y)); yy=y[i]
    if yy.sum() in (0,len(yy)): continue
    d.append(auc(L[i],yy)-np.mean([auc(s[i],yy) for s in S]))
lo,hi=np.percentile(d,[2.5,97.5]); v="BEATS" if lo>0 else ("LOSES" if hi<0 else "is NOT SHOWN TO DIFFER from")
print("PRIMARY look less the matched short runs (mean of three): %+.3f to %+.3f -> the look %s the matched short run"%(lo,hi,v))
