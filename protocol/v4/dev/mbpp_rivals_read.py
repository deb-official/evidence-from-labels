"""The look against an equal-cost short run and a shuffled-reward step on MBPP, read by the rule fixed in DEV_FORECAST
before their runs. args: gate folder (split, look, runs s1-s3 as in mbpp_gate_read), short run folders (comma), shuffled look json"""
import json,sys
import numpy as np
G,SHORT,SHUF=sys.argv[1:4]
probe=json.load(open(f"{G}/split_mbpp.json"))["probe"]
end=[json.load(open(f"{G}/{r}/evals/0100.json")) for r in ("train_mbpp_4b_5e-5","train_mbpp_4b_5e-5_s2","train_mbpp_4b_5e-5_s3")]
y=np.array([int(sum(e[i]["right"] for e in end)>=2) for i in probe])
def look(path):
    P=json.load(open(path))["parts"]; assert P["ids"]==probe
    return np.array([sum(np.mean(P[f"at {m}"][j]["right"]) for m in (2,4,8,16))/4 for j in range(len(probe))])
L=look(f"{G}/look_mbpp.json"); SH=look(SHUF)
S=[np.array([np.mean(json.load(open(f"{d}/end_sample.json"))[i]["right"]) for i in probe]) for d in SHORT.split(",")]
g0=np.array([json.load(open(f"{G}/train_mbpp_4b_5e-5/evals/0000.json"))[i]["right"] for i in probe])
def auc(s,y):
    p=s[y==1][:,None]; n=s[y==0][None]; return float(((p>n)+.5*(p==n)).mean())
print("probes",len(y),"solved",int(y.sum()),"| start greedy passes",int(g0.sum()),"(solved among them",int(y[g0==1].sum()),")")
print("areas: look %.3f | shuffled-reward look %.3f | short runs %s (mean %.3f) | short-run share passing %s"%(auc(L,y),auc(SH,y),[round(auc(s,y),3) for s in S],np.mean([auc(s,y) for s in S]),[round(s.mean(),3) for s in S]))
rng=np.random.default_rng(0); dm=[]; dsh=[]
for _ in range(4000):
    i=rng.integers(0,len(y),len(y)); yy=y[i]
    if yy.sum() in (0,len(yy)): continue
    a=auc(L[i],yy); dm.append(a-np.mean([auc(s[i],yy) for s in S])); dsh.append(a-auc(SH[i],yy))
lo,hi=np.percentile(dm,[2.5,97.5]); v="BEATS" if lo>0 else ("LOSES" if hi<0 else "TIES")
print("PRIMARY look less short runs (mean of three): %+.3f to %+.3f -> the look %s the equal-cost short run"%(lo,hi,v))
print("look less shuffled-reward look: %+.3f to %+.3f; within .05 of the look (sharpening)? %s"%(*np.percentile(dsh,[2.5,97.5]),abs(auc(L,y)-auc(SH,y))<=.05))
keep=g0==0; print("without the start-greedy passes (n %d, solved %d): look %.3f, short runs mean %.3f, shuffled %.3f"%(keep.sum(),y[keep].sum(),auc(L[keep],y[keep]),np.mean([auc(s[keep],y[keep]) for s in S]),auc(SH[keep],y[keep])))
