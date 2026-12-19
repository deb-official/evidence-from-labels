"""The look against a finished Llama-3.1-8B-Instruct MBPP run, read by the rule fixed in DEV_FORECAST before its run.
args: gate folder (split, look, start64 rates, runs s1-s3 as in mbpp_gate_read), Llama run folder (evals, end_sample.json)"""
import json,sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
G,LL=sys.argv[1:3]
probe=json.load(open(f"{G}/split_mbpp.json"))["probe"]
end=[json.load(open(f"{G}/{r}/evals/0100.json")) for r in ("train_mbpp_4b_5e-5","train_mbpp_4b_5e-5_s2","train_mbpp_4b_5e-5_s3")]
y=np.array([int(sum(e[i]["right"] for e in end)>=2) for i in probe])
P=json.load(open(f"{G}/look_mbpp.json"))["parts"]; assert P["ids"]==probe
L=np.array([sum(np.mean(P[f"at {m}"][j]["right"]) for m in (2,4,8,16))/4 for j in range(len(probe))])
st=json.load(open(f"{G}/rates_mbpp_start64.json")); got={}
for part in st["parts"].values(): got.update(part)
s64=np.array([sum(got[i]["right"])/len(got[i]["right"]) for i in probe])
es=json.load(open(f"{LL}/end_sample.json")); LS=np.array([np.mean(es[i]["right"]) for i in probe])
g0=np.array([json.load(open(f"{LL}/evals/0000.json"))[i]["right"] for i in probe])
g100=np.array([json.load(open(f"{LL}/evals/0100.json"))[i]["right"] for i in probe])
def auc(s,y):
    p=s[y==1][:,None]; n=s[y==0][None]; return float(((p>n)+.5*(p==n)).mean())
print("probes",len(y),"Qwen outcome solved",int(y.sum()))
print("Llama greedy probe pass: update 0 %.3f -> update 100 %.3f"%(g0.mean(),g100.mean()))
if g100.mean()<=g0.mean(): print("VOID: Llama's training did not raise its greedy pass on the probes"); sys.exit()
print("Llama end share passing (64 replies) mean %.3f"%LS.mean())
print("areas: look %.3f | Llama end share %.3f | Llama greedy at 100 %.3f | start64 %.3f"%(auc(L,y),auc(LS,y),auc(g100.astype(float),y),auc(s64,y)))
rng=np.random.default_rng(0); d=[]
for _ in range(4000):
    i=rng.integers(0,len(y),len(y)); yy=y[i]
    if yy.sum() in (0,len(yy)): continue
    d.append(auc(L[i],yy)-auc(LS[i],yy))
lo,hi=np.percentile(d,[2.5,97.5]); v="BEATS" if lo>0 else ("LOSES" if hi<0 else "TIES")
print("PRIMARY look less Llama: %+.3f to %+.3f -> the look %s the finished Llama run"%(lo,hi,v))
X0=np.c_[s64,LS]; X1=np.c_[s64,LS,L]; a0=[]; a1=[]
for rep in range(20):
    p0=np.zeros(len(y)); p1=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(X0,y):
        for X,p in ((X0,p0),(X1,p1)):
            mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9
            p[te]=LogisticRegression(max_iter=1000).fit((X[tr]-mu)/sd,y[tr]).predict_proba((X[te]-mu)/sd)[:,1]
    a0.append(auc(p0,y)); a1.append(auc(p1,y))
print("SECONDARY cross-validated (5 folds x 20): start64 + Llama %.3f | + look %.3f | gain %+.3f"%(np.mean(a0),np.mean(a1),np.mean(a1)-np.mean(a0)))
