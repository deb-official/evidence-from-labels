"""The look on code (MBPP), read by the rule in DEV_FORECAST (fixed before the runs): outcome = greedy pass at update
100 in at least 2 of the 3 seeds; look score = share of passing replies averaged over marks 2, 4, 8, 16; ROC area,
beside a random direction and 64 more start replies. Also each seed's own outcome and the areas mark by mark.
args: split json, look json, random look json, start64 rates json, run folder (seed 1), run folder (seed 2), run folder (seed 3)"""
import json,sys
SP,LK,RD,ST,*RUNS=sys.argv[1:]; probe=json.load(open(SP))["probe"]
def auc(score,y):
    pos=[s for s,t in zip(score,y) if t]; neg=[s for s,t in zip(score,y) if not t]
    if not pos or not neg: return None
    return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
def look(path):
    P=json.load(open(path))["parts"]; ids=P["ids"]; assert ids==probe, "probe order"
    marks={k:[sum(x["right"])/len(x["right"]) for x in v] for k,v in P.items() if k.startswith("at ")}
    return marks
end=[json.load(open(f"{r}/evals/0100.json")) for r in RUNS]
solved=[[e[i]["right"] for i in probe] for e in end]
y=[int(sum(s[j] for s in solved)>=2) for j in range(len(probe))]
print("probes",len(probe),"solved per seed",[sum(s) for s in solved],"outcome (2 of 3)",sum(y))
if sum(y) in (0,len(y)): print("VOID: outcome has one class"); sys.exit()
L,R=look(LK),look(RD)
score=lambda M:[sum(M[f"at {m}"][j] for m in (2,4,8,16))/4 for j in range(len(probe))]
st=json.load(open(ST)); got={}
for part in st["parts"].values(): got.update(part)
s64=[sum(got[i]["right"])/len(got[i]["right"]) for i in probe]
print("PRIMARY ROC area: look %.3f | random direction %.3f | 64 start replies %.3f"%(auc(score(L),y),auc(score(R),y),auc(s64,y)))
for m in (1,2,4,8,16): print(f" mark {m}: look share {sum(L[f'at {m}'])/len(probe):.3f} area {auc(L[f'at {m}'],y):.3f} | random share {sum(R[f'at {m}'])/len(probe):.3f} area {auc(R[f'at {m}'],y):.3f}")
for k,s in enumerate(solved): print(f" seed {k+1} alone: solved {sum(s)}, look area {auc(score(L),s):.3f}, start64 {auc(s64,s):.3f}")
