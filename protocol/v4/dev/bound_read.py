"""Checks of the theory v29 probe-space bound on archived data, by the marks fixed in DEV_FORECAST before computing.
args: kappa.json, split_clean.json, fig1_data.json"""
import json,sys
import numpy as np
K_,S_,F_=sys.argv[1:4]
k=json.load(open(K_)); s=json.load(open(S_)); f=json.load(open(F_)); assert k["keys"]==s["keys"]
ix={key:i for i,key in enumerate(k["keys"])}; J=[ix[key] for key in f["keys"]]; y=np.array(f["solved"])
def auc(x):
    p=x[y==1][:,None]; n=x[y==0][None]; return float(((p>n)+.5*(p==n)).mean())
T=[0,16,32,64,128,250]
m={0:np.array(s["start"])[J],**{t:np.array(s[f"full@{t}"])[J] for t in T[1:]}}
R={t:{d:np.array(v)[J] for d,v in k[f"resp@{t}"].items()} for t in T[:-1]}
ln={t:k[f"inc_len_marks@{t}"] for t in T[:-1]}
for centre in (False,True):
    C=(lambda v:v-v.mean()) if centre else (lambda v:v)
    print("==== centred" if centre else "==== uncentred")
    cos=lambda a,b:float(C(a)@C(b)/np.linalg.norm(C(a))/np.linalg.norm(C(b)))
    print("(a) kappa increment|look, increment|pooled:",{t:(round(cos(R[t]["increment"],R[t]["look"]),3),round(cos(R[t]["increment"],R[t]["pooled"]),3)) for t in T[:-1]})
    for ref in ("look","pooled"):
        a0=C(R[0][ref]); a0h=a0/np.linalg.norm(a0)
        d={t:float(np.linalg.norm(C(R[t][ref])/np.linalg.norm(C(R[t][ref]))-a0h)) for t in T[:-1]}
        for lo,hi in ((16,64),(0,250)):
            ks=[t for t in T[:-1] if lo<=t<hi]
            b={t:C(R[t]["increment"])*ln[t] for t in ks}; B=sum(np.linalg.norm(b[t]) for t in ks)
            kap={t:cos(R[t]["increment"],R[t][ref]) for t in ks}; Kc=sum(np.linalg.norm(b[t])/B*kap[t] for t in ks)
            nxt={t:T[T.index(t)+1] for t in ks}
            e={t:C(m[nxt[t]]-m[t])-b[t] for t in ks}; M=C(m[hi]-m[lo]); c=B*Kc
            eps=float(np.linalg.norm(M-c*a0h)/c) if c>0 else float("nan")
            print(f"(b,c) {ref:6s} {lo}->{hi}: K {Kc:.3f} eps_obs {eps:.3f} curvature sum|e|/(BK) {sum(np.linalg.norm(e[t]) for t in ks)/c:.3f} |b_k| "+str({t:round(float(np.linalg.norm(b[t])),1) for t in ks})+f" cos(M,a0) {cos(m[hi]-m[lo],R[0][ref]):.3f}")
        print(f"(c) drift {ref}:",{t:round(v,3) for t,v in d.items()})
cross=((m[32]>0)!=(m[250]>0)).mean()
print("(d) share of probes crossing zero after 32: %.3f; past zero at 32 %.3f, at 250 %.3f; ROC area of margins at 32 for the outcome %.3f"%(cross,(m[32]>0).mean(),(m[250]>0).mean(),auc(m[32])))
