"""Reads blocks.json by the marks fixed in DEV_FORECAST before the run: (1) spectrum of the 24 centred, unit block
images; (2) mean cosine of the 24 noise-deviation images with the pooled image; (3) random contrast, ROC areas.
args: blocks.json, fig1_data.json"""
import json,sys
import numpy as np
d=json.load(open(sys.argv[1])); f=json.load(open(sys.argv[2])); ix={k:i for i,k in enumerate(d["keys"])}; J=[ix[k] for k in f["keys"]]; y=np.array(f["solved"])
img=lambda k:(lambda v:v-v.mean())(np.array(d[f"resp:{k}"])[J])
cos=lambda a,b:float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
def auc(x):
    p=x[y==1][:,None]; n=x[y==0][None]; return float(((p>n)+.5*(p==n)).mean())
blocks=sorted(k[5:] for k in d if k.startswith("resp:block")); devs=sorted(k[5:] for k in d if k.startswith("resp:dev")); rnd=sorted(k[5:] for k in d if k.startswith("resp:random"))
print("directions: blocks",len(blocks),"deviations",len(devs),"random",len(rnd))
P=img("pooled")
X=np.stack([img(k)/np.linalg.norm(img(k)) for k in blocks],1); sv=np.linalg.svd(X,compute_uv=False); share=sv[0]**2/(sv**2).sum()
v1="SUPPORTS near rank one" if share>=.8 and sv[1]/sv[0]<=.3 else ("REFUTES near rank one" if share<=.5 else "between the marks")
print("(1) block images: top share %.3f, sigma2/sigma1 %.3f, next shares %s -> %s"%(share,sv[1]/sv[0],np.round(sv[1:5]**2/(sv**2).sum(),3).tolist(),v1))
print("    block images' cosine with the pooled image: mean %.3f, range %.3f to %.3f"%(np.mean([cos(img(k),P) for k in blocks]),min(cos(img(k),P) for k in blocks),max(cos(img(k),P) for k in blocks)))
dc=[cos(img(k),P) for k in devs]; m=float(np.mean(dc))
v2="FORCED by the Jacobian on the gradient span" if m>=.5 else ("from the SIGNAL" if m<=.2 else "MIXED")
print("(2) deviation images' cosine with the pooled image: mean %.3f (per run: %s), range %.3f to %.3f -> %s"%(m,[round(float(np.mean([c for k,c in zip(devs,dc) if k.startswith(f"dev{r}_")])),3) for r in range(3)],min(dc),max(dc),v2))
Dv=np.stack([img(k)/np.linalg.norm(img(k)) for k in devs],1); sd=np.linalg.svd(Dv,compute_uv=False)
print("    deviation images: top share %.3f; mean pairwise cosine %.3f"%(sd[0]**2/(sd**2).sum(),float((Dv.T@Dv)[np.triu_indices(len(devs),1)].mean())))
print("(3) random images' cosine with pooled:",[round(cos(img(k),P),3) for k in rnd])
print("    ROC areas: pooled %.3f; blocks mean %.3f; deviations mean %.3f; random %s"%(auc(P),np.mean([auc(img(k)) for k in blocks]),np.mean([auc(img(k)) for k in devs]),[round(auc(img(k)),3) for k in rnd]))
W=d["wcos_pooled"]; print("    weight cosine with pooled: blocks mean %.3f, deviations mean %.3f"%(np.mean([W[f"{k}|pooled"] for k in blocks]),np.mean([W[f"{k}|pooled"] for k in devs])))
