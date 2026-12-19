"""blocks: the probes' margin images at the start of the block-mean gradients of the three seed-7-A measuring runs (8 blocks each: 512 replies a block in the seed-7 run, 2,048 in d11 and d12), of each block's deviation from the pooled mean (pure sampling noise), of the pooled mean, and of 4 random directions; each a symmetric step one look-mark long in merged weights at theta0. Tests whether the look's probe pattern is forced by the probe Jacobian on the span of policy gradients (noise deviations share it) or comes from the signal (they do not). Asked by the theory v29 review. Exploratory; marks in DEV_FORECAST before. Built on kappa.py's loading.
args: push folder, items, measuring run, training run (unused but checked), out json"""
import hashlib,json,os,sys
from pathlib import Path
import torch
from evidence import push
from evidence.lm import Policy
from evidence.models import resolve
from evidence.prompt import STARTED, messages
from evidence.velocity import ProbeItem, load_items, item_margins
D,ITEMS,M,RUN,OUT=sys.argv[1:6]; LR=1.0118780051148384; raw=json.load(open(D+"/push_k16.parts.json")); cfg=json.load(open(M+"/config.json")); run=json.load(open(RUN+"/config.json")); assert cfg["seed"]==run["seed"]==7 and cfg["lr"]==0
s=torch.load(M+"/noise_sums.pt"); u7=push.pooled_mean([(s,16,256)],[0,1,2,3]); cells=[(s,16,256)]
for f in os.environ["POOL"].split(","):
    assert open(f+"/LORA_SEED").read().strip()=="7", f; x=torch.load(f+"/noise_sums.pt"); assert list(x["keep"])==list(s["keep"]); cells.append((x,64,256))
u=push.pooled_mean(cells); dd=lambda a,b:sum(float((p.double()*q.double()).sum()) for p,q in zip(a,b))
print("cos(pooled, the look) %.4f; replies pooled %d"%(dd(u,u7)/(dd(u,u)*dd(u7,u7))**.5,16*256+64*256*(len(cells)-1)),flush=True)
p16=Policy.load(resolve("Qwen3-4B"),dtype=torch.bfloat16); par=p16.add_lora(seed=7); own=dict(p16.model.named_parameters()); pos={id(p):n for n,p in own.items()}
Bn=[pos[id(par[i])] for i in s["keep"]]; assert all(n.endswith(".B") for n in Bn); A=lambda n:n[:-1]+"A"; start=p16.lora_state(); U={n:x.float() for n,x in zip(Bn,u)}
look1={n:-LR*U[n] for n in Bn}  # the look's B at mark 1; its A is A0
def mdot(b1,a1,b2,a2): return sum(float(((b1[n].T@b2[n])*(a1[A(n)]@a2[A(n)].T)).sum()) for n in Bn)
A0={A(n):start[A(n)].float() for n in Bn}; LL=mdot(look1,A0,look1,A0)
U7={n:x.float() for n,x in zip(Bn,u7)}; look7={n:-LR*U7[n] for n in Bn}; L7=mdot(look7,A0,look7,A0); print("cos(pooled, look) merged %.4f"%(mdot(look1,A0,look7,A0)/(LL*L7)**.5),flush=True)
pat=Path(os.environ["PASS_FILES"]); items,_=load_items(ITEMS,"codiesp",sorted(pat.parent.glob(pat.name)),16,lambda x:p16.render(messages(x))+STARTED)
items=[ProbeItem(x.key,x.prompt,a,b,x.logit) for x,(a,b) in zip(items,raw["parts"]["candidates_kept"])]
del p16; torch.cuda.empty_cache()
pol=Policy.load(resolve("Qwen3-4B"),dtype=torch.bfloat16); pol.add_lora(r=32,alpha=64.0,seed=7)  # same scale alpha/r = 2
for p in pol.model.parameters(): p.requires_grad_(False)
names=list(pol.lora_state().keys()); assert {n for n in names if n.endswith(".B")}==set(Bn)
def state(b1,a1,b2,a2): return {**{n:torch.cat([b1[n],b2[n]],1).to(torch.bfloat16) for n in Bn},**{A(n):torch.cat([a1[A(n)],a2[A(n)]],0).to(torch.bfloat16) for n in Bn}}
def margins(st): pol.set_lora(st); return item_margins(pol,items)[:,1].tolist()

zero={n:torch.zeros_like(look1[n]) for n in Bn}

from evidence.push import BLOCKS
out=json.load(open(OUT)) if os.path.exists(OUT) else {"keys":[x.key for x in items]}
def unit(d):  # one look-mark long in merged weights on A0
    l=mdot(d,A0,d,A0); return {n:x*(L7/l)**.5 for n,x in d.items()}
dirs={"pooled":unit({n:-U[n] for n in Bn})}
for ci,(c,upd,nr) in enumerate(cells):
    per=upd/BLOCKS  # block_sum holds a sum of per-update mean gradients (see push.pooled_mean); fixed after run 1
    for j in range(BLOCKS):
        bm={n:x.float()/per for n,x in zip(Bn,c["block_sum"][j])}
        dirs[f"block{ci}_{j}"]=unit({n:-bm[n] for n in Bn}); dirs[f"dev{ci}_{j}"]=unit({n:-(bm[n]-U[n]) for n in Bn})
for r in range(4):
    g=torch.Generator().manual_seed(777+r); dirs[f"random{r}"]=unit({n:torch.randn(look7[n].shape,generator=g) for n in Bn})
names=list(dirs); W={f"{a}|pooled":mdot(dirs[a],A0,dirs["pooled"],A0)/L7 for a in names}; out["wcos_pooled"]=W
for k in names:
    if f"resp:{k}" in out: continue
    plus=margins(state(zero,A0,dirs[k],A0)); minus=margins(state(zero,A0,{n:-x for n,x in dirs[k].items()},A0))
    out[f"resp:{k}"]=[(p-m)/2 for p,m in zip(plus,minus)]; json.dump(out,open(OUT,"w")); print(k,"weight cos with pooled %.3f"%W[f"{k}|pooled"],flush=True)
print("done")
