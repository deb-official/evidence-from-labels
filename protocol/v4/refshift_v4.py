"""Protocol v4's reference-shift rival (from refshift.py, the MBPP version, unchanged there): the reference solution's log-probability under the model moved along the look's mean
gradient (exactly as numeric.py look moves it: same rate from --like, same marks), read without sampling. Per probe:
mean per-token log-probability of the reference reply ("```python\\n<code>\\n```") at marks 0, 2, 4, 8, 16. Writes
{"ids", "made_with": {measured, rate, like, reference: SHA-256 of the reference json}, "at 0", ...}, the layout lcd_read.py checks.
In protocol v4 it is rival 7 of bar (b) (PROTOCOL.md sections 3 and 4), an oracle diagnostic since it reads the reference solution; its scores enter the test as mid-ranks (lcd_read.RANKED). First asked by the round-17 panel (one-step reference log-probability change).
args: problems jsonl, split json, reference json (id -> code), measuring run folder, out json; env LIKE (default 5e-5)"""
import hashlib,json,os,sys
from pathlib import Path
import torch
from evidence import push
from evidence.lm import Policy
from evidence.models import resolve
from evidence.numeric import read, render
PROB,SPLIT,REF,MEAS,OUT=sys.argv[1:6]; LIKE=float(os.environ.get("LIKE","5e-5")); MARKS=[0,2,4,8,16]
plan=json.loads(Path(SPLIT).read_text()); assert plan["problems"]==hashlib.sha256(Path(PROB).read_bytes()).hexdigest()
by={r["id"]:r for r in read(Path(PROB))}; probes=[by[i] for i in plan["probe"]]; ref=json.load(open(REF))
cfg=json.loads((Path(MEAS)/"config.json").read_text()); assert cfg["lr"]==0 and (Path(MEAS)/"done").exists()
sums=torch.load(Path(MEAS)/"noise_sums.pt"); mean=[x/cfg["steps"] for x in sums["sum"]]
policy=Policy.load(resolve(cfg["model"]),tiny=cfg["tiny"]); params=policy.add_lora(seed=cfg["seed"])
for p in params: p.requires_grad_(False)
norm=sum(float(mean[i].double().square().sum()) for i in sums["keep"])**.5
rate=LIKE*sum(mean[i].numel() for i in sums["keep"])**.5/norm
prompts=render(policy,probes); replies=["```python\n"+ref[r["id"]].strip()+"\n```" for r in probes]
def score(batch=8):
    out=[]
    for a in range(0,len(prompts),batch):
        x,xm=policy.encode(prompts[a:a+batch])
        side=policy.tok.padding_side; policy.tok.padding_side="right"
        enc=policy.tok(replies[a:a+batch],return_tensors="pt",padding=True,add_special_tokens=False); policy.tok.padding_side=side
        y,ym=enc.input_ids.to(policy.device),enc.attention_mask.bool().to(policy.device)
        with torch.no_grad(): lp=policy.logprobs(x,xm,y,ym)
        for n,part in zip(ym.sum(1).tolist(),lp.split(ym.sum(1).tolist())): out.append(float(part.sum())/n)
    return out
res={"ids":[r["id"] for r in probes],"made_with":{"measured":hashlib.sha256((Path(MEAS)/"noise_sums.pt").read_bytes()).hexdigest(),"rate":rate,"like":LIKE,"reference":hashlib.sha256(Path(REF).read_bytes()).hexdigest()}}
for at in MARKS:
    with torch.no_grad():
        for i in sums["keep"]: params[i].copy_(push.along([mean[i]],rate,at,params[i].device)[0].to(params[i].dtype))
    res[f"at {at}"]=score(); json.dump(res,open(OUT,"w")); print(at,"mean token log-prob %.4f"%(sum(res[f"at {at}"])/len(probes)),flush=True)
print("done")
