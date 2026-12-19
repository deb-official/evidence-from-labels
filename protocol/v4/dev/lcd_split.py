"""LeetCode probes in two disjoint sets and one training set, in numeric.py's split layout. Candidates: problems that
8 replies of the starting model never got right, answered in at least half (numeric.never). In an order drawn from
seed "lcd-split/0": the first 150 are development probes, the next 400 held-out probes; every other problem is trained
on. Two files share the training list: the development split (probe = the 150) and the held-out split (probe = the
400). args: problems jsonl, rates json, out folder"""
import hashlib,json,random,sys
from pathlib import Path
from evidence.numeric import never, read
P,R,O=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])
digest=hashlib.sha256(P.read_bytes()).hexdigest(); rows=read(P); ids=[r["id"] for r in rows]
may=never(R,digest,0.5); cand=[i for i in ids if i in may]; random.Random("lcd-split/0").shuffle(cand)
dev,held=cand[:150],cand[150:550]; pool=set(dev)|set(held); train=[i for i in ids if i not in pool]
assert len(held)==400 and not set(dev)&set(held)
for name,probe in (("dev",dev),("held",held)):
    (O/f"split_lcd_{name}.json").write_text(json.dumps({"problems":digest,"seed":"lcd-split/0","probe":probe,"train":train}))
print("candidates",len(cand),"dev",len(dev),"held",len(held),"train",len(train))
