"""LeetCode probes in two disjoint sets and one training set, in numeric.py's split layout (protocol v4, section 2;
draft 5, from lcd_split_draft5.py). Candidates: problems that 8 replies of the starting model never got right,
answered in at least half (numeric.never): 994. In an order drawn from seed "lcd-split/0": the first 150 are
development probes, every later one (844) a held-out probe; every other problem (1,758) is trained on. The order is
draft 4's, so the development probes are draft 4's and draft 4's 400 held-out probes are the first 400 here, in order
(asserted against draft 4's held split). Two files share the training list: the development split (probe = the 150)
and the held-out split (probe = the 844). args: problems jsonl, rates json, out folder, draft 4's held split"""
import hashlib,json,random,sys
from pathlib import Path
from evidence.numeric import never, read
P,R,O=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])
digest=hashlib.sha256(P.read_bytes()).hexdigest(); rows=read(P); ids=[r["id"] for r in rows]
may=never(R,digest,0.5); cand=[i for i in ids if i in may]; random.Random("lcd-split/0").shuffle(cand)
dev,held=cand[:150],cand[150:]; pool=set(dev)|set(held); train=[i for i in ids if i not in pool]
assert len(cand)==994 and len(held)==844 and len(train)==1758, (len(cand),len(held),len(train))
assert held[:400]==json.load(open(sys.argv[4]))["probe"] and not set(dev)&set(held)
for name,probe in (("dev",dev),("held",held)):
    (O/f"split_lcd_{name}.json").write_text(json.dumps({"problems":digest,"seed":"lcd-split/0","probe":probe,"train":train}))
print("candidates",len(cand),"dev",len(dev),"held",len(held),"train",len(train))
