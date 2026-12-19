"""LeetCodeDataset (newfacade/LeetCodeDataset, Apache-2.0, train and test files) as problem rows of kind code, MBPP's
layout: problem = description + starter code; tests[0] = the shortest assert of check() with the entry point written in
(the one test the prompt shows); then check() in full and its call; setup = the dataset's import and helper preamble.
Rows whose reference completion fails its own tests under numeric.passes are dropped (listed).
args: folder of the two jsonl files, out jsonl, workers"""
import json,re,sys
from concurrent.futures import ThreadPoolExecutor
from evidence.numeric import passes
D,OUT,W=sys.argv[1],sys.argv[2],int(sys.argv[3]); rows=[]; seen=set()
for part in ("train","test"):
    for line in open(f"{D}/LeetCodeDataset-{part}.jsonl"):
        r=json.loads(line)
        if r["task_id"] in seen: continue
        seen.add(r["task_id"])
        first=min((x.strip() for x in r["test"].splitlines() if x.strip().startswith("assert") and "candidate(" in x),key=len)  # the shortest: some first asserts run to 30,000 characters
        shown=first.replace("candidate(",r["entry_point"]+"(",1)
        rows.append({"id":f"lcd-{r['question_id']}","kind":"code","difficulty":r["difficulty"],"part":part,
            "problem":r["problem_description"].strip()+"\n\nUse this starter code:\n"+r["starter_code"].rstrip(),
            "tests":[shown,r["test"],f"check({r['entry_point']})"],"setup":r["prompt"],"reference":r["completion"]})
with ThreadPoolExecutor(W) as ex: ok=list(ex.map(lambda r:passes(r["reference"],r["tests"],r["setup"]),rows))
bad=[r["id"] for r,o in zip(rows,ok) if not o]; keep=[r for r,o in zip(rows,ok) if o]
with open(OUT,"w") as f:
    for r in keep: f.write(json.dumps(r)+"\n")
print("rows",len(rows),"kept",len(keep),"dropped (reference fails)",len(bad),bad[:40])
print("by difficulty",{d:sum(r["difficulty"]==d for r in keep) for d in ("Easy","Medium","Hard")})
