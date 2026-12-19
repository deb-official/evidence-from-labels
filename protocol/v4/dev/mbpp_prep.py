"""MBPP (google-research-datasets/mbpp, full, CC-BY-4.0) as problem rows of kind code: all four parts, 974 problems, less the 4 whose reference solution fails its own tests under numeric.passes (180, 367, 493, 927): 970.
args: folder of the four parquet files, out jsonl"""
import json,sys
import pyarrow.parquet as pq
D,OUT=sys.argv[1:3]; rows=[]; BROKEN={180,367,493,927}
for part in ("train","validation","test","prompt"):
    for r in pq.read_table(f"{D}/{part}.parquet").to_pylist():
        if r["task_id"] in BROKEN: continue
        rows.append({"id":f"mbpp-{r['task_id']}","kind":"code","problem":r["text"],"tests":list(r["test_list"]),"setup":r["test_setup_code"] or "","part":part})
assert len({r["id"] for r in rows})==len(rows)
open(OUT,"w").write("".join(json.dumps(r)+"\n" for r in sorted(rows,key=lambda r:int(r["id"][5:]))))
print(len(rows),"problems;",sum(bool(r["setup"]) for r in rows),"with setup code")
