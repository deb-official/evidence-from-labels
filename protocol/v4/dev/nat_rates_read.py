"""Base rates of a natural-reward task from a numeric.py rates file: share right in one reply, never right in n,
of those how many answered in every reply and in at least half, replies cut at the limit, mean tokens.
For countdown, also by 3 or 4 numbers. args: rates json, problems jsonl"""
import json,sys
R,P=sys.argv[1:3]; d=json.load(open(R)); rows={json.loads(l)["id"]:json.loads(l) for l in open(P)}; got={}
for part in d["parts"].values(): got.update(part)
lim=d["made_with"]["max_new"]
def show(name,ids):
    xs=[got[i] for i in ids]; n=len(xs)
    if not n: return
    nev=[x for x in xs if not any(x["right"])]; reps=[t for x in xs for t in x["tokens"]]
    print(f"{name}: problems {n}, right in one reply {sum(sum(x['right']) for x in xs)/(n*len(xs[0]['right'])):.3f}, never right {len(nev)/n:.3f} ({len(nev)}), "
          f"of those all answered {sum(all(x['answered']) for x in nev)/max(1,len(nev)):.2f}, half answered {sum(sum(x['answered'])>=len(x['answered'])/2 for x in nev)/max(1,len(nev)):.2f}; "
          f"cut {sum(t>=lim for t in reps)/len(reps):.3f}, mean tokens {sum(reps)/len(reps):.0f}")
print(json.dumps(d["made_with"]))
show("all",list(got))
if any(rows[i].get("kind")=="countdown" for i in got):
    for k in (3,4): show(f"{k} numbers",[i for i in got if len(rows[i]["numbers"])==k])
