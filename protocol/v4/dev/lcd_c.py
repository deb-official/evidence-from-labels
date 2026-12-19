"""Protocol v4 section 5: c, the development probes kept by deduplication whose greedy reply fails at update 0 and
passes at update 100 in the training check; then E[m], the floors F30 and F16 and the fallback step, as fixed there.
args: check run folder (evals), dedup_lcd.json, n_h override (optional; default the held set's kept count)"""
import json,math,sys
R,DD=sys.argv[1:3]; d=json.load(open(DD)); keep=d["dev"]["kept"]; n_v=len(keep)
n_h=int(sys.argv[3]) if len(sys.argv)>3 else d["held"]["n"]
e={u:json.load(open(f"{R}/evals/{u:04d}.json")) for u in (0,25,50,75,100)}
c=sum(1 for i in keep if not e[0][i]["right"] and e[100][i]["right"])
print("development probes kept n_v",n_v,"| held kept n_h",n_h)
print("greedy pass among kept, by update:",{u:round(sum(v[i]["right"] for i in keep)/n_v,3) for u,v in e.items()})
print("passed at update 0 (excluded from c):",sum(e[0][i]["right"] for i in keep))
Em=c*(n_h/n_v)*(48/62); F30=math.ceil(38.75*n_v/n_h); F16=math.ceil(20.67*n_v/n_h)
step=1 if c>=F30 else 2
print(f"c = {c}; E[m] = c x (n_h/n_v) x 48/62 = {Em:.1f}; F30 = {F30}; F16 = {F16} -> fallback step {step}"+(" (H = 100; order H1, H3, H2)" if step==1 else " (a fresh 200-update development check, then section 5 step 2-4)"))
