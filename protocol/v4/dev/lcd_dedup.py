"""Protocol v4's deduplication of LeetCode probes against the training problems, as fixed in the protocol: a problem's
family key is its slug cut before the first token that is a Roman numeral from i to x, else the whole slug. A probe is
removed if a training problem shares its family key or question id, or has an identical reference completion after
Python tokenization with comments, blank lines and spacing dropped. Removed probes are not replaced; training is
unchanged. args: raw folder (LeetCodeDataset jsonl), lcd.jsonl, dev split, held split, out json"""
import io,json,sys,tokenize
RAW,LCD,DEV,HELD,OUT=sys.argv[1:6]
ROMAN={"i","ii","iii","iv","v","vi","vii","viii","ix","x"}
slug={}
for part in ("train","test"):
    for line in open(f"{RAW}/LeetCodeDataset-{part}.jsonl"):
        r=json.loads(line); slug.setdefault(f"lcd-{r['question_id']}",r["task_id"])
rows={json.loads(l)["id"]:json.loads(l) for l in open(LCD)}
def family(s):
    t=s.split("-"); k=next((i for i,x in enumerate(t) if x in ROMAN),len(t)); return "-".join(t[:k]) or s
def norm(code):
    try: toks=[t.string for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type not in (tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER)]
    except (tokenize.TokenError,IndentationError,SyntaxError): toks=code.split()
    return " ".join(toks)
dev=json.load(open(DEV)); held=json.load(open(HELD)); assert dev["train"]==held["train"]
train=dev["train"]; fam={family(slug[i]) for i in train}; qid={i for i in train}; ref={norm(rows[i]["reference"]) for i in train}
out={"rule":"family key (slug cut before the first Roman numeral token i-x) or question id or normalized reference shared with a training problem"}
for name,sp in (("held",held),("dev",dev)):
    removed=[]
    for i in sp["probe"]:
        why=[w for w,hit in (("family "+family(slug[i]),family(slug[i]) in fam),("question id",i in qid),("reference",norm(rows[i]["reference"]) in ref)) if hit]
        if why: removed.append({"id":i,"slug":slug[i],"why":why})
    kept=[i for i in sp["probe"] if i not in {x["id"] for x in removed}]
    out[name]={"removed":removed,"kept":kept,"n":len(kept)}
    print(name,"probes",len(sp["probe"]),"removed",len(removed),"kept",len(kept),"| reasons",sorted({w.split()[0] for x in removed for w in x["why"]}))
json.dump(out,open(OUT,"w"),indent=1)
