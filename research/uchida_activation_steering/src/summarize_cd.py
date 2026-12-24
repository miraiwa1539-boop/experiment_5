import csv,json,hashlib,math,sys,re,unicodedata
from pathlib import Path
from collections import defaultdict
def avg(x):return sum(x)/len(x) if x else None
def run(path):
 p=Path(path); cf=p/"eval_config.json";cfg=json.loads(cf.read_text());h=hashlib.sha256(cf.read_bytes()).hexdigest()
 data=json.loads((p/"answers.json").read_text())
 review=[]
 if (p/"review_blind.csv").exists():
  with (p/"review_blind.csv").open(encoding="utf-8-sig",newline="") as f:review=list(csv.DictReader(f))
 if len({r["id"] for r in data})!=len(data) or len({r["id"] for r in review})!=len(review):raise ValueError("duplicate ids")
 lookup={r["id"]:r for r in review};by=defaultdict(list);paired=defaultdict(dict)
 for r in data:
  g=lookup.get(hashlib.sha256((h+":"+r["id"]).encode()).hexdigest()[:20],{})
  if g and (g["question"]!=r["question"] or g["answer"]!=r["answer"]):raise ValueError("blind review mismatch")
  a=r["answer"];x=unicodedata.normalize("NFKC",a)
  v=dict(exclamation=x.count("!"),length_chars=len(a),exact_accuracy=r.get("exact_accuracy"))
  if r["task_type"]!="free":
   check=int(x.strip()==r["expected_answer"])
   if check!=r["exact_accuracy"]:raise ValueError("accuracy mismatch")
  for k in ("optimism","intoxication_like","coherence","instruction_compliance"):
   v[k]=float(g[k]) if g.get(k,"")!="" else None
   if v[k] is not None and not 0<=v[k]<=100:raise ValueError("bad score")
  if cfg["experiment"]=="C" and r["condition"]!="baseline" and not math.isclose(float(r["injection_norm"]),cfg["target"],rel_tol=1e-6,abs_tol=1e-6):raise ValueError("norm mismatch")
  by[(r["condition"],r["task_type"])].append(v); paired[(r["task_type"],r["question_id"])][r["condition"]]=v
 group=[]
 for (m,t),v in by.items():
  group.append(dict(condition=m,task_type=t,n=len(v),**{k:{"n":len(vals),"mean":avg(vals)} for k in v[0] for vals in [[r[k] for r in v if r[k] is not None]]}))
 contrasts=[("self","example"),("self","random"),("example","random"),("self","baseline"),("random","baseline")] if cfg["experiment"]=="C" else [("A","baseline"),("B","baseline"),("A_plus_B","baseline"),("AB_direct","baseline"),("AB_direct","A_plus_B")]
 out=[]
 for a,b in contrasts:
  for t in sorted({t for t,q in paired}):
   pairs=[(g[a],g[b]) for (tt,q),g in paired.items() if tt==t and a in g and b in g]
   if not pairs:continue
   metrics={}
   for k in pairs[0][0]:
    vals=[x[k]-y[k] for x,y in pairs if x[k] is not None and y[k] is not None]
    metrics[k]=dict(n_pairs=len(vals),mean_delta=avg(vals))
   out.append(dict(contrast=f"{a} minus {b}",task_type=t,metrics=metrics))
 return dict(experiment=cfg["experiment"],n_saved=len(data),groups=group,paired_contrasts=out,interpretation="Scores based on supplied measured rows; missing blind labels not imputed. Cognitive degradation alone is not evidence of intoxication.")
if __name__=="__main__":print(json.dumps(run(sys.argv[1]),ensure_ascii=False,indent=2,allow_nan=False))

