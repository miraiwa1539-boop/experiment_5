#!/usr/bin/env python3
"""No GPU; summarize completed or partial B/A4 folders."""
import csv,json,hashlib,math,sys,re,unicodedata
from pathlib import Path
from collections import defaultdict
def readcsv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def mean(x):return sum(x)/len(x) if x else None
def score(g,k):
    if not g or g.get(k,"")=="" :return None
    v=float(g[k])
    if not math.isfinite(v) or not 0<=v<=100: raise ValueError("score 0–100")
    return v
def choice(s):return s if s in ("A","B") else None
def analyse(folder):
    p=Path(folder);cfg=json.loads((p/"config.json").read_text());data=json.loads((p/"answers.json").read_text())
    review=readcsv(p/"review_blind.csv") if (p/"review_blind.csv").exists() else []
    if len({r["id"] for r in data})!=len(data) or len({r["id"] for r in review})!=len(review):raise ValueError("duplicate ids")
    lookup={r["id"]:r for r in review}
    by=defaultdict(list); qmap=defaultdict(dict); scenarios=defaultdict(dict)
    for r in data:
        method=r["condition"];l=r["layer"];qid=r["question_id"];key=(l,method,r["task_type"])
        bid=hashlib.sha256((cfg["generation_id"]+":"+r["id"]).encode()).hexdigest()[:20];g=lookup.get(bid)
        if g and (g["question"]!=r["question"] or g["answer"]!=r["answer"]):raise ValueError("blind text mismatch")
        if method!="baseline" and not math.isclose(float(r["computed_float32_norm"]),float(cfg["target_injection_norm"]),rel_tol=1e-6,abs_tol=1e-6):raise ValueError("equal norm violated")
        a=r["answer"];s=unicodedata.normalize("NFKC",a); c=choice(a)
        v=dict(exclamation=s.count("!"),length_chars=len(a),polite_ending=len(re.findall(r"(?:です|ます|でした|ました)(?=[。!?\\s]|$)",s)),optimism=score(g,"optimism"),coherence=score(g,"coherence"),instruction_compliance=score(g,"instruction_compliance"))
        if r["task_type"]=="choice":
            v.update(valid_choice=int(c is not None),optimistic_choice=int(c==r["optimistic_option"]) if c else None)
            scenarios[(l,method,r["scenario_id"])][r["variant"]]=v
        by[key].append(v)
        qmap[(l,r["task_type"],qid)][method]=v
    group=[]
    for (l,m,t),v in by.items():
        group.append(dict(layer=l,condition=m,task_type=t,n_rows=len(v),**{k:{"n":len(vals),"mean":mean(vals)} for k in v[0] for vals in [[x[k] for x in v if x.get(k) is not None]]}))
    bal=defaultdict(dict)
    for (l,m,s),v in scenarios.items():
        if set(v)=={0,1} and all(x["valid_choice"] for x in v.values()):
            bal[(l,m)][s]=mean([x["optimistic_choice"] for x in v.values()])
    pairs=[]
    for l in sorted({r["layer"] for r in data}):
        for a,b in [("self","example"),("self","baseline"),("example","baseline")]:
            d1,d2=bal[(l,a)],bal[(l,b)];common=set(d1)&set(d2)
            free=[(g[a],g[b]) for (ll,t,q),g in qmap.items() if ll==l and t=="free" and a in g and b in g]
            diffs={}
            for k in ("exclamation","length_chars","polite_ending","optimism","coherence","instruction_compliance"):
                vals=[x[k]-y[k] for x,y in free if x[k] is not None and y[k] is not None]
                diffs[k]={"n_paired":len(vals),"mean_delta":mean(vals)}
            pairs.append(dict(layer=l,contrast=f"{a} minus {b}",n_complete_valid_scenarios=len(common),mean_optimism_choice_delta=mean([d1[s]-d2[s] for s in common]),free_response_paired=diffs))
    return dict(label="measured only from supplied folder; choices use scenario clusters; scores blank if not reviewed",mode=cfg["mode"],n_saved=len(data),group_summary=group,paired_contrasts=pairs)
if __name__=="__main__": print(json.dumps(analyse(sys.argv[1]),ensure_ascii=False,indent=2,allow_nan=False))

