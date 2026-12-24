#!/usr/bin/env python3
"""Create aggregate-only release tables from local authorized C/D2 input ZIP.
No raw question/answer text, IDs, tokens, embeddings, prompts, or private paths in outputs.
"""
import argparse,csv,hashlib,json,math,random,statistics,zipfile
from collections import defaultdict
from pathlib import Path
METRIC=("argmax_correct","correct_candidate_probability","full_correct_probability","candidate_mass","full_argmax_is_candidate")
def mean(v):return sum(v)/len(v) if v else None
def save_csv(path,rows):
    if not rows:raise ValueError(f"empty table {path.name}")
    keys=list(rows[0])
    if any(set(r)!=set(keys) for r in rows):raise ValueError("inconsistent table")
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def writejson(path,o):
    with path.open("x",encoding="utf-8") as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)
def ci(v,seed=22090):
    if not v:return None,None
    if len(v)==1:return None,None
    rng=random.Random(seed);n=len(v);a=sorted(sum(rng.choice(v) for _ in range(n))/n for i in range(1000))
    return a[24],a[974]
def verify(rows,cfg,idkey="id",labels=None):
    if labels is None:labels=cfg["labels"]
    qids={q[idkey] for q in cfg["questions"]}
    expected={(q,c) for q in qids for c in labels}
    seen={(r[idkey],r["condition"]) for r in rows}
    if len(seen)!=len(rows) or seen!=expected:raise ValueError("incomplete/duplicate cases")
    return qids
def choices(rows,cfg,label):
    verify(rows,cfg)
    groups=defaultdict(list);by=defaultdict(dict)
    for r in rows:
        if not all(math.isfinite(float(r[k])) for k in METRIC):raise ValueError("nonfinite metric")
        if not math.isclose(float(r["injection_norm"]),float(cfg["norms"][r["condition"]]["computed_float32_norm"]),rel_tol=1e-6,abs_tol=1e-6):raise ValueError("norm mismatch")
        by[r["id"]][r["condition"]]=r
        for s in ("all",r["task_type"],r["difficulty"]):groups[(s,r["condition"])].append(r)
    out=[]
    for (s,c),rs in sorted(groups.items()):
        out.append(dict(dataset=label,stratum=s,condition=c,n=len(rs),argmax_correct_count=sum(r["argmax_correct"] for r in rs),**{k:mean([float(r[k]) for r in rs]) for k in METRIC},injection_norm=rs[0]["injection_norm"]))
    paired=[]
    for suffix in ("_x1","_x2"):
        a,b="self"+suffix,"example"+suffix
        if a not in cfg["labels"]:continue
        options=[b,"random1"+suffix,"random2"+suffix,"baseline","random_mean"]
        for target in options:
            for stratum in ["all","arithmetic","reverse_sequence","selection_distractors","multiple_constraints","logical_sequence","attention_count","easy","hard"]:
                z=[]
                for g in by.values():
                    if a not in g:continue
                    r=g[a]
                    if stratum!="all" and stratum not in (r["task_type"],r["difficulty"]):continue
                    if target=="random_mean":
                        if "random1"+suffix not in g or "random2"+suffix not in g:continue
                        x={k:(float(g["random1"+suffix][k])+float(g["random2"+suffix][k]))/2 for k in METRIC}
                    else:
                        if target not in g:continue
                        x=g[target]
                    z.append((r,x))
                if z:
                    for i,k in enumerate(METRIC):
                        d=[float(r[k])-float(x[k]) for r,x in z];lo,hi=ci(d,22090+i)
                        paired.append(dict(dataset=label,stratum=stratum,contrast=f"{a} minus {target}",metric=k,n_paired=len(d),mean_delta=mean(d),ci95_low=lo,ci95_high=hi))
    return out,paired
def main():
    p=argparse.ArgumentParser();p.add_argument("source_zip",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise SystemExit("Output directory must be empty (never overwrite)")
    z=zipfile.ZipFile(args.source_zip);used={}
    def load(name):
        data=z.read(name);used[name]=hashlib.sha256(data).hexdigest();return json.loads(data)
    cfg=load("C_expanded48_eval_v2/config.json");rows=load("C_expanded48_eval_v2/cases.json")
    main_rows,main_pairs=choices(rows,cfg,"C_expanded32_primary")
    assert len(rows)==432 and len(cfg["questions"])==48
    save_csv(out/"c_expanded_choice_metrics.csv",main_rows);save_csv(out/"c_expanded_paired_differences.csv",main_pairs)
    cmeta=cfg["model_and_source"];writejson(out/"c_expanded_settings.json",dict(model=cmeta["meta"]["model"],revision=cmeta["meta"]["revision"],dtype=cmeta["meta"]["dtype"],torch=cmeta["meta"]["torch"],transformers=cmeta["meta"]["transformers"],activation_site=cmeta["meta"]["activation_site"],layer_index_base=cmeta["meta"]["layer_index_base"],layer=cmeta["layer"],random_seeds=cmeta["random_seeds"],seed=cmeta["seed"],reference_norm=cmeta["reference_norm"],multipliers=cmeta["multipliers"],n_extraction_pairs=cmeta["n_extraction_pairs"],n_objective_questions=len(cfg["questions"]),bank_seed=cfg["bank_seed"]))
    freecfg=load("C_expanded_free_v3/config.json");free=load("C_expanded_free_v3/answers.json");verify(free,freecfg);assert len(free)==32
    groups=defaultdict(list)
    for r in free:groups[r["condition"]].append(r)
    fs=[]
    for c,rs in sorted(groups.items()):
        parsed=[r["content_correct"] for r in rs if r["content_correct"] is not None]
        fs.append(dict(condition=c,n=len(rs),strict_correct_count=sum(r["strict_correct"] for r in rs),content_parsed_n=len(parsed),content_correct_count=sum(parsed),content_unparsed=len(rs)-len(parsed),at_token_limit_count=sum(r["at_token_limit"] for r in rs),mean_wobble_markers=mean([r["wobble_markers"] for r in rs]),mean_chars=mean([r["chars"] for r in rs])))
    save_csv(out/"c_expanded_free_metrics.csv",fs)
    extra=[]
    for folder,label in [("C_legacy_math40_exploratory_eval_v1","legacy_math40_unmatched"),("C_legacy_pooled60_exploratory_eval_v1","legacy_pooled60_unmatched")]:
        c=load(folder+"/config.json");r=load(folder+"/cases.json");assert len(r)==240
        a,b=choices(r,c,label);extra.extend(a)
    save_csv(out/"exploratory_c_legacy_metrics.csv",extra)
    screen=load("D2_screen_v1/screen_metrics.json");selection=load("D2_screen_v1/selection.json");assert len(screen)==216
    # Explicit whitelists avoid exporting any source prompts or other attributes.
    fields=("pair","axis_A","axis_B","layer","cosine","dot","norm_A","norm_B")
    save_csv(out/"d2_screen_layer_metrics.csv",[{k:r[k] for k in fields} for r in screen])
    writejson(out/"d2_screen_selection.json",dict(selected=selection["selected"],thresholds=selection["thresholds"],layer=selection["layer"],neighbors=selection["neighbors"]))
    f=load("D2_factor_v1/factor_metrics.json");assert len(f)==36
    fields=("layer","cos_A_B","dot_A_B","cos_AB_sum","norm_A","norm_B","norm_AB","norm_sum","norm_interaction","relative_interaction","norm_ratio_direct_sum","cos_AB_unit_sum","unit_sum_norm","relative_unit_direction_error","equal_norm_AB_sum_residual")
    save_csv(out/"d2_factorial_layer_metrics.csv",[{k:r[k] for k in fields} for r in f])
    ev=load("D2_eval_v1/eval_config.json");rr=load("D2_eval_v1/answers.json");assert len(rr)==50
    conds=["baseline","A","B","A_plus_B","AB_direct_matched"];verify(rr,ev,idkey="question_id",labels=conds)
    be=[]
    for c in conds:
        rs=[r for r in rr if r["condition"]==c];t=[r for r in rs if r["kind"].startswith("trait_")];valid=[r for r in t if r["valid_trait_choice"]]
        cog=[r for r in rs if r["kind"].startswith("cognitive")]
        freeb=[r for r in rs if r["kind"]=="free"]
        be.append(dict(condition=c,n=len(rs),trait_n=len(t),trait_valid_n=len(valid),trait_high_count=sum(r["high_trait_choice"] for r in valid),cognitive_n=len(cog),cognitive_exact_count=sum(r["cognitive_exact"] for r in cog),free_n=len(freeb),injection_norm=rs[0]["injection_norm"]))
    save_csv(out/"d2_behavior_metrics.csv",be)
    writejson(out/"source_provenance.json",dict(method="aggregate/recomputed from existing verified C/D2 source ZIP (not included); no raw data exported",source_zip_sha256=hashlib.sha256(args.source_zip.read_bytes()).hexdigest(),source_entry_sha256=used,counts=dict(C_primary=432,C_free=32,C_legacy_math40=240,C_legacy_pooled60=240,D2_screen=216,D2_factor=36,D2_behavior=50)))
    for r in main_rows:
        if r["stratum"]=="all":print(r["condition"],r["argmax_correct_count"],"/",r["n"],r["correct_candidate_probability"])
    print("C/D2 release aggregate tables done")
if __name__=="__main__":main()

