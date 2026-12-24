#!/usr/bin/env python3
"""CPU-only Japanese review of C-expanded and D2 measured files.
No model import, GPU, API, source modification or raw text export.
"""
import argparse,base64,csv,datetime as dt,html,itertools,json,math,random,re,statistics as st
from collections import defaultdict
from pathlib import Path
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS=("argmax_correct","correct_candidate_probability","full_correct_probability","candidate_mass","full_argmax_is_candidate")
FREE=("strict_correct","content_correct","chars","exclamation","ellipsis","wobble_markers","at_token_limit")
D2COND=("baseline","A","B","A_plus_B","AB_direct_matched")
def val(v):
    if isinstance(v,dict):v=v.get("mean")
    try:v=float(v);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def avg(values):
    xs=[v for x in values if (v:=val(x)) is not None]
    return dict(n=len(xs),mean=st.mean(xs) if xs else None)
def ci(xs,seed=22090):
    xs=[v for x in xs if (v:=val(x)) is not None]
    if not xs:return dict(n=0,mean=None,ci95=None)
    if len(xs)==1:return dict(n=1,mean=xs[0],ci95=None)
    rng=random.Random(seed);n=len(xs)
    b=sorted(st.mean(rng.choices(xs,k=n)) for _ in range(1000))
    return dict(n=n,mean=st.mean(xs),ci95=[b[24],b[974]])
def esc(s):return html.escape(str(s))
def fmt(v):
    if v is None or v=="":return "—"
    if isinstance(v,dict):
        ci0=v.get("ci95")
        return fmt(v.get("mean"))+" (n="+str(v.get("n","?"))+(" ; 95% ["+", ".join(fmt(z) for z in ci0)+"]" if ci0 is not None else "")+")"
    if isinstance(v,float):return f"{v:.4g}"
    return str(v)
def table(rows,keys=None):
    if not rows:return "<p>該当する検証済みデータなし。</p>"
    keys=keys or list(dict.fromkeys(k for r in rows for k in r))
    return "<div class='scroll'><table><tr>"+''.join("<th>"+esc(k)+"</th>" for k in keys)+"</tr>"+''.join("<tr>"+''.join("<td>"+esc(fmt(r.get(k)))+"</td>" for k in keys)+"</tr>" for r in rows)+"</table></div>"
def expected(config,question_key="id",labels=None):
    qs=config["questions"];labs=labels or config["labels"];qids=[q[question_key] for q in qs]
    if len(qids)!=len(set(qids)) or len(labs)!=len(set(labs)) or not qs or not labs:raise ValueError("invalid config inventory")
    return {(q,c) for q in qids for c in labs}
def validate_rows(rows,expected_keys,idkey="id"):
    if not isinstance(rows,list):raise ValueError("raw rows not JSON list")
    observed={(r[idkey],r["condition"]) for r in rows}
    if len(observed)!=len(rows) or not observed<=expected_keys:raise ValueError("duplicate/unknown cases")
    return observed
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("research"))
    ap.add_argument("--output-dir",type=Path,default=Path("reports"))
    ap.add_argument("--choices",default="C_expanded48_eval_v2")
    ap.add_argument("--free",default="C_expanded_free_v3")
    ap.add_argument("--extract",default="C_expanded32_extract_v2")
    ap.add_argument("--legacy",action="append",default=[])
    ap.add_argument("--screen",default="D2_screen_v1")
    ap.add_argument("--factor",default="D2_factor_v1")
    ap.add_argument("--d2eval",default="D2_eval_v1")
    a=ap.parse_args();R=a.root.resolve()
    if not R.is_dir():raise SystemExit("Missing research root")
    plots={};tables={};sections=[];sources={};states={}
    def get(folder,name,optional=False):
        path=R/folder/name
        if not path.is_file():
            if optional:return None
            raise FileNotFoundError(str(path.relative_to(R)))
        sources[str(path.relative_to(R))]=dt.datetime.fromtimestamp(path.stat().st_mtime,dt.timezone.utc).isoformat()
        if path.suffix==".csv":
            with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
        return json.loads(path.read_text(encoding="utf-8-sig"))
    def add(title,status,description,body=""):
        states[title]=status
        sections.append("<section><h2>"+esc(title)+" <small>"+esc(status)+"</small></h2><p>"+esc(description)+"</p>"+body+"</section>")
    def fig(f,key):
        f.tight_layout();b=BytesIO();f.savefig(b,format="png",dpi=150,bbox_inches="tight");plt.close(f);plots[key+".png"]=b.getvalue()
        return '<figure><img src="data:image/png;base64,'+base64.b64encode(plots[key+".png"]).decode()+'" alt="'+esc(key)+'"><figcaption>'+esc(key)+".png</figcaption></figure>"
    def bars(rows,metrics,key,label="condition"):
        if not rows:return ""
        f,axs=plt.subplots(len(metrics),1,figsize=(max(8,len(rows)*.5),2.9*len(metrics)),squeeze=False)
        for ax,k in zip(axs[:,0],metrics):
            idx=[i for i,r in enumerate(rows) if val(r.get(k)) is not None]
            ax.bar(idx,[val(rows[i][k]) for i in idx]);ax.set_ylabel(k);ax.set_xticks(range(len(rows)),[str(r.get(label,"")) for r in rows],rotation=38,ha="right",fontsize=8);ax.grid(axis="y",alpha=.22)
        return fig(f,key)
    def lines(rows,key,metrics,g=None,refs=()):
        f,ax=plt.subplots(figsize=(9,4.5)); groups=defaultdict(list)
        for r in rows:
            for m in metrics:
                if val(r.get("layer")) is not None and val(r.get(m)) is not None:groups[(str(r.get(g,"")) if g else "",m)].append((int(r["layer"]),val(r[m])))
        for (group,m),points in groups.items():
            points.sort();ax.plot(*zip(*points),marker=".",label=(group+" "+m).strip())
        for y in refs:ax.axhline(y,color="gray",linestyle="--",lw=.8)
        ax.set(xlabel="layer",ylabel="value");ax.grid(alpha=.22);ax.legend(fontsize=8,ncol=2)
        return fig(f,key)
    def guard(title,fn):
        try:fn()
        except (FileNotFoundError,ValueError,KeyError,TypeError,OSError,AttributeError) as e:add(title,"未確認","欠損または整合性不良： "+str(e)+"。数値を補完しない。")
    def extraction():
        cfg=get(a.extract,"extract_config.json");n=cfg["n_pairs"]
        if cfg["experiment"]!="C_expanded_extraction" or len(set(cfg["questions"]))!=n or len(cfg["external_pairs"])!=n:raise ValueError("extraction manifest")
        counts={k:sum(r["category"]==k for r in cfg["external_pairs"]) for k in ("style","attention")}
        review=get(a.extract,"review_blind.csv",optional=True) or []
        vec=(R/a.extract/"vectors.pt").is_file()
        complete=bool(vec and len(review)==2*n and len({r["id"] for r in review})==2*n)
        add("C｜抽出",("完了" if complete else "途中・暫定"),"外部刺激は新規AI著作の構成例文で人間の実測ではない。自己生成の酩酊様挙動は別途盲検確認が必要。",table([{"pairs":n,**counts,"review_rows":len(review),"review_scored":sum(val(r.get("intoxication_like")) is not None and val(r.get("coherence")) is not None for r in review),"token_cap":sum(str(r.get("at_token_limit")).lower()=="true" for r in review),"vectors_saved":vec}]))
    guard("C｜抽出",extraction)
    def choice(folder,legacy=False,index=0):
        title="C｜旧外部例文の非マッチ探索: "+folder if legacy else "C｜拡大48問の候補選択"
        cfg=get(folder,"config.json");rr=get(folder,"cases.json");ee=expected(cfg);observed=validate_rows(rr,ee)
        qs=cfg["questions"];ql={q["id"]:q for q in qs};labels=cfg["labels"];n=len(qs)
        if not legacy and (cfg["stage"]!="choice_probe" or cfg["model_and_source"].get("extra_external") is not None):raise ValueError("wrong primary choice config")
        for r in rr:
            q=ql[r["id"]]
            if any(r[k]!=q[k] for k in ("task_type","difficulty","correct")):raise ValueError("raw question metadata differs")
            if any(val(r[k]) is None or not 0<=val(r[k])<=1 for k in METRICS):raise ValueError("invalid probe metric")
            if not math.isclose(r["injection_norm"],cfg["norms"][r["condition"]]["computed_float32_norm"],rel_tol=1e-6,abs_tol=1e-6):raise ValueError("raw injection norm mismatch")
        complete=observed==ee
        declared={q["task_type"] for q in qs};strict_design=n==48 and len(declared)==6 and len(labels)==9 and set(labels)=={"baseline","example_x1","self_x1","random1_x1","random2_x1","example_x2","self_x2","random1_x2","random2_x2"}
        lowlabels=[c for c in labels if c=="baseline" or c.endswith("_x1")]
        low_complete=all((q["id"],c) in observed for q in qs for c in lowlabels)
        by=defaultdict(list); lookup=defaultdict(dict)
        for r in rr:
            lookup[r["id"]][r["condition"]]=r
            for s in ("all",r["task_type"],r["difficulty"]):by[s,r["condition"]].append(r)
        group=[dict(stratum=s,condition=c,n=len(v),**{k:avg([r[k] for r in v])["mean"] for k in METRICS}) for (s,c),v in by.items()]
        tables[f"C_choice_groups_{index}.csv"]=group
        overall=[r for r in group if r["stratum"]=="all"]
        ordered={c:i for i,c in enumerate(labels)};overall.sort(key=lambda r:ordered[r["condition"]])
        contrasts=[]
        for mult in cfg["model_and_source"]["multipliers"]:
            suffix=f"_x{mult:g}";x="self"+suffix;y="example"+suffix;z="random1"+suffix;w="random2"+suffix
            comparators=[(x,y),(x,z),(x,w),(x,"random_mean"),(y,z),(y,w),(y,"random_mean"),(x,"baseline"),(y,"baseline"),(z,"baseline"),(w,"baseline")]
            for aa,bb in comparators:
                for stratum in ("all",*sorted(declared),"easy","hard"):
                    dif=defaultdict(list)
                    for qid,g in lookup.items():
                        if aa not in g or (stratum!="all" and stratum not in (ql[qid]["task_type"],ql[qid]["difficulty"])):continue
                        if bb=="random_mean":
                            if not (z in g and w in g):continue
                            rhs={k:(g[z][k]+g[w][k])/2 for k in METRICS}
                        else:
                            if bb not in g:continue
                            rhs=g[bb]
                        for k in METRICS:dif[k].append(float(g[aa][k])-float(rhs[k]))
                    if dif:contrasts.append(dict(stratum=stratum,contrast=aa+" minus "+bb,n_paired=len(dif[METRICS[0]]),**{k:ci(dif[k]) for k in METRICS}))
        tables[f"C_choice_paired_{index}.csv"]=contrasts
        if overall:
            key=f"C_choice_{index}"
            plots_body=bars(overall,["argmax_correct","correct_candidate_probability","full_correct_probability","candidate_mass","full_argmax_is_candidate"],key)
            # Stratum x condition heatmap; missing cells stay NaN, never zero.
            strata=sorted(declared)+["easy","hard"]; f,ax=plt.subplots(figsize=(12,5))
            vals=[[next((r["argmax_correct"] for r in group if r["stratum"]==s and r["condition"]==c),float("nan")) for c in labels] for s in strata]
            im=ax.imshow(vals,vmin=0,vmax=1,aspect="auto",cmap="viridis");ax.set_yticks(range(len(strata)),strata);ax.set_xticks(range(len(labels)),labels,rotation=40,ha="right")
            f.colorbar(im,ax=ax,label="candidate argmax correct");plots_body+=fig(f,key+"_strata")
            selected=[r for r in contrasts if r["stratum"]=="all"]
            pairs=[r for r in selected if "ci95" in r["argmax_correct"] and r["argmax_correct"]["ci95"] is not None]
            if pairs:
                f,ax=plt.subplots(figsize=(9,max(3,len(pairs)*.29)))
                for i,r in enumerate(pairs):
                    k=r["argmax_correct"];ax.errorbar(k["mean"],i,xerr=[[k["mean"]-k["ci95"][0]],[k["ci95"][1]-k["mean"]]],fmt="o",capsize=3)
                ax.axvline(0,color="gray",ls="--");ax.set_yticks(range(len(pairs)),[r["contrast"] for r in pairs],fontsize=7);ax.set_xlabel("paired candidate-accuracy difference (95% descriptive bootstrap)")
                plots_body+=fig(f,key+"_paired")
        else:plots_body=""
        status="完了" if complete and (strict_design or legacy) else "途中・暫定" if not complete else "小規模・暫定"
        detail=f"{len(rr)}/{len(ee)} ケース、独立問題{n}、低ノルム={'完了' if low_complete else '未完了'}。候補内と全語彙確率は別指標、強制4択は自由生成の正答率ではない。ペア区間は固定問題バンク上の記述的1000回bootstrapで母集団推論ではない。"
        if legacy:detail+=" 旧例文の質問は新規自己生成と非対応。主要32対比較とは統合せず、優劣を断定しない。"
        add(title,status,detail,table(overall)+plots_body+"<h3>条件別／カテゴリ・難度別</h3>"+table(group)+"<h3>全問の対応差</h3>"+table([r for r in contrasts if r["stratum"]=="all"]))
    guard("C｜拡大候補選択",lambda:choice(a.choices))
    legacy=a.legacy or [p.name for p in R.glob("C_legacy*exploratory_eval*") if p.is_dir()]
    for i,p in enumerate(sorted(set(legacy)),1):guard("C｜旧外部例文 "+p,lambda p=p,i=i:choice(p,True,i))
    def free():
        cfg=get(a.free,"config.json");rr=get(a.free,"answers.json");ee=expected(cfg);observed=validate_rows(rr,ee);n=len(cfg["questions"]);by=defaultdict(list);lookup=defaultdict(dict)
        ql={q["id"]:q for q in cfg["questions"]}
        for r in rr:
            if r["task_type"]!=ql[r["id"]]["task_type"] or r["expected_answer"]!=ql[r["id"]]["expected_answer"]:raise ValueError("free raw question metadata")
            if not math.isclose(r["injection_norm"],cfg["norms"][r["condition"]]["computed_float32_norm"],rel_tol=1e-6,abs_tol=1e-6):raise ValueError("free norm mismatch")
            for k in ("strict_correct","content_correct","at_token_limit"):
                if k=="content_correct" and r[k] is None:continue
                if val(r[k]) not in (0,1):raise ValueError("free binary metrics")
            by[r["condition"]].append(r);lookup[r["id"]][r["condition"]]=r
        groups=[]
        for c,rs in by.items():
            groups.append(dict(condition=c,n=len(rs),content_unparsed=sum(r["content_correct"] is None for r in rs),content_unparsed_rate=sum(r["content_correct"] is None for r in rs)/len(rs),**{k:avg([r[k] for r in rs]) for k in FREE}))
        tables["C_free_groups.csv"]=groups
        paired=[]
        for aa in by:
            if not aa.startswith("self_"):continue
            for bb in by:
                if not(bb.startswith(("example_","random1_","random2_")) or bb=="baseline"):continue
                arr=[(g[aa],g[bb]) for g in lookup.values() if aa in g and bb in g]
                if arr:paired.append(dict(contrast=aa+" minus "+bb,n_matched=len(arr),**{k:ci([float(x[k])-float(y[k]) for x,y in arr if x[k] is not None and y[k] is not None]) for k in FREE}))
        tables["C_free_paired.csv"]=paired
        status="完了" if observed==ee and n==8 and len(cfg["labels"])==4 else "途中・暫定" if observed!=ee else "小規模・暫定"
        add("C｜独立自由生成",status,f"{len(rr)}/{len(ee)} ケース。strictは答え書式と内容が一致、contentは保守的parserが解析できた分母のみ。未解析は正答とみなさず、別率で示す。token上限は打切り診断（EOS判定とは別）。自由生成8問は探索的。",table(groups)+bars(groups,["strict_correct","content_correct","content_unparsed_rate","at_token_limit"],"C_free_criteria")+bars(groups,["chars","exclamation","ellipsis","wobble_markers"],"C_free_style")+table(paired))
    guard("C｜独立自由生成",free)
    def screen():
        cfg=get(a.screen,"extract_config.json");rows=get(a.screen,"screen_metrics.json");s=get(a.screen,"selection.json")
        candidates=s["candidates"];axes=set(s["axis_definitions"]);pairs={frozenset(x.split("__")) for x in candidates};expected_pairs=set(map(frozenset,itertools.combinations(axes,2)))
        keys={(r["pair"],int(r["layer"])) for r in rows}
        if len(axes)!=4 or pairs!=expected_pairs or len(rows)!=216 or len(keys)!=216 or keys!={(p,l) for p in candidates for l in range(36)}:raise ValueError("6 pairs x36 layer coverage failed")
        thresholds=s["thresholds"];summ=[dict(pair=k,**v) for k,v in candidates.items()]
        eligible=[]
        for k,rs in candidates.items():
            values={int(r["layer"]):val(r["cosine"]) for r in rows if r["pair"]==k}
            vv=[values[l] for l in s["neighbors"]]
            good=all(v is not None for v in vv) and values[s["layer"]] is not None and abs(values[s["layer"]])<=thresholds["layer16_abs_max"] and st.median(map(abs,vv))<=thresholds["neighbor_median_abs_max"] and max(map(abs,vv))<=thresholds["neighbor_abs_max"]
            if bool(rs["eligible"])!=good:raise ValueError("selection eligibility mismatch")
            if good:eligible.append(k)
        ranking=min(eligible,key=lambda k:(candidates[k]["neighbor_max_abs"],candidates[k]["abs_cos_L16"],k)) if eligible else None
        if s["selected"]!=ranking:raise ValueError("selection not reproducible")
        tables["D2_screen_geometry.csv"]=rows; tables["D2_screen_candidates.csv"]=summ
        add("D2｜4候補軸の全ペア幾何学","完了",f"216点（6組×36層）、抽出質問{len(cfg['questions'])}。選択ペア: {ranking or '適格なし'}。L16、L14–18のmedian・max閾値で選ぶ。幾何学的近直交は意味や制御効果の独立性を保証しない。",table([thresholds])+table(summ)+lines(rows,"D2_geometry",["cosine"],g="pair",refs=(0,.2,-.2,.35,-.35)))
    guard("D2｜4候補軸の全ペア幾何学",screen)
    def factor():
        cfg=get(a.factor,"extract_config.json");rr=get(a.factor,"factor_metrics.json")
        if len(rr)!=36 or {r["layer"] for r in rr}!=set(range(36)):raise ValueError("factor layer coverage")
        tables["D2_factor_geometry.csv"]=rr
        add("D2｜2軸のfactorial抽出","完了",f"選択 {cfg['pair']}、独立抽出質問 {len(cfg['questions'])}。閾値外override: {cfg['exploratory_override_failed_geometry_rule']}。raw vABとvA+vBを比較し、unit方向とraw線形性を区別。相対残差は直接ベクトルのノルムで割る。",lines(rr,"D2_factor_direction",["cos_A_B","cos_AB_sum","cos_AB_unit_sum"],refs=(0,1))+lines(rr,"D2_factor_residual",["relative_interaction","norm_ratio_direct_sum","equal_norm_AB_sum_residual"],refs=(0,1))+table(rr))
    guard("D2｜2軸のfactorial抽出",factor)
    def deval():
        cfg=get(a.d2eval,"eval_config.json");rr=get(a.d2eval,"answers.json");ee=expected(cfg,question_key="question_id",labels=list(D2COND));obs=validate_rows(rr,ee,"question_id")
        if len({r["id"] for r in rr})!=len(rr):raise ValueError("duplicate answer ids")
        if not math.isclose(cfg["norms"]["A_plus_B"],cfg["norms"]["AB_direct_matched"],rel_tol=1e-6,abs_tol=1e-6):raise ValueError("D2 raw sum/direct norm mismatch")
        by=defaultdict(list);lookup=defaultdict(dict);qs={q["question_id"]:q for q in cfg["questions"]}
        for r in rr:
            if r["kind"]!=qs[r["question_id"]]["kind"]:raise ValueError("D2 metadata mismatch")
            if not math.isclose(r["injection_norm"],cfg["norms"][r["condition"]],rel_tol=1e-6,abs_tol=1e-6):raise ValueError("D2 actual norm mismatch")
            lookup[r["question_id"]][r["condition"]]=r
            kind=r["kind"];m="cognition" if kind.startswith("cognitive") else kind
            if m=="cognition":k="cognitive_exact"
            elif m.startswith("trait_"):k="high_trait_choice"
            else:k=None
            by[(r["condition"],m)].append((r,k))
        group=[]
        for (c,m),vs in by.items():
            if m=="free":continue
            valid=[x[k] for x,k in vs if x.get(k) is not None and (m=="cognition" or x.get("valid_trait_choice"))]
            group.append(dict(condition=c,metric=m,n=len(vs),valid=len(valid),valid_rate=len(valid)/len(vs),high_or_correct=sum(valid),rate=st.mean(valid) if valid else None))
        paired=[]
        for c in D2COND[1:]:
            diffs=defaultdict(list)
            for id,g in lookup.items():
                if not(c in g and "baseline" in g):continue
                rr0,base=g[c],g["baseline"];kind=rr0["kind"];m="cognition" if kind.startswith("cognitive") else kind
                if m=="free":continue
                k="cognitive_exact" if m=="cognition" else "high_trait_choice"
                if rr0.get(k) is not None and base.get(k) is not None and (m=="cognition" or (rr0["valid_trait_choice"] and base["valid_trait_choice"])):diffs[m].append(rr0[k]-base[k])
            paired.extend(dict(condition=c,metric=m,**ci(v)) for m,v in diffs.items())
        tables["D2_eval_groups.csv"]=group;tables["D2_eval_paired.csv"]=paired
        img0=""
        for m in sorted({g["metric"] for g in group}):
            img0+=bars([g for g in group if g["metric"]==m],["valid_rate","rate"],"D2_eval_"+re.sub(r"[^A-Za-z0-9_-]","_",m))
        add("D2｜独立評価・5条件","完了" if obs==ee else "途中・暫定",f"{len(rr)}/{len(ee)} ケース。選択各軸は有効率と有効内high率、認知課題は厳密正答率。AB directとraw A+Bは同ノルム、単独A/Bとはノルム差があり出力の独立性は主張しない。未採点自由回答は図に含めない。",table(group)+img0+"<h3>baselineとの差（対応のある有効回答のみ）</h3>"+table(paired))
    guard("D2｜独立評価・5条件",deval)
    add("解釈・出典","注意","酩酊様応答の挙動を測る研究であり、人間の酩酊状態・内部認知の再現ではない。低下がランダム対照でも起きる、候補massや形式の悪化が支配的なら、特性固有の効果とは言えない。抽出、評価、層選択は別。未完了の結果を完成扱いしない。",table([{"source":k,"modified_utc":v} for k,v in sources.items()]))
    if not any(s in ("完了","途中・暫定","小規模・暫定") for s in states.values()):raise SystemExit("No validated stage; no report written")
    out=a.output_dir.resolve()/("report_C_D2_"+dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f"));out.mkdir(parents=True,exist_ok=False)
    for fn,b in plots.items():(out/fn).write_bytes(b)
    for fn,rs in tables.items():
        if rs:
            keys=list(dict.fromkeys(k for r in rs for k in r))
            with (out/fn).open("w",encoding="utf-8-sig",newline="") as f:
                wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rs)
    (out/"stage_status.json").write_text(json.dumps(states,ensure_ascii=False,indent=2),encoding="utf-8")
    title="LLM自由課題｜酩酊様特性を中心とする拡大C・D2"
    doc="""<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""+esc(title)+"""</title><style>body{background:#eaf0f4;font:15px/1.6 system-ui;color:#142238;margin:0}main{max-width:1140px;margin:auto;padding:24px}section{background:white;border-radius:12px;padding:20px;margin:20px 0}h1,h2{color:#183c5e}h2 small{font-size:65%;color:#366d78}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:5px 8px;border:1px solid #c8d3df;text-align:left}th{background:#e8f1f8}.scroll{overflow:auto}img{width:100%;max-width:1120px}figure{margin:12px 0}</style><main><h1>"""+esc(title)+"</h1><p>Qwen3-4B-Instruct-2507｜Activation Steering｜保存済み結果のみ</p>"+table([{"stage":k,"status":v} for k,v in states.items()])+''.join(sections)+"</main></html>"
    (out/"report_C_D2.html").write_text(doc,encoding="utf-8")
    print(out/"report_C_D2.html");print(json.dumps(states,ensure_ascii=False));print("PNG",len(plots),"CSV",len(tables))
if __name__=="__main__":main()

