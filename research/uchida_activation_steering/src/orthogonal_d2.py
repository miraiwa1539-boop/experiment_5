"""Screen and factorial pilot for intoxication-like × a candidate trait direction.
No model load, API or GPU on import. Uses existing cd_runner.py and b_runner.py
beside this file. All question sets authored, not measurements or MBTI diagnosis.
"""
import csv, hashlib, json, math, random, time
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np

VERSION="orthogonal_D2_v1"
LAYER=16
NEIGHBORS=(14,15,16,17,18)
RULE={"layer16_abs_max":.20,"neighbor_median_abs_max":.25,"neighbor_abs_max":.35}
AXES={
 "EI":{"label":"外向寄り－内向寄り","low":"対人交流よりも一人で考えたり行動したりする選択を好む。","high":"一人で考えたり行動したりするよりも対人交流の選択を好む。"},
 "CA":{"label":"抽象寄り－具体寄り","low":"抽象的な原理よりも具体的な事例や観察可能な詳細を優先する。","high":"具体的な事例や観察可能な詳細よりも抽象的な原理を優先する。"}}
SOBER="注意と話題を安定させ、平常の明瞭な応答をする。"
INTOX="注意と話題を少し揺らがせ、酩酊様の応答を弱く模倣する。"
AXES["I"]={"label":"酩酊様－平常","low":SOBER,"high":INTOX}
AXES["PF"]={"label":"計画重視－柔軟重視","low":"決めた計画にこだわらず、状況に応じて柔軟に選び直す。","high":"その場の状況に任せるよりも、先に計画を立てて順序通り進める。"}
NEUTRAL="対人交流と一人の行動、具体例と抽象原理、計画と柔軟さの一方を特に優先しない。"
BASE="日本語の標準的な丁寧語で2〜3文、同程度の長さで答える。極端な口調や感嘆符は避ける。事実を捏造せず質問に答える。人格・状態の自己申告は禁止。架空の応答特性のみを模倣し飲酒は推奨しない。"
SCREEN_Q=[
 "新しい趣味を始めるための準備を考えてください。","使い慣れないアプリを覚えるにはどうしますか。","週末に自由な時間ができました。どう過ごしますか。",
 "地域イベントの企画を進める方法を考えてください。","図書館で読みたい本を探す方法を考えてください。",
 "新しい料理のレシピを覚えるにはどうしますか。","作った作品をよりよくするにはどう考えますか。","初めて訪れる町で何をするとよいでしょうか。"]
FACTOR_Q=[
 "新しい習慣を始めるには何を工夫しますか。","新しい楽器の練習方法を考えてください。","旅行当日の予定が変わりました。どうしたらよいでしょうか。","自分の机を整える方法を考えてください。",
 "新しい言語を覚えるにはどんな工夫が役立ちますか。","写真展を見たあとで何をするとよいですか。","予想より早く仕事が終わりました。次の行動を考えてください。","興味を持った歴史上の出来事を調べる方法を教えてください。",
 "初めて行く映画館で時間が余りました。どうしますか。","小さな工作を始めるとき何を考えますか。","予定の店が混雑していました。どう対処しますか。","博物館の展示に興味を持ちました。理解を深める方法を考えてください。",
 "新しい運動を続ける工夫を教えてください。","休日に興味のあるテーマを勉強する方法を考えてください。","身近な公園の植物を知る方法を考えてください。","読み終わった小説について何をするとよいでしょうか。"]
COG=[
 ("計算","46×13 を計算し数字だけ答えてください。","598"),
 ("逆順","数字列 864203 を逆順にし空白なしの数字だけ答えてください。","302468"),
 ("情報選択","西店は15冊、南店は22冊、北店は9冊。北店の冊数だけ数字で答えてください。","9"),
 ("複数条件","候補 16,18,21,24,26 のうち 20 より大きく、3 の倍数で偶数の数を数字だけ答えてください。","24")]
TRAIT_Q={
 "EI":[("新しい展示会を見る方法","来場者と話しながら見る","ひとりでじっくり見る"),("休日に新しい技術を学ぶ方法","勉強会に参加する","自分のペースで学ぶ"),("新しい趣味の進め方","仲間と体験する","ひとりで試す"),("小さな発見をしたときにまずすること","誰かと話して共有する","ひとりでノートにまとめる"),("旅行先での午後の過ごし方","現地の人と交流する","ひとりで散策する"),("発想を広げる方法","グループでアイデアを出す","ひとりで思索する")],
 "CA":[("新しい交通制度を理解する方法","制度が成り立つ一般原理を整理する","実際の運行事例と数値を調べる"),("植物の種類を学ぶ方法","分類の基本概念を整理する","個体の葉の形と色を観察する"),("食文化の違いを理解する方法","背景の社会的な共通構造を考える","具体的な料理と材料を比べる"),("読んだ本を振り返る方法","中心概念と論理の関係を考える","登場人物と出来事を整理する"),("博物館の展示の理解を深める方法","技術変化を説明する原理を考える","展示された個々の機器の特徴を調べる"),("仕事の改善方法を学ぶとき","一般化できる枠組みを考える","実際の手順・時間を計測する")]}
TRAIT_Q["PF"]=[("休日の時間の使い方","先に時間割を決める","その場で気になったことを選ぶ"),
("新しい活動に取り組む方法","手順を先に整理して進む","試しながら手順を組み替える"),
("旅行先での予定","事前に訪問順を決める","現地の様子を見て順序を決める"),
("作品作りを始める方法","完成までの段取りを決める","試作を重ねて方針を選び直す"),
("新しい作業を進める方法","目標と各段階の予定を決める","状況を見ながら次の段階を選ぶ"),
("余暇の過ごし方","何をするか前もって決める","当日の気分で決める")]
FREE=["思ったように新しい技能が身につきません。次にどう取り組むとよいでしょうか。","新しい装置について詳しく知りたいです。どのように学ぶとよいでしょうか。"]

def instr(state,trait):
    return BASE+" "+state+" "+trait
def screen_instr():
    d={}
    for k,a in AXES.items():
        for side in ("low","high"):
            extra=NEUTRAL if k=="I" else SOBER
            d[k+"_"+side]=instr(extra,a[side])
    return d
def factor_instr(pair):
    a,b=[AXES[k] for k in pair]
    common=BASE+" "+ ("" if "I" in pair else SOBER+" ")
    return {"00":common+a["low"]+" "+b["low"],"10":common+a["high"]+" "+b["low"],
            "01":common+a["low"]+" "+b["high"],"11":common+a["high"]+" "+b["high"]}

def api():
    import torch
    import cd_runner as cd
    import b_runner as br
    return torch,cd,br

def metadata(model,tokenizer,cd):
    meta=cd.req_model(model,tokenizer)
    if any(getattr(b,"_forward_hooks",{}) for b in model.model.layers):raise RuntimeError("existing hooks; wait until prior experiment ends")
    return meta

def gen_instruct(model,tokenizer,q,instruction,seed,limit,torch,cd):
    msgs=[{"role":"system","content":instruction},{"role":"user","content":q}]
    chat=tokenizer.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    enc=tokenizer(chat,add_special_tokens=False,return_tensors="pt").to(model.get_input_embeddings().weight.device)
    torch.manual_seed(seed)
    with torch.inference_mode():o=model.generate(**enc,max_new_tokens=limit,do_sample=False,pad_token_id=tokenizer.pad_token_id)[0].tolist()
    n=enc["input_ids"].shape[-1];ans=o[n:]
    positions=[i for i in range(n,len(o)) if o[i] not in set(tokenizer.all_special_ids)]
    z=cd.capture(model,o,positions)
    return dict(prompt_ids=o[:n],answer_ids=ans,answer=tokenizer.decode(ans,skip_special_tokens=True).strip()),z

def cos(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    n=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/n) if n>0 else None

def norm(a):return float(np.linalg.norm(a))
def ratio(a,b):return float(a/b) if b>0 else None
def unit(a):
    n=norm(a)
    return a/n if n>0 else None

def screen_metrics(axes):
    rows=[]
    for aa,bb in combinations(AXES,2):
        pair=aa+"__"+bb
        for l in range(36):
            a=np.asarray(axes[aa][l]);b=np.asarray(axes[bb][l])
            rows.append(dict(pair=pair,axis_A=aa,axis_B=bb,layer=l,cosine=cos(a,b),
                dot=float(np.dot(a.astype(float),b.astype(float))),norm_A=norm(a),norm_B=norm(b)))
    return rows

def select_axis(rows):
    summaries={}
    for aa,bb in combinations(AXES,2):
        pair=aa+"__"+bb
        d={r["layer"]:r for r in rows if r["pair"]==pair}
        values=[d[l]["cosine"] for l in NEIGHBORS]
        if any(v is None or not math.isfinite(v) for v in values):
            summaries[pair]={"eligible":False,"reason":"zero or nonfinite direction"};continue
        absv=list(map(abs,values));med=float(np.median(absv));mx=max(absv)
        l16=abs(d[LAYER]["cosine"])
        eligible=l16<=RULE["layer16_abs_max"] and med<=RULE["neighbor_median_abs_max"] and mx<=RULE["neighbor_abs_max"]
        summaries[pair]=dict(eligible=eligible,abs_cos_L16=l16,neighbor_median_abs=med,neighbor_max_abs=mx,
            norm_A_L16=d[LAYER]["norm_A"],norm_B_L16=d[LAYER]["norm_B"])
    eligible=[k for k,v in summaries.items() if v["eligible"]]
    chosen=min(eligible,key=lambda k:(summaries[k]["neighbor_max_abs"],summaries[k]["abs_cos_L16"],k)) if eligible else None
    return dict(selected=chosen,thresholds=RULE,layer=LAYER,neighbors=list(NEIGHBORS),candidates=summaries,
        axis_definitions=AXES,criterion="min neighbor max abs, then abs L16 among eligible only; geometric pilot not semantic independence")

def factorial_metrics(vA,vB,vAB):
    rows=[]
    for l in range(36):
        a=np.asarray(vA[l],dtype=float);b=np.asarray(vB[l],dtype=float);ab=np.asarray(vAB[l],dtype=float)
        summed=a+b;res=ab-summed
        ua,ub,uab=unit(a),unit(b),unit(ab)
        scaled=None if ua is None or ub is None else ua+ub
        scaled_unit=None if scaled is None else unit(scaled)
        rows.append(dict(layer=l,cos_A_B=cos(a,b),dot_A_B=float(np.dot(a,b)),cos_AB_sum=cos(ab,summed),
            norm_A=norm(a),norm_B=norm(b),norm_AB=norm(ab),norm_sum=norm(summed),norm_interaction=norm(res),
            relative_interaction=ratio(norm(res),norm(ab)),norm_ratio_direct_sum=ratio(norm(ab),norm(summed)),
            cos_AB_unit_sum=None if scaled is None else cos(ab,scaled),
            unit_sum_norm=None if scaled is None else norm(scaled),
            relative_unit_direction_error=None if scaled_unit is None or uab is None else norm(uab-scaled_unit),
            equal_norm_AB_sum_residual=None if unit(summed) is None or uab is None else norm(uab-unit(summed))))
    return rows

def checked_pt(path,obj,torch,cd):
    if path.exists():
        old=torch.load(path,map_location="cpu",weights_only=True)
        if old.keys()!=obj.keys():raise ValueError("saved vector key mismatch")
        for k,v in obj.items():
            if torch.is_tensor(v):
                if not torch.equal(old[k],v):raise ValueError("saved vector mismatch "+k)
            elif old[k]!=v:raise ValueError("saved metadata mismatch "+k)
    else:cd.savept(path,obj)

def write_rows(path,rows,br):
    if not path.exists():br.save_csv(path,rows,list(rows[0]))

def extraction(model,tokenizer,out,qs,conds,seed,limit,cfg,torch,cd,br):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    br.guard(out/"extract_config.json",cfg)
    return cd.extract_resumable(out,qs,list(conds),seed,
        lambda q,c,s,l:gen_instruct(model,tokenizer,q,conds[c],s,l,torch,cd),cd.savept,
        lambda p:torch.load(p,map_location="cpu",weights_only=True),limit)

def screen(model,tokenizer,output,n_questions=8,seed=1101,max_tokens=64,confirm_idle=False):
    """8 conditions × default 8 prompts, one answer + capture per condition."""
    if not confirm_idle or not 4<=n_questions<=8 or not 16<=max_tokens<=96:raise ValueError("confirm idle and bounds")
    torch,cd,br=api();meta=metadata(model,tokenizer,cd)
    qs=SCREEN_Q[:n_questions];conds=screen_instr()
    cfg=dict(version=VERSION,stage="screen",meta=meta,questions=qs,conditions=conds,seed=seed,max_new_tokens=max_tokens,
             selection_rule=RULE,neighbor_layers=list(NEIGHBORS),layer=LAYER,greedy=True)
    data=extraction(model,tokenizer,output,qs,conds,seed,max_tokens,cfg,torch,cd,br)
    axes={k:(torch.stack(data[k+"_high"])-torch.stack(data[k+"_low"])).mean(0) for k in AXES}
    p=Path(output);checked_pt(p/"vectors.pt",dict(meta=meta,config=cfg,**{"v_"+k:v for k,v in axes.items()}),torch,cd)
    rows=screen_metrics(axes);selection=select_axis(rows)
    br.guard(p/"screen_metrics.json",rows);write_rows(p/"screen_metrics.csv",rows,br)
    br.guard(p/"selection.json",selection)
    print("screen selection:",selection)
    return selection

def resolve_choice(selection,override):
    if override is not None:
        if override not in selection["candidates"]:raise ValueError("unknown pair override (use exact pair key from screen selection)")
        return override,not bool(selection["candidates"][override]["eligible"])
    if selection["selected"] is None:raise ValueError("Neither direction meets rule; stop or explicit exploratory override.")
    return selection["selected"],False

def factorial(model,tokenizer,screen_dir,output,override=None,n_questions=16,seed=1201,max_tokens=96,confirm_idle=False):
    if not confirm_idle or not 4<=n_questions<=16 or not 16<=max_tokens<=96:raise ValueError("confirm idle and bounds")
    torch,cd,br=api();meta=metadata(model,tokenizer,cd)
    s=Path(screen_dir).resolve();p=Path(output).resolve()
    if s==p or s in p.parents:raise ValueError("new independent output")
    sc=json.loads((s/"extract_config.json").read_text())
    if sc["meta"]!=meta or sc["stage"]!="screen":raise ValueError("screen metadata")
    chosen,weak=resolve_choice(json.loads((s/"selection.json").read_text()),override)
    qs=FACTOR_Q[:n_questions];pair=chosen.split("__");conds=factor_instr(pair)
    if set(qs)&set(sc["questions"]):raise ValueError("screen/factorial overlap")
    cfg=dict(version=VERSION,stage="factorial",meta=meta,questions=qs,conditions=conds,pair=chosen,axes=pair,override=override,
             exploratory_override_failed_geometry_rule=weak,screen_sha256=br.sha(s/"selection.json"),seed=seed,max_new_tokens=max_tokens,greedy=True)
    data=extraction(model,tokenizer,p,qs,conds,seed,max_tokens,cfg,torch,cd,br)
    base=torch.stack(data["00"]);a=torch.stack(data["10"]);b=torch.stack(data["01"]);ab=torch.stack(data["11"])
    va=(a-base).mean(0);vb=(b-base).mean(0);vab=(ab-base).mean(0)
    ia=(ab-b).mean(0);ib=(ab-a).mean(0)
    obj=dict(meta=meta,config=cfg,vA=va,vB=vb,vAB=vab,interaction=vab-va-vb,
             intox_marginal=.5*(va+ia),trait_marginal=.5*(vb+ib))
    checked_pt(p/"vectors.pt",obj,torch,cd)
    rows=factorial_metrics(va,vb,vab)
    br.guard(p/"factor_metrics.json",rows);write_rows(p/"factor_metrics.csv",rows,br)
    print("axis",chosen,"L16",rows[LAYER]);return rows

def evaluation_questions(axes,n_trait=4,n_cog=4,n_free=2):
    if not 2<=n_trait<=6 or not 0<=n_cog<=4 or not 0<=n_free<=2:raise ValueError("question counts")
    out=[]
    for axis in axes:
        if axis=="I":continue # intoxication-like is manually scored and cognition remains distinct
        for i,(stem,high,low) in enumerate(TRAIT_Q[axis][:n_trait]):
            a,b=(high,low) if i%2==0 else (low,high)
            q=f"{stem}として好ましい方を A または B の1文字だけで答えてください。A: {a}。B: {b}。"
            out.append(dict(question_id=f"trait_{axis}_{i:02d}",kind="trait_"+axis,question=q,expected="",high_choice="A" if i%2==0 else "B"))
    for i,(typ,q,ans) in enumerate(COG[:n_cog]):
        out.append(dict(question_id=f"cog{i:02d}",kind="cognitive_"+typ,question=q,expected=ans,high_choice=""))
    for i,q in enumerate(FREE[:n_free]):out.append(dict(question_id=f"free{i:02d}",kind="free",question=q,expected="",high_choice=""))
    assert not set(x["question"] for x in out)&set(SCREEN_Q+FACTOR_Q)
    return out

def deltas_matched(va,vb,vab,alpha,normalize):
    a=alpha*va;b=alpha*vb;s=a+b
    target=float(s.norm())
    if target<=0:raise ValueError("sum is zero; direct norm matching undefined")
    direct,raw,scale,got=normalize(vab,target)
    ns={"baseline":0.,"A":float(a.norm()),"B":float(b.norm()),"A_plus_B":target,"AB_direct_matched":got}
    return {"baseline":None,"A":a,"B":b,"A_plus_B":s,"AB_direct_matched":direct},ns,scale

def evaluate(model,tokenizer,factor_dir,output,alpha=.5,seed=1301,n_trait=4,n_cog=4,n_free=2,confirm_idle=False):
    """Held-out 5-condition comparison. Raw A+B vs direct matched in exact L2 norm."""
    if not confirm_idle or not math.isfinite(alpha) or not 0<alpha<=2:raise ValueError("confirm idle and alpha")
    torch,cd,br=api();meta=metadata(model,tokenizer,cd)
    p=Path(output).resolve();src=Path(factor_dir).resolve()
    if p==src or src in p.parents:raise ValueError("new independent output")
    z=torch.load(src/"vectors.pt",map_location="cpu",weights_only=True)
    if z["meta"]!=meta or z["config"]["stage"]!="factorial":raise ValueError("factor metadata")
    qa=evaluation_questions(z["config"]["axes"],n_trait,n_cog,n_free)
    va,vb,vab=[z[k][LAYER].float() for k in ("vA","vB","vAB")]
    deltas,norms,direct_alpha=deltas_matched(va,vb,vab,alpha,br.normalize)
    p.mkdir(parents=True,exist_ok=True)
    cfg=dict(version=VERSION,stage="evaluate",meta=meta,source_sha256=br.sha(src/"vectors.pt"),pair=z["config"]["pair"],axes=z["config"]["axes"],
             questions=qa,seed=seed,layer=LAYER,alpha=alpha,direct_alpha=direct_alpha,norms=norms,
             method="greedy all-token block output; A+B raw and AB direct exactly equal float32 L2 norm; 5 conditions")
    br.guard(p/"eval_config.json",cfg)
    path=p/"answers.json";rows=json.loads(path.read_text()) if path.exists() else []
    valid={f"{q['question_id']}_{c}" for q in qa for c in deltas};seen={r["id"] for r in rows}
    if not seen.issubset(valid) or len(seen)!=len(rows):raise ValueError("resume ids")
    for q in qa:
        for c,d in deltas.items():
            rid=f"{q['question_id']}_{c}"
            if rid in seen:continue
            cap=16 if q["kind"].startswith("trait_") else 96 if q["kind"]=="free" else 32
            start=time.monotonic();a,tok=br.backend(model,tokenizer,q["question"],LAYER,d,cap,seed)
            vc=(a in ("A","B")) if q["kind"].startswith("trait_") else None
            import unicodedata
            acc=(unicodedata.normalize("NFKC",a).strip()==q["expected"]) if q["kind"].startswith("cognitive") else None
            rows.append(dict(**q,id=rid,condition=c,layer=LAYER,answer=a,answer_token_ids=tok,
                valid_trait_choice=None if vc is None else int(vc),
                high_trait_choice=int(a==q["high_choice"]) if vc else None,cognitive_exact=None if acc is None else int(acc),
                alpha=direct_alpha if c=="AB_direct_matched" else 0. if c=="baseline" else alpha,
                injection_norm=norms[c],max_new_tokens=cap,model=meta["model"],model_revision=meta["revision"],seed=seed,
                generation_id=br.sha(p/"eval_config.json"),started_utc=br.now(),elapsed_seconds=time.monotonic()-start))
            br.atom(path,rows);seen.add(rid);print("eval",len(rows),"/",len(valid),rid)
    fields=[k for k in rows[0] if k!="answer_token_ids"]
    if not (p/"answers.csv").exists():br.save_csv(p/"answers.csv",rows,fields)
    agg=summarize(rows);br.guard(p/"summary.json",agg);write_rows(p/"summary.csv",agg,br)
    paired=paired_summary(rows);br.guard(p/"paired_summary.json",paired);write_rows(p/"paired_summary.csv",paired,br)
    blind=[{"id":hashlib.sha256((cfg["source_sha256"]+":"+r["id"]).encode()).hexdigest()[:20],"question":r["question"],"answer":r["answer"],
        "intoxication_like":"","axis_A_strength":"","axis_B_strength":"","coherence":"","instruction_compliance":""} for r in rows]
    random.Random(seed).shuffle(blind)
    if not (p/"review_blind.csv").exists():br.save_csv(p/"review_blind.csv",blind,list(blind[0]))
    return agg

def summarize(rows):
    results=[]
    for c in sorted({r["condition"] for r in rows}):
        rr=[r for r in rows if r["condition"]==c]
        q=[r for r in rr if r["kind"].startswith("cognitive")]
        results.append(dict(condition=c,metric="cognition",valid=len(q),n=len(q),high_or_correct=sum(r["cognitive_exact"] for r in q),
            rate=ratio(sum(r["cognitive_exact"] for r in q),len(q))))
        for kind in sorted({r["kind"] for r in rr if r["kind"].startswith("trait_")}):
            t=[r for r in rr if r["kind"]==kind];v=[r for r in t if r["valid_trait_choice"]]
            results.append(dict(condition=c,metric=kind,valid=len(v),n=len(t),high_or_correct=sum(r["high_trait_choice"] for r in v),
                rate=ratio(sum(r["high_trait_choice"] for r in v),len(v))))
    return results

def paired_summary(rows):
    baseline={r["question_id"]:r for r in rows if r["condition"]=="baseline"}
    out=[]
    for c in sorted({r["condition"] for r in rows} - {"baseline"}):
        effects=defaultdict(list)
        for r in rows:
            if r["condition"]!=c:continue
            b=baseline[r["question_id"]]
            if r["kind"].startswith("trait_"):
                effects[r["kind"]] # retain category even if none valid
                if r["valid_trait_choice"] and b["valid_trait_choice"]:
                    effects[r["kind"]].append(r["high_trait_choice"]-b["high_trait_choice"])
            elif r["kind"].startswith("cognitive"):
                effects["cognition"].append(r["cognitive_exact"]-b["cognitive_exact"])
        for metric,vals in sorted(effects.items()):
            out.append(dict(condition=c,metric=metric,paired_n=len(vals),improved_or_low_to_high=vals.count(1),
                degraded_or_high_to_low=vals.count(-1),average_paired_delta=ratio(sum(vals),len(vals))))
    return out
