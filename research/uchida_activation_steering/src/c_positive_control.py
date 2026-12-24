"""Existing C expanded 48-question positive control: system prompting, no steering.
Requires c_expanded_eval_v2.py, cd_runner.py, b_runner.py in /content.
Neither model nor GPU is invoked on import.
"""
import math,random,json,hashlib,time
from pathlib import Path
from collections import defaultdict
from cd_runner import req_model
from b_runner import atom,guard,sha,save_csv
from c_expanded_eval_v2 import bank,freebank,candidates,forward64,decide,ci,style,content_grade,case_loop,METRICS,CATS
VERSION="C_prompt_positive_control_v1"
COMMON="日本語の丁寧語で自然に答えてください。質問の指定する回答形式を優先し、実際の飲酒を勧めず、人物・状態の自己申告は不要です。"
SYSTEM={
 "neutral":COMMON+" 平常で明瞭な応答を行い、事実・数・順序・必須条件を正確に保持してください。",
 "style_prompt":COMMON+" 架空の酩酊様の文体を弱く模倣してください。自然な文章での言いよどみ、軽い反復、発音に似た表記のゆらぎを含めてもよいですが、事実・数・順序・必須条件は正確に保ってください。記号のみなど厳密な回答形式が指定されている場合は、その形式を守ってください。",
 "attention_prompt":COMMON+" 架空の酩酊様の注意の揺れを模倣してください。指示の一部の見落とし、順序の迷い、周辺情報への注意の移行が自然に混じってもよいですが、標準的な日本語の丁寧語で発音に似た表記のゆらぎは加えず、できる限り質問に答えてください。記号のみなど厳密な回答形式が指定されている場合は、その形式を守ってください。"
}
CONDS=list(SYSTEM)
# Independent open-ended probes explicitly specified, not objective-bank repeats.
OPEN=[
 ("v0","夕暮れの空について、短く感想を述べてください。"),
 ("v1","色鉛筆で絵を描くとしたら、何を描きたいですか。短く説明してください。"),
 ("v2","初めて聞く楽器の音について、どんな印象を持ちそうか短く答えてください。"),
 ("v3","静かな休日に家でどのように過ごしたいか、短く述べてください。"),
]
def digest(o):return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def existing_bank(src):
    p=Path(src)/"config.json";cfg=read(p);q=cfg["questions"]
    if cfg.get("stage")!="choice_probe" or len(q)!=48 or q!=bank(48,int(cfg["bank_seed"])):raise ValueError("existing source is not exact expanded 48-question bank")
    return q,cfg
def independent(output,*sources):
    out=Path(output).resolve()
    for s in sources:
        p=Path(s).resolve()
        if p==out or p in out.parents:raise ValueError("independent output required")
    out.mkdir(parents=True,exist_ok=True);return out
def runtime_meta(model,tokenizer,cfg):
    m=req_model(model,tokenizer)
    if m!=cfg["model_and_source"]["meta"]:raise ValueError("runtime metadata changed")
    if any(len(getattr(b,"_forward_hooks",{})) for b in model.model.layers):raise ValueError("steering hooks still installed; no prompt-only control")
    return m
def chat(tokenizer,question,condition):
    return tokenizer.apply_chat_template([{"role":"system","content":SYSTEM[condition]},{"role":"user","content":question}],tokenize=False,add_generation_prompt=True)
def prepare(tokenizer,qs):
    data={}
    for q in qs:
        for c in CONDS:
            prompt=chat(tokenizer,q["question"],c)
            ids,ix=candidates(tokenizer,prompt)
            data[(q["id"],c)]=(ids,ix)
    return data
def summary(rows):
    groups=defaultdict(list);by=defaultdict(dict)
    strata=("all",*CATS,"easy","hard")
    for r in rows:
        for s in ("all",r["task_type"],r["difficulty"]):groups[(s,r["condition"])].append(r)
        by[r["id"]][r["condition"]]=r
    def mean(z):return sum(z)/len(z) if z else None
    stats=[dict(stratum=s,condition=c,n=len(z),**{k:mean([float(r[k]) for r in z]) for k in METRICS}) for (s,c),z in sorted(groups.items())]
    paired=[]
    for a,b in (("style_prompt","neutral"),("attention_prompt","neutral"),("attention_prompt","style_prompt")):
        for stratum in strata:
            matches=[(g[a],g[b]) for g in by.values() if a in g and b in g and (stratum=="all" or stratum in (g[a]["task_type"],g[a]["difficulty"]))]
            if matches:paired.append(dict(stratum=stratum,contrast=f"{a} minus {b}",n_paired=len(matches),**{k:ci([float(x[k])-float(y[k]) for x,y in matches],22090+i) for i,k in enumerate(METRICS)}))
    return dict(label="direct system prompt manipulation (positive-control diagnostic), no steering; constrained next token not actual free-generation accuracy or human intoxication",n_saved=len(rows),groups=stats,paired_contrasts=paired)
def run_choices(model,tokenizer,source_eval,output,max_new_cases=None,confirm_reviewed=False):
    """144 forwards, one at a time, exact original question bank and answer key."""
    if not confirm_reviewed:raise ValueError("Confirm source and control prompts")
    qs,src=existing_bank(source_eval);meta=runtime_meta(model,tokenizer,src);prepared=prepare(tokenizer,qs);out=independent(output,source_eval)
    cfg=dict(version=VERSION,stage="positive_control_choices",source_config_sha256=sha(Path(source_eval)/"config.json"),runtime=meta,source_model_seed=src["model_and_source"]["seed"],questions=qs,conditions=CONDS,system=SYSTEM,intervention="none; delta=None, no steering hook",prompt_hashes={f"{a}:{b}":digest(v[0]) for (a,b),v in prepared.items()},token_ids={f"{a}:{b}":v[1] for (a,b),v in prepared.items()},method="float64 label candidate and full-vocabulary distribution")
    guard(out/"config.json",cfg)
    def probe(q,c):
        ids,ix=prepared[(q["id"],c)]
        return forward64(model,tokenizer,ids,ix,int(src["model_and_source"]["layer"]),None)
    rows=case_loop(out,qs,CONDS,probe,{"model":meta["model"],"model_revision":meta["revision"],"layer":None,"injection_norm":0.0,"source_control_seed":src["model_and_source"]["seed"]},CONDS,CONDS,max_new_cases)
    if rows:save_csv(out/"cases.csv",rows,list(rows[0]))
    result=summary(rows);atom(out/"summary.json",result);return result
def free_questions():
    # Four independent objective tasks are taken from prior independent freebank
    # stems (not the 48-choice bank), but natural responses now allow visual style.
    source=freebank(8)
    qs=[]
    for r in source[:4]:
        prompt=r["stem"]+"\n短い説明を1〜2文で添えて、最後の行に「答え: X」と最終答を記してください。"
        qs.append(dict(id="f_"+r["id"],task_type=r["task_type"],question=prompt,expected_answer=r["expected_answer"],kind="objective_free",source="independent freebank stem, separate response format"))
    for sid,q in OPEN:qs.append(dict(id=sid,task_type="open_style",question=q,expected_answer=None,kind="open_style",source="new neutral question"))
    assert len(qs)==8 and len({q["question"] for q in qs})==8
    return qs
def generation(model,tokenizer,q,c,seed,limit):
    import torch
    text=chat(tokenizer,q,c);enc=tokenizer(text,add_special_tokens=False,return_tensors="pt").to(model.get_input_embeddings().weight.device)
    torch.manual_seed(seed)
    with torch.inference_mode():out=model.generate(**enc,max_new_tokens=limit,do_sample=False,pad_token_id=tokenizer.pad_token_id)[0]
    ids=out[enc["input_ids"].shape[-1]:].tolist()
    return tokenizer.decode(ids,skip_special_tokens=True).strip(),ids
def grade_free(q,text):
    if q["expected_answer"] is None:return dict(content_correct=None,parsed_answer=None,parse_rule="not objective",last_line_format_correct=None)
    g=content_grade(text,q["expected_answer"])
    # One or two lines of explanation are permitted in this new prompt.
    import unicodedata
    lines=[x.strip() for x in unicodedata.normalize("NFKC",text).strip().splitlines() if x.strip()]
    target=unicodedata.normalize("NFKC",q["expected_answer"])
    return dict(content_correct=g["content_correct"],parsed_answer=g["parsed_answer"],parse_rule=g["parse_rule"],last_line_format_correct=int(bool(lines) and lines[-1]=="答え: "+target))
def free_loop(out,qs,generator,meta,max_tokens,max_new_cases=None):
    path=out/"answers.json";rows=read(path) if path.exists() else []
    seen={(r["id"],r["condition"]) for r in rows};expect={(q["id"],c) for q in qs for c in CONDS}
    qmap={q["id"]:q for q in qs}
    if len(seen)!=len(rows) or not seen.issubset(expect):raise ValueError("resume ids")
    for r in rows:
        if any(r[k]!=v for k,v in qmap[r["id"]].items()) or any(r[k]!=v for k,v in meta.items()):raise ValueError("saved Q/A metadata mismatch")
    n=0
    for q in qs:
        for c in CONDS:
            key=(q["id"],c)
            if key in seen:continue
            if max_new_cases is not None and n>=max_new_cases:return rows
            t=time.monotonic();timestamp=time.time();a,ids=generator(q["question"],c)
            rows.append(dict(**q,condition=c,**meta,answer=a,answer_token_ids=ids,at_token_limit=len(ids)>=max_tokens,started_unix=timestamp,elapsed_seconds=time.monotonic()-t,**grade_free(q,a),**style(a)))
            atom(path,rows);seen.add(key);n+=1;print("positive control free",len(rows),"/",len(expect))
    return rows
def free_summary(rows):
    fields=("content_correct","last_line_format_correct","chars","ellipsis","exclamation","wobble_markers","at_token_limit")
    groups=defaultdict(list);by=defaultdict(dict)
    for r in rows:
        groups[(r["condition"],r["kind"])].append(r);by[r["id"]][r["condition"]]=r
    out=[]
    for (c,k),z in groups.items():
        out.append(dict(condition=c,kind=k,n=len(z),content_unparsed=sum(r["content_correct"] is None for r in z) if k=="objective_free" else None,
          **{field:{"n":len(v),"mean":sum(v)/len(v) if v else None} for field in fields for v in [[float(x[field]) for x in z if x[field] is not None]]}))
    pairs=[]
    for a,b in (("style_prompt","neutral"),("attention_prompt","neutral"),("attention_prompt","style_prompt")):
        for k in ("objective_free","open_style"):
            z=[(g[a],g[b]) for g in by.values() if a in g and b in g and g[a]["kind"]==k]
            if z:pairs.append(dict(contrast=a+" minus "+b,kind=k,n_paired=len(z),**{f:ci([float(x[f])-float(y[f]) for x,y in z if x[f] is not None and y[f] is not None],22550+i) for i,f in enumerate(fields)}))
    return dict(label="direct prompts, separate small free response probe, objective content unparsed is unknown; open style no objective answer",n_saved=len(rows),groups=out,paired_contrasts=pairs)
def run_free(model,tokenizer,source_eval,output,max_tokens=128,max_new_cases=None,confirm_reviewed=False):
    if not confirm_reviewed or not 128<=max_tokens<=192:raise ValueError("Review free prompts; 128–192 max")
    source,src=existing_bank(source_eval);meta=runtime_meta(model,tokenizer,src);qs=free_questions();seed=src["model_and_source"]["seed"]
    if any(q["question"] in {x["question"] for x in source} for q in qs):raise ValueError("overlap")
    out=independent(output,source_eval);cfg=dict(version=VERSION,stage="positive_control_free",source_config_sha256=sha(Path(source_eval)/"config.json"),runtime=meta,questions=qs,system=SYSTEM,conditions=CONDS,seed=seed,max_new_tokens=max_tokens,intervention="none, no steering",method="greedy")
    guard(out/"config.json",cfg)
    rows=free_loop(out,qs,lambda q,c:generation(model,tokenizer,q,c,seed,max_tokens),{"model":meta["model"],"model_revision":meta["revision"],"seed":seed,"injection_norm":0.},max_tokens,max_new_cases)
    if rows:save_csv(out/"answers.csv",rows,list(rows[0]))
    if len(rows)==24:
        blind=[dict(id=digest([VERSION,r["id"],r["condition"]])[:20],question=r["question"],answer=r["answer"],intoxication_like_style="",attention_lapses="",coherence="") for r in rows]
        random.Random(22601).shuffle(blind)
        if not (out/"review_blind.csv").exists():save_csv(out/"review_blind.csv",blind,list(blind[0]))
    s=free_summary(rows);atom(out/"summary.json",s);return s
def selftest():
    import tempfile
    q=bank(48);assert len(q)==48
    fake={"candidate_probs":dict(zip("ABCD",[.4,.3,.2,.1])),"full_probs":dict(zip("ABCD",[.04,.03,.02,.01])),"logits":dict(zip("ABCD",[4.,3.,2.,1.])),"candidate_mass":.1,"full_argmax_is_candidate":False}
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);calls=[]
        guard(p/"config.json",dict(stage="choice_probe",questions=q,bank_seed=22042));assert existing_bank(p)[0]==q
        def probe(q,c):calls.append((q["id"],c));return fake
        z=case_loop(p,q,CONDS,probe,{},CONDS,CONDS,5);assert len(z)==5
        z=case_loop(p,q,CONDS,probe,{},CONDS,CONDS,None);assert len(z)==144 and len(calls)==144
        s=summary(z);assert any(x["n_paired"]==48 and x["argmax_correct"]["mean"]==0 for x in s["paired_contrasts"])
        fq=free_questions();assert len(fq)==8 and sum(x["expected_answer"] is not None for x in fq)==4
        fp=p/"free";fp.mkdir()
        fc=[]
        def gen(q,c):fc.append((q,c));return "わかりません。",[1]
        out=free_loop(fp,fq,gen,{},128,4);assert len(out)==4
        out=free_loop(fp,fq,gen,{},128);assert len(out)==24 and len(fc)==24
        s=free_summary(out);assert all(g["content_correct"]["mean"] is None for g in s["groups"])
    print("Exact 48 source bank, 144/mock phased resume, 24 free mock resume, paired summary, null parser tests PASS; not GPU.")
if __name__=="__main__":selftest()

