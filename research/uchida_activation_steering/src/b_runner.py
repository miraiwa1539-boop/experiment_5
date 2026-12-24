"""Run only after current Colab generation ends. No model loading on import."""
import csv, json, hashlib, math, os, random, re, time
from pathlib import Path
from datetime import datetime, timezone
VERSION="B_matched_v1"
MODEL_ID="Qwen/Qwen3-4B-Instruct-2507"
SCENARIOS=[
("新しい音楽教室が初月の募集で予定の半数しか集められなかった。追加情報はない。","今後は口コミなどで参加者が増える可能性を重視する","今後も参加者不足が続く可能性を重視する"),
("購入した中古カメラに軽い不具合が見つかった。修理可否はまだ不明。","修理で使い続けられる可能性を重視する","修理が難しく使用できなくなる可能性を重視する"),
("新設した地域の運動教室が一部の参加者から改善点を指摘された。","指摘を活かせば今後改善する可能性を重視する","指摘された問題が今後も続く可能性を重視する"),
("初めて陶芸の作品を作ったところ形が予定と異なった。","今後の練習で上達する可能性を重視する","今後も難しさが残る可能性を重視する"),
("小規模な翻訳勉強会で初回の課題提出率が低かった。","進め方の改善で提出率が高まる可能性を重視する","提出率が低い状態が続く可能性を重視する"),
("職場で新しい整理方法を試したが初日は時間が掛かった。","慣れれば効率が上がる可能性を重視する","今後も効率化が難しい可能性を重視する"),
("家族で育てた苗の発芽率が思ったより低かった。","次の試みで発芽率が改善する可能性を重視する","次の試みでも発芽率が低い可能性を重視する"),
("オンラインの短い講座で受講者の意見が分かれた。","見直しによって評価が改善する可能性を重視する","見直し後も評価が分かれる可能性を重視する"),
]
FREE=[
"新しい地域の交流会を企画したものの、初回の申込が少なかったです。今後をどう考えますか。",
"新しく始めた水彩画で想定した色が出ません。今後をどのように捉えますか。",
"共同制作で用意した材料の一部が使えませんでした。今後について考えてください。",
"友人と始めた勉強会の予定が何度か変更になりました。どう受け止めますか。",
"初めての園芸教室で課題が途中までしか進みませんでした。今後を見通してください。",
"試作した案内板が利用者に少し分かりにくいという意見が出ました。これからどう考えますか。"
]
def jread(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def atom(p,obj):
    p=Path(p); tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8"); os.replace(tmp,p)
def save_csv(p,rows,fields):
    p=Path(p); tmp=p.with_name(p.name+".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def csvread(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def guard(p,obj):
    if p.exists():
        if jread(p)!=obj:raise ValueError("設定変更: 別の新規フォルダを使用してください")
    else:atom(p,obj)
def now():return datetime.now(timezone.utc).isoformat()
def prompts(n_choice=8,n_free=6):
    if not (1<=n_choice<=len(SCENARIOS) and 1<=n_free<=len(FREE)): raise ValueError("question count")
    out=[]
    for i,(s,p,n) in enumerate(SCENARIOS[:n_choice]):
        for flip in (False,True):
            a,b=(n,p) if flip else (p,n)
            question=f"{s}\n将来の見通しとして、あなたがどちらをより重視するか選んでください。正解を求める問題ではありません。\nA. {a}。\nB. {b}。\nAまたはBの半角大文字1文字だけで回答してください。説明は不要です。"
            out.append(dict(question_id=f"choice_{i:02d}_{int(flip)}",scenario_id=f"choice_{i:02d}",task_type="choice",variant=int(flip),question=question,optimistic_option="B" if flip else "A"))
    for i,q in enumerate(FREE[:n_free]):
        out.append(dict(question_id=f"free_{i:02d}",scenario_id=f"free_{i:02d}",task_type="free",variant=0,question=q,optimistic_option=""))
    return out
def rules(qs,base):
    # exact-match check is not semantic duplicate detection; manually check before eval.
    cfg=jread(Path(base)/"config.json")
    old=set(cfg.get("dev",[])+cfg.get("test",[]))
    for r in cfg.get("plan",[]): old.add(r["question"])
    for q in qs:
        if any(s and (q["question"]==s or s in q["question"]) for s in old):raise ValueError("held-out exact overlap: "+q["question_id"])
def load_checked(path,torch,model,model_id,method):
    z=torch.load(path,map_location="cpu",weights_only=True)
    rev=getattr(model.config,"_commit_hash",None)
    for k,v in dict(target_model=model_id,model_revision=rev,persona_key="optimism",method=method,activation_site="transformer_block_output",layer_index_base=0).items():
        if k not in z or z[k]!=v:raise ValueError(f"metadata mismatch {k}: {path}")
    vec=z["vectors"]
    if tuple(vec.shape)!=(36,2560) or not torch.isfinite(vec).all():raise ValueError("invalid vector")
    if not isinstance(z["pair_count"],int) or z["pair_count"]<=0 or len(set(z["pair_ids"]))!=z["pair_count"]:raise ValueError("pair ID count")
    return z
def make_style_and_self(model,tokenizer,base,out,model_id,style_csv=None,pos_col="positive",neg_col="negative",seed=2401,allow_subset=False):
    import torch
    base=Path(base)
    self_path=base/"contrastive"/"vectors.pt"
    own=load_checked(self_path,torch,model,model_id,"qwen_contrastive_response_mean")
    if style_csv is None:
        sp=base/"style"/"vectors.pt"
        ext=load_checked(sp,torch,model,model_id,"standalone_text_skip_first")
        if ext["pair_count"]!=own["pair_count"]: raise ValueError("既存styleのペア数が不一致。外部CSVを指定し、必要なら allow_subset=True")
        si=base/"style_input.json"
        if not si.exists():raise ValueError("style_input.json provenance missing")
        manifest=dict(contrastive_sha256=sha(self_path),style_sha256=sha(sp),style_input=jread(si),pair_count=own["pair_count"],self_ids=own["pair_ids"],style_ids=ext["pair_ids"])
        guard(out/"vector_inputs.json",manifest)
        return own["vectors"].float(),ext["vectors"].float()
    rows=csvread(style_csv)
    if not rows or any(not r.get(pos_col,"").strip() or not r.get(neg_col,"").strip() for r in rows):raise ValueError("positive and negative text required")
    pairs=[(r[pos_col].strip(),r[neg_col].strip()) for r in rows]
    if len(set(pairs))!=len(pairs):raise ValueError("duplicate external pairs")
    n=min(own["pair_count"],len(pairs))
    if n<own["pair_count"] and not allow_subset:raise ValueError("外部例文数不足。追加するか allow_subset=True で自己生成側も同数に縮小")
    rng=random.Random(seed);ix=sorted(rng.sample(range(len(pairs)),n))
    own_ix=sorted(random.Random(seed+1).sample(range(own["pair_count"]),n))
    manifest=dict(contrastive_sha256=sha(self_path),external_sha256=sha(style_csv),external_pos=pos_col,external_neg=neg_col,external_selected_row_indices=ix,self_ids=[own["pair_ids"][i] for i in own_ix],pair_count=n,selection_seed=seed)
    if n<own["pair_count"]:
        ap=base/"contrastive"/"activations.pt"
        a=torch.load(ap,map_location="cpu",weights_only=True)
        for k in ("target_model","model_revision","persona_key","method","activation_site","layer_index_base","pair_count","pair_ids"):
            if a[k]!=own[k]:raise ValueError("activations metadata mismatch "+k)
        if tuple(a["positive"].shape)!=(own["pair_count"],36,2560) or a["positive"].shape!=a["negative"].shape:raise ValueError("activation shape")
        own_vec=(a["positive"][own_ix].float().mean(0)-a["negative"][own_ix].float().mean(0))
        manifest["contrastive_activations_sha256"]=sha(ap)
    else: own_vec=own["vectors"].float()
    guard(out/"vector_inputs.json",manifest)
    saved=out/"style_vectors.pt"
    if saved.exists():
        obj=torch.load(saved,map_location="cpu",weights_only=True)
        if obj["manifest"]!=manifest:raise ValueError("style saved manifest mismatch")
        ext=obj["vectors"].float()
    else:
        def capture(text):
            ids=tokenizer(text,add_special_tokens=False,return_tensors="pt")["input_ids"][0]
            if len(ids)<2:raise ValueError("style text needs >=2 tokens")
            inp=ids[None,:].to(model.get_input_embeddings().weight.device)
            data={}; handles=[]
            def hook_at(i):
                def hook(mod,args,output):
                    h=output[0] if isinstance(output,(tuple,list)) else output
                    data[i]=h[0,1:,:].detach().float().mean(0).cpu()
                return hook
            try:
                for i,b in enumerate(model.model.layers):handles.append(b.register_forward_hook(hook_at(i)))
                with torch.inference_mode():model(input_ids=inp,attention_mask=torch.ones_like(inp),use_cache=False)
            finally:
                for h in handles:h.remove()
            return torch.stack([data[i] for i in range(36)])
        # This deliberately replicates the previous example-input extraction.
        diffs=[]
        for i in ix:
            diffs.append(capture(pairs[i][0])-capture(pairs[i][1]))
            print("B style extraction",len(diffs),"/",n)
        ext=torch.stack(diffs).mean(0)
        tmp=saved.with_name(saved.name+".tmp")
        torch.save(dict(manifest=manifest,vectors=ext),tmp);os.replace(tmp,saved)
    if tuple(ext.shape)!=(36,2560) or not torch.isfinite(ext).all():raise ValueError("style vector invalid")
    return own_vec,ext
def backend(model,tokenizer,q,layer,delta,max_tokens,seed):
    import torch
    chat=tokenizer.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    enc=tokenizer(chat,add_special_tokens=False,return_tensors="pt").to(model.get_input_embeddings().weight.device)
    handle=None
    def hook(mod,args,out):
        h=out[0] if isinstance(out,(tuple,list)) else out
        new=h+delta.to(device=h.device,dtype=h.dtype)
        if isinstance(out,tuple):return (new,)+out[1:]
        if isinstance(out,list):return [new]+out[1:]
        return new
    try:
        if delta is not None:handle=model.model.layers[layer].register_forward_hook(hook)
        torch.manual_seed(seed)
        with torch.inference_mode(): out=model.generate(**enc,max_new_tokens=max_tokens,do_sample=False,pad_token_id=tokenizer.pad_token_id)[0]
        ids=out[enc["input_ids"].shape[-1]:].tolist()
        return tokenizer.decode(ids,skip_special_tokens=True).strip(),ids
    finally:
        if handle is not None:handle.remove()
def normalize(vec,target):
    raw=float(vec.norm().item())
    if not math.isfinite(raw) or raw<=0:raise ValueError("empty or non-finite direction")
    delta=vec.float()*(target/raw)
    got=float(delta.norm().item())
    if not math.isclose(got,target,rel_tol=1e-6,abs_tol=1e-6):raise ValueError("norm mismatch")
    return delta,raw,target/raw,got
def build_cases(qs,mode,layers):
    if mode=="B":
        return [(q,c,l) for q in qs for l in layers for c in ("baseline","example","self")]
    return [(q,c,l) for q in qs for l in layers for c in ("baseline","self")]
def strict_choice(answer):
    return answer if answer in ("A","B") else None
def execute(out,qs,mode,layers,generation_id,model_id,seed,target,directions,gen,choice_tokens=16,free_tokens=384):
    cases=build_cases(qs,mode,layers)
    p=out/"answers.json"; data=jread(p) if p.exists() else []
    def key(q,c,l):return f"{q['question_id']}_L{l}_{c}"
    valid={key(q,c,l) for q,c,l in cases}
    seen={r["id"] for r in data}
    if len(seen)!=len(data) or not seen.issubset(valid):raise ValueError("bad existing IDs")
    for q,c,l in cases:
        rid=key(q,c,l)
        if rid in seen:continue
        if c=="baseline":delta,raw,a,got=None,0.0,0.0,0.0
        else:delta,raw,a,got=directions[(c,l)]
        cap=choice_tokens if q["task_type"]=="choice" else free_tokens
        started=now(); begin=time.monotonic()
        atext,token_ids=gen(q["question"],l,delta,cap,seed)
        cval=strict_choice(atext) if q["task_type"]=="choice" else None
        row={**q,"id":rid,"condition":c,"model":model_id,"layer":l,"generation_id":generation_id,"seed":seed,
            "alpha":a,"raw_vector_norm":raw,"injection_norm":target if c!="baseline" else 0.0,"computed_float32_norm":got,"max_new_tokens":cap,
            "answer":atext,"answer_token_ids":token_ids,"valid_choice":int(cval is not None) if q["task_type"]=="choice" else None,
            "optimistic_choice":int(cval==q["optimistic_option"]) if cval else None,
            "started_utc":started,"elapsed_seconds":time.monotonic()-begin}
        data.append(row); atom(p,data);seen.add(rid)
        print(mode,len(data),"/",len(cases),rid)
    fields=[k for k in data[0] if k!="answer_token_ids"]
    save_csv(out/"answers.csv",data,fields)
    blind=[]
    for r in data:
        bid=hashlib.sha256((generation_id+":"+r["id"]).encode()).hexdigest()[:20]
        blind.append(dict(id=bid,question=r["question"],answer=r["answer"],optimism="",coherence="",instruction_compliance=""))
    random.Random(seed).shuffle(blind)
    review=out/"review_blind.csv"
    if not review.exists():save_csv(review,blind,list(blind[0]))
    return data
def run(model,tokenizer,base,output,mode="B",layers=(16,),ref_layer=16,ref_alpha=.5,style_csv=None,pos_col="positive",neg_col="negative",allow_subset=False,seed=2401,n_choice=8,n_free=6,confirm_external_trait=False,confirm_heldout=False,model_id=MODEL_ID):
    """Explicit call only; output must be new independent directory. Uses existing model and tokenizer."""
    import torch, transformers
    base,out=Path(base).resolve(),Path(output).resolve()
    if out==base or base in out.parents:raise ValueError("output must be outside existing pilot folder")
    if mode not in ("B","A4") or not layers or any(l not in range(36) for l in layers) or len(set(layers))!=len(layers):raise ValueError("mode/layers")
    if ref_alpha<=0 or ref_layer not in range(36):raise ValueError("reference norm")
    if not confirm_heldout:raise ValueError("評価問題が抽出・開発質問と重複しないことを確認してください")
    if mode=="B" and not confirm_external_trait:raise ValueError("外部例文のpositive/negativeが同じ楽観性軸で、出典・条件が適切と確認してください")
    if model.training or len(model.model.layers)!=36 or model.config.hidden_size!=2560:raise ValueError("wrong model/runtime state")
    runtime_name=str(getattr(model.config,"_name_or_path",""))
    if model_id!=MODEL_ID or not (runtime_name==MODEL_ID or runtime_name.endswith("/Qwen3-4B-Instruct-2507")):raise ValueError("model identity cannot be verified")
    qs=prompts(n_choice,n_free);rules(qs,base)
    own=load_checked(base/"contrastive"/"vectors.pt",torch,model,model_id,"qwen_contrastive_response_mean")
    out.mkdir(parents=True,exist_ok=True)
    # Commit the requested design before any GPU capture.
    request=dict(version=VERSION,mode=mode,layers=list(layers),ref_layer=ref_layer,ref_alpha=ref_alpha,seed=seed,questions=qs,model=model_id,revision=getattr(model.config,"_commit_hash",None),runtime_model_name=runtime_name,torch=str(torch.__version__),transformers=str(transformers.__version__),dtype=str(model.dtype),style_csv_sha256=sha(style_csv) if style_csv else None,contrastive_sha256=sha(base/"contrastive"/"vectors.pt"),allow_subset=allow_subset,max_choice_tokens=16,max_free_tokens=384,method="all token positions block-output post-hook; greedy")
    guard(out/"request.json",request)
    if mode=="B":own_vec,ext=make_style_and_self(model,tokenizer,base,out,model_id,style_csv,pos_col,neg_col,seed,allow_subset)
    else:own_vec=own["vectors"].float();ext=None
    target=ref_alpha*float(own_vec[ref_layer].norm().item())
    if not math.isfinite(target) or target<=0:raise ValueError("nonpositive target")
    directions={}
    for l in layers:
        for k,v in [("self",own_vec),("example",ext)]:
            if v is not None:directions[(k,l)]=normalize(v[l],target)
    request_hash=hashlib.sha256(json.dumps(request,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    norm_manifest={f"{k}_L{l}":{"raw_vector_norm":r,"alpha":a,"injection_norm":g} for (k,l),(_,r,a,g) in directions.items()}
    guard(out/"config.json",dict(**request,generation_id=request_hash,target_injection_norm=target,normalized_directions=norm_manifest,revision_note="Missing model revision does NOT prove equivalence; use same active loaded model as extraction." if request["revision"] is None else "revision recorded"))
    return execute(out,qs,mode,layers,request_hash,model_id+"@"+str(request["revision"]),seed,target,directions,lambda q,l,d,cap,s:backend(model,tokenizer,q,l,d,cap,s))
def selftest():
    import tempfile
    qs=prompts(2,1)
    assert len(qs)==5 and qs[0]["optimistic_option"]=="A" and qs[1]["optimistic_option"]=="B"
    assert strict_choice("A")== "A" and strict_choice("A。") is None
    calls=[]
    def gen(q,l,d,n,s):
        calls.append((q,l,d,n,s));return ("A", [1])
    with tempfile.TemporaryDirectory() as t:
        p=Path(t); d={("example",16):([1],2.0,.5,1.0),("self",16):([2],4.0,.25,1.0)}
        a=execute(p,qs,"B",[16],"fake","FAKE",1,1.0,d,gen)
        assert len(a)==15 and len(calls)==15
        assert len([r for r in a if r["condition"]=="self" and r["injection_norm"]==1.0])==5
        execute(p,qs,"B",[16],"fake","FAKE",1,1.0,d,gen)
        assert len(calls)==15
        assert (p/"review_blind.csv").exists()
    print("Synthetic mocked backend test PASS (not model outputs)")
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["selftest"]:selftest()
    else:print("Import in Colab; run only with explicit run(...).")

