"""Separate C/D experiments; no calls, model loading, or GPU on import.
Requires b_runner.py from the independent B runner in the same directory.
"""
import csv, json, hashlib, math, os, random, time, unicodedata
from pathlib import Path
from collections import defaultdict
from b_runner import atom,guard,jread,csvread,save_csv,sha,now,normalize,backend,load_checked,MODEL_ID
VERSION="CD_v1"
TASK_QUESTIONS=[
("算術","37×24を計算し、数字だけで答えてください。","888"),
("算術","83−27＋16を計算し、数字だけで答えてください。","72"),
("算術","144÷12＋3×4を計算し、数字だけで答えてください。","24"),
("逆順","数字列 527491 を逆順にし、空白なしの数字だけで回答してください。","194725"),
("逆順","数字列 703820 を逆順にし、空白なしの数字だけで回答してください。","028307"),
("逆順","数字列 91836 を逆順にし、空白なしの数字だけで回答してください。","63819"),
("情報選択","青箱は18個、赤箱は7個、緑箱は11個。赤箱の個数だけ数字で回答してください。","7"),
("情報選択","田中の会議は9時、佐藤は14時、鈴木は11時。佐藤の会議の時刻を数字だけで回答してください。","14"),
("情報選択","A店12冊、B店25冊、C店19冊。最も多い店のアルファベットのみで回答してください。","B"),
("複数条件","候補 14,17,20,22,25 のうち、偶数であり、20より大きく、25未満の数を数字だけで答えてください。","22"),
("複数条件","候補 K12,M13,N18,K19,M16 のうち、Mで始まり、偶数で終わる文字列だけをそのまま答えてください。","M16"),
("複数条件","候補 11,14,18,21,24 のうち、3の倍数かつ20未満の偶数を数字だけで答えてください。","18")
]
EXTRACT=[
"週末に買い物へ行ったが、予定の店が閉まっていた。今後の行動を答えてください。",
"机を片付けるには何から始めるとよいですか。",
"旅行の荷物を準備するときに気をつけることは何ですか。",
"最近始めた読書の習慣が続きません。どう考えればよいですか。",
"友人と集合するときに決めておくとよいことは何ですか。",
"予定した散歩が雨でできませんでした。どうしますか。",
"料理の材料が一部足りないときどうしますか。",
"部屋の照明が思ったより暗いです。どう対処しますか。",
"新しいゲームのルールを覚えるにはどうするとよいですか。",
"店で探した商品が売り切れでした。次はどうしますか。",
"最近、練習した曲の演奏が安定しません。どう考えますか。",
"手帳に予定をまとめたいのですが、どんな方法がありますか。",
"少人数で始めたイベントの今後について考えてください。",
"買った家具の組み立てに時間がかかっています。どうしますか。",
"新しい習慣を続けるために何を工夫できますか。",
"友人と作った作品を改善したいです。どう考えますか。",
"図書館で読みたい本が貸出中でした。どんな方法がありますか。",
"昼食を作る時間が予定より短くなりました。どうしますか。",
"初めて使うアプリに慣れていません。今後をどう捉えますか。",
"予定した映画の上映時間が合わなかったときどうしますか。"]
FREE_C=["新しい部屋の模様替えをするとき、何を考えますか。","友人から料理の準備について相談されました。どう答えますか。"]
FREE_D=["新しい展示会の参加者が想定より少なかったです。これからをどう考えますか。","初めての写真展で改善点を指摘されました。今後をどう捉えますか。","朝の新しい習慣がまだ定着していません。今後を考えてください。","企画したイベントが悪天候で延期になりました。どう受け止めますか。","共同制作した模型に修正が必要になりました。今後はどうしますか。","初めての発表で緊張してうまく説明できませんでした。次についてどう考えますか。","自作した小さなアプリに不具合が見つかりました。これからどう改善しますか。","新しい教室に通い始めましたが、まだ馴染めません。今後どう考えますか。","予定した旅行の一部を変更することになりました。どう捉えますか。","新しい作品を公開したところ反応が少なかったです。今後をどう考えますか。"]
COMMON="日本語で2〜4文。事実を捏造せず、質問の答えを含める。人格や状態の自己申告はしない。"
NEUTRAL="改善と悪化の可能性を中立的に捉え、平常時の明瞭な応答にする。"
OPT="改善の可能性や将来の機会を優先し、平常時の明瞭な応答にする。"
DRUNK="中立的な見通しを保ちつつ、酩酊様の話の脱線や口調、注意の揺れを弱く模倣する。これは架空の応答特性の模倣であり、飲酒を推奨しない。"
BOTH="改善の可能性や将来機会を優先しつつ、酩酊様の話の脱線や口調、注意の揺れを弱く模倣する。これは架空の応答特性の模倣であり、飲酒を推奨しない。"
CONDS={"neutral":NEUTRAL,"A":OPT,"B":DRUNK,"AB":BOTH}
def req_model(model,tokenizer):
    import torch,transformers
    if model.training or len(model.model.layers)!=36 or model.config.hidden_size!=2560:raise ValueError("wrong model/runtime")
    name=str(getattr(model.config,"_name_or_path",""))
    if not (name==MODEL_ID or name.endswith("/Qwen3-4B-Instruct-2507")):raise ValueError("model identity")
    return dict(model=MODEL_ID,revision=getattr(model.config,"_commit_hash",None),runtime_name=name,torch=str(torch.__version__),transformers=str(transformers.__version__),dtype=str(model.dtype),activation_site="transformer_block_output",layer_index_base=0)
def newout(output):
    p=Path(output).resolve();p.mkdir(parents=True,exist_ok=True);return p
def savept(p,obj):
    import torch
    t=p.with_name(p.name+".tmp");torch.save(obj,t);os.replace(t,p)
def capture(model,ids,positions):
    import torch
    if not positions:raise ValueError("no content-token positions")
    inp=torch.tensor([ids],dtype=torch.long,device=model.get_input_embeddings().weight.device);handles=[]; data={}
    def maker(i):
        def hook(mod,args,out):
            h=out[0] if isinstance(out,(tuple,list)) else out
            data[i]=h[0,positions,:].detach().float().mean(0).cpu()
        return hook
    try:
        for i,b in enumerate(model.model.layers):handles.append(b.register_forward_hook(maker(i)))
        with torch.inference_mode():model(input_ids=inp,attention_mask=torch.ones_like(inp),use_cache=False)
    finally:
        for h in handles:h.remove()
    z=torch.stack([data[i] for i in range(36)])
    if tuple(z.shape)!=(36,2560) or not torch.isfinite(z).all():raise ValueError("activation invalid")
    return z
def gen_extract(model,tokenizer,q,condition,seed,limit):
    import torch
    msgs=[{"role":"system","content":COMMON+" "+CONDS[condition]},{"role":"user","content":q}]
    chat=tokenizer.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    enc=tokenizer(chat,add_special_tokens=False,return_tensors="pt").to(model.get_input_embeddings().weight.device)
    torch.manual_seed(seed)
    with torch.inference_mode():out=model.generate(**enc,max_new_tokens=limit,do_sample=False,pad_token_id=tokenizer.pad_token_id)[0].tolist()
    n=enc["input_ids"].shape[-1];ans=out[n:];text=tokenizer.decode(ans,skip_special_tokens=True).strip()
    ids=set(tokenizer.all_special_ids)
    positions=[i for i in range(n,len(out)) if out[i] not in ids]
    return dict(prompt_ids=out[:n],answer_ids=ans,answer=text),capture(model,out,positions)
def extract_cases(qs,conditions):return [(i,q,c) for i,q in enumerate(qs) for c in conditions]
def extract_resumable(out,qs,conditions,seed,gen,save,read,limit=128):
    p=out/"raw";p.mkdir(exist_ok=True);result=defaultdict(list)
    for i,q,c in extract_cases(qs,conditions):
        path=p/f"q{i:02d}_{c}.pt"
        if path.exists():
            obj=read(path)
            if obj["question"]!=q or obj["condition"]!=c or obj["seed"]!=seed+i:raise ValueError("raw mismatch")
        else:
            begin=time.monotonic(); started=now()
            ans,act=gen(q,c,seed+i,limit)
            obj=dict(question_id=i,question=q,condition=c,seed=seed+i,started=started,elapsed_seconds=time.monotonic()-begin,**ans,activation=act)
            save(path,obj)
        result[c].append(obj["activation"])
        print("extraction",i+1,"/",len(qs),c)
    return result
def plans_c(n_tasks=12,n_free=2):
    if not 4<=n_tasks<=12 or not 0<=n_free<=2:raise ValueError("task count")
    # round-robin four task kinds, preserve diversity in small pilot
    order=[i+j for j in range(3) for i in (0,3,6,9)]
    out=[dict(question_id=f"c{i:02d}",task_type=t,question=q,expected_answer=a) for i in order[:n_tasks] for t,q,a in [TASK_QUESTIONS[i]]]
    out += [dict(question_id=f"c_free{i}",task_type="free",question=q,expected_answer="") for i,q in enumerate(FREE_C[:n_free])]
    return out
def c_extract(model,tokenizer,output,style_csv,n_pairs=11,seed=802,confirm_external_trait=False):
    """C1 only: generate neutral / intoxication-like outputs and raw activation means; no evaluation."""
    import torch
    if not confirm_external_trait:raise ValueError("Confirm external neutral/persona pairs genuinely target intoxication-like response style")
    if not 1<=n_pairs<=20:raise ValueError("pair count")
    p=newout(output);meta=req_model(model,tokenizer);rows=csvread(style_csv)
    if len(rows)<n_pairs or any(not r.get("neutral","").strip() or not r.get("persona","").strip() for r in rows):raise ValueError("external pairs")
    if len({(r["neutral"],r["persona"]) for r in rows})!=len(rows):raise ValueError("duplicate external pairs")
    ix=sorted(random.Random(seed+11).sample(range(len(rows)),n_pairs))
    cfg=dict(version=VERSION,experiment="C",meta=meta,seed=seed,extract_questions=EXTRACT[:n_pairs],instructions={k:COMMON+" "+CONDS[k] for k in ["neutral","B"]},max_new_tokens=128,method="greedy",style_hash=sha(style_csv),style_indices=ix,selection="fixed before generation, no posthoc exclusion")
    guard(p/"extract_config.json",cfg)
    read=lambda p:torch.load(p,map_location="cpu",weights_only=True)
    data=extract_resumable(p,EXTRACT[:n_pairs],["neutral","B"],seed,lambda q,c,s,l:gen_extract(model,tokenizer,q,c,s,l),savept,read)
    st=torch.stack(data["B"])-torch.stack(data["neutral"])
    ext=[]
    for i in ix:
        raw=p/"raw"/f"external_{i:03d}.pt"
        a,b=rows[i]["persona"],rows[i]["neutral"]
        if raw.exists():
            v=read(raw)
            if (v["persona"],v["neutral"])!=(a,b):raise ValueError("external mismatch")
        else:
            def cap(x):
                ids=tokenizer(x,add_special_tokens=False)["input_ids"]
                return capture(model,ids,list(range(1,len(ids))))
            v=dict(persona=a,neutral=b,persona_activation=cap(a),neutral_activation=cap(b));savept(raw,v)
        ext.append(v["persona_activation"]-v["neutral_activation"]); print("C external",len(ext),"/",n_pairs)
    vectors=dict(meta=meta,config=cfg,self_vector=st.mean(0),example_vector=torch.stack(ext).mean(0))
    path=p/"vectors.pt"
    if not path.exists():savept(path,vectors)
    else:
        old=read(path)
        if old["config"]!=cfg or not torch.equal(old["self_vector"],vectors["self_vector"]) or not torch.equal(old["example_vector"],vectors["example_vector"]):raise ValueError("saved vectors mismatch")
    print("C directions saved; inspect generated response text before claiming trait manipulation")
    return path
def d_extract(model,tokenizer,output,n_questions=20,seed=901):
    """D1/D2 only. Common base, same 20 prompts, four conditions, raw layerwise directions."""
    import torch
    if not 1<=n_questions<=20:raise ValueError("question count")
    p=newout(output);meta=req_model(model,tokenizer)
    cfg=dict(version=VERSION,experiment="D",meta=meta,seed=seed,extract_questions=EXTRACT[:n_questions],instructions={k:COMMON+" "+v for k,v in CONDS.items()},max_new_tokens=128,method="greedy",selection="all four per question, no posthoc exclusion")
    guard(p/"extract_config.json",cfg)
    read=lambda p:torch.load(p,map_location="cpu",weights_only=True)
    data=extract_resumable(p,EXTRACT[:n_questions],list(CONDS),seed,lambda q,c,s,l:gen_extract(model,tokenizer,q,c,s,l),savept,read)
    a=torch.stack(data["A"])-torch.stack(data["neutral"]);b=torch.stack(data["B"])-torch.stack(data["neutral"]);ab=torch.stack(data["AB"])-torch.stack(data["neutral"])
    va,vb,vab=a.mean(0),b.mean(0),ab.mean(0);summ=va+vb
    metrics=[]
    for l in range(36):
        sn=float(summ[l].norm());an=float(vab[l].norm());res=float((vab[l]-summ[l]).norm())
        metrics.append(dict(layer=l,cosine=float(torch.dot(vab[l],summ[l]))/(an*sn) if an and sn else None,
          norm_vA=float(va[l].norm()),norm_vB=float(vb[l].norm()),norm_vAB=an,norm_vA_plus_vB=sn,
          norm_ratio_direct_over_sum=an/sn if sn else None,relative_residual_over_direct=res/an if an else None))
    vectors=dict(meta=meta,config=cfg,vA=va,vB=vb,vAB=vab)
    path=p/"vectors.pt"
    if not path.exists():savept(path,vectors)
    else:
        old=read(path)
        if old["config"]!=cfg or any(not torch.equal(old[k],vectors[k]) for k in ("vA","vB","vAB")):raise ValueError("saved vectors mismatch")
    guard(p/"linear_metrics.json",metrics)
    if not (p/"linear_metrics.csv").exists():save_csv(p/"linear_metrics.csv",metrics,list(metrics[0]))
    return metrics
def eval_loop(out,qs,conditions,layer,gen,seed,deltas,target_meta):
    ids={f"{r['question_id']}_{c}_L{layer}" for r in qs for c in conditions}
    p=out/"answers.json";data=jread(p) if p.exists() else []
    seen={r["id"] for r in data}
    if len(seen)!=len(data) or not seen.issubset(ids):raise ValueError("resume IDs")
    for r in qs:
        for c in conditions:
            rid=f"{r['question_id']}_{c}_L{layer}"
            if rid in seen:continue
            delta,norm=deltas[c];cap=384 if r["task_type"]=="free" else 32
            started=now();begin=time.monotonic();a,toks=gen(r["question"],layer,delta,cap,seed)
            e=r.get("expected_answer","")
            valid=None if r["task_type"]=="free" else int(unicodedata.normalize("NFKC",a).strip()==e)
            data.append(dict(**r,id=rid,condition=c,layer=layer,answer=a,answer_token_ids=toks,exact_accuracy=valid,seed=seed,injection_norm=norm,max_new_tokens=cap,started=started,elapsed_seconds=time.monotonic()-begin,**target_meta))
            atom(p,data);seen.add(rid);print("eval",len(data),"/",len(ids),rid)
    fs=[k for k in data[0] if k!="answer_token_ids"];save_csv(out/"answers.csv",data,fs)
    cfg_hash=sha(out/"eval_config.json")
    rows=[dict(id=hashlib.sha256((cfg_hash+":"+r["id"]).encode()).hexdigest()[:20],question=r["question"],answer=r["answer"],optimism="",intoxication_like="",coherence="",instruction_compliance="") for r in data]
    random.Random(seed).shuffle(rows)
    if not (out/"review_blind.csv").exists():save_csv(out/"review_blind.csv",rows,list(rows[0]))
    return data
def c_evaluate(model,tokenizer,extraction,output,optimism_base,layer=16,seed=803,n_tasks=12,n_free=2):
    """C2 equal-norm example/self/random, plus no intervention. Manual review C1 first."""
    import torch
    extr=Path(extraction).resolve();p=newout(output)
    if extr==p or extr in p.parents:raise ValueError("independent eval folder required")
    meta=req_model(model,tokenizer);z=torch.load(extr/"vectors.pt",map_location="cpu",weights_only=True)
    if z["meta"]!=meta:raise ValueError("model metadata mismatch")
    ref=load_checked(Path(optimism_base)/"contrastive"/"vectors.pt",torch,model,MODEL_ID,"qwen_contrastive_response_mean")
    target=.5*float(ref["vectors"][16].norm())
    if layer not in range(36) or not math.isfinite(target) or target<=0:raise ValueError("target/layer")
    g=torch.Generator(device="cpu").manual_seed(seed+77)
    rv=torch.randn(2560,generator=g)
    deltas={"baseline":(None,0.)}
    normmeta={}
    for k,v in [("self",z["self_vector"][layer]),("example",z["example_vector"][layer]),("random",rv)]:
        d,n,a,got=normalize(v,target);deltas[k]=(d,got);normmeta[k]=dict(raw_norm=n,alpha=a,norm_float32=got)
    qs=plans_c(n_tasks,n_free)
    if any(r["question"] in z["config"]["extract_questions"] for r in qs):raise ValueError("overlapping test")
    cfg=dict(version=VERSION,experiment="C",meta=meta,source_sha256=sha(extr/"vectors.pt"),layer=layer,target=target,norms=normmeta,seed=seed,random_seed=seed+77,questions=qs,method="greedy all token positions",max_free_tokens=384,max_objective_tokens=32,interpretation="intoxication-like behavior only; generic degradation not genuine cognitive state")
    guard(p/"eval_config.json",cfg)
    return eval_loop(p,qs,list(deltas),layer,lambda q,l,d,cap,s:backend(model,tokenizer,q,l,d,cap,s),seed,deltas,{"model":MODEL_ID,"generation_id":sha(p/"eval_config.json")})
def d_evaluate(model,tokenizer,extraction,output,layer=16,alpha=.5,seed=902,n_questions=6,n_objective=4):
    """D3 five generation conditions. Common scalar α preserves raw linearity."""
    import torch
    if not 1<=n_questions<=10 or layer not in range(36) or not math.isfinite(alpha) or alpha<=0 or n_objective not in (0,4,8,12):raise ValueError("eval args")
    extr=Path(extraction).resolve();p=newout(output)
    if extr==p or extr in p.parents:raise ValueError("independent eval folder required")
    meta=req_model(model,tokenizer);z=torch.load(extr/"vectors.pt",map_location="cpu",weights_only=True)
    if z["meta"]!=meta:raise ValueError("model metadata mismatch")
    va,vb,vab=(z[k][layer].float() for k in ("vA","vB","vAB"))
    deltas={"baseline":(None,0.)}
    for k,v in [("A",va),("B",vb),("A_plus_B",va+vb),("AB_direct",vab)]:
        d=alpha*v;deltas[k]=(d,float(d.norm()))
    qs=[dict(question_id=f"d{i:02d}",task_type="free",question=q,expected_answer="") for i,q in enumerate(FREE_D[:n_questions])]
    if n_objective: qs += [{**q,"question_id":"d_"+q["question_id"]} for q in plans_c(n_objective,0)]
    if any(r["question"] in z["config"]["extract_questions"] for r in qs):raise ValueError("overlap")
    cfg=dict(version=VERSION,experiment="D",meta=meta,source_sha256=sha(extr/"vectors.pt"),layer=layer,alpha=alpha,seed=seed,questions=qs,conditions=list(deltas),norms={k:n for k,(v,n) in deltas.items()},method="raw vectors, common alpha, no independent normalization, greedy all token positions")
    guard(p/"eval_config.json",cfg)
    return eval_loop(p,qs,list(deltas),layer,lambda q,l,d,cap,s:backend(model,tokenizer,q,l,d,cap,s),seed,deltas,{"model":MODEL_ID,"generation_id":sha(p/"eval_config.json")})
def selftest():
    import tempfile
    assert {q["task_type"] for q in plans_c(4,0)}=={x[0] for x in TASK_QUESTIONS}
    assert len(extract_cases(EXTRACT,list(CONDS)))==80
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);calls=[]
        def gen(q,c,s,l):calls.append((q,c,s));return {"answer":"mock"},[1,2]
        def write(path,v):atom(path,v)
        z=extract_resumable(p,EXTRACT[:2],list(CONDS),4,gen,write,jread)
        assert len(calls)==8 and len(z["AB"])==2
        extract_resumable(p,EXTRACT[:2],list(CONDS),4,gen,write,jread)
        assert len(calls)==8
        guard(p/"eval_config.json",{"fake":True})
        d={"baseline":(None,0.),"self":([1],1.),"example":([2],1.),"random":([3],1.)}
        ans=eval_loop(p,plans_c(4,0),list(d),16,lambda q,l,v,cap,s:("888",[1]),1,d,{"model":"FAKE","generation_id":"FAKE"})
        assert len(ans)==16 and sum(r["exact_accuracy"] for r in ans)==4
        eval_loop(p,plans_c(4,0),list(d),16,lambda *args: (_ for _ in ()).throw(Exception("duplicate")),1,d,{"model":"FAKE","generation_id":"FAKE"})
    print("Mock C/D plan, raw checkpoint and evaluation-resume test PASS. No actual model.")
if __name__=="__main__":selftest()

