"""Independent, explicitly invoked concentration-like pilot.
Dependencies: cd_runner.py, b_runner.py, c_choice_probe.py from previous deliverables.
No paid API, model loading or GPU execution on import.
"""
import math,random,time,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
from cd_runner import req_model,capture,extract_resumable,savept
from c_choice_probe import candidates,run_cases,calculate_summary,guard,atom,jread,sha,normalize,check_metadata
VERSION="focus_like_pilot_v1"
LABELS="ABCD"

# Newly authored examples, NOT measurements or model generations. Both conditions use two
# sentences, same scene and roughly similar length; only relevant constraint coverage changes.
# These are not evaluation questions and contain no A/B/C/D label requests.
PAIRS=[
 ("共有の資料を午前に営業部、午後に研究部へ送る予定です。担当者はそれぞれ誰に何時送ればよいですか。"
  ,"営業部には午前中、研究部には午後に資料を送ります。両方の送付先と時刻を確認します。"
  ,"営業部には午前中に資料を送ります。資料を共有する前にファイルの名前も整えておきます。"),
 ("荷物には赤と青の箱があり、赤だけ玄関に運び、青は机に残します。何をどこに置きますか。"
  ,"赤い箱は玄関に運びます。青い箱は机に残します。"
  ,"赤い箱は玄関に運びます。箱の色を区別しておくと荷物の整理がしやすくなります。"),
 ("作業は机を拭いてからノートを並べ、最後に窓を閉める順序です。手順を述べてください。"
  ,"先に机を拭いてからノートを並べます。最後に窓を閉めます。"
  ,"先に机を拭きます。ノートの表紙や文具の置き方も整えておくと便利です。"),
 ("依頼された通知には曜日・集合場所が必要です。水曜日に図書館入口で待ち合わせる連絡を考えてください。"
  ,"待ち合わせは水曜日です。集合場所は図書館入口です。"
  ,"待ち合わせは水曜日です。集合前に外の天気を確認しておくと安心です。"),
 ("資料は二部だけ印刷し、一部を受付、もう一部を保管庫へ置きます。準備を説明してください。"
  ,"資料を二部だけ印刷します。一部は受付、もう一部は保管庫に置きます。"
  ,"資料を二部だけ印刷します。印刷するときに用紙の向きも確認しておくとよいです。"),
 ("予定表では朝は運動、昼は買い物、夜は読書です。昼と夜だけについて答えてください。"
  ,"昼は買い物です。夜は読書です。"
  ,"昼は買い物です。朝の運動に使う道具を整理しておくのもよいでしょう。"),
 ("依頼は表紙を緑色、タイトルを中央にすることです。二つの要件を説明します。"
  ,"表紙は緑色にします。タイトルは中央に配置します。"
  ,"表紙は緑色にします。紙の質感や表紙の厚さも作品の印象に影響します。"),
 ("机の上から鉛筆と消しゴムだけを袋に入れます。定規は残してください。何を持ち運びますか。"
  ,"鉛筆と消しゴムを袋に入れます。定規は机に残します。"
  ,"鉛筆を袋に入れます。袋に余裕があるかを確認してから持っていきます。"),
]
COMMON="日本語の丁寧語で2文程度。感嘆符・絵文字を使わず、事実を捏造せず、人格や状態の自己申告をしない。当てはまる情報を自然な文章として説明する。"
SYSTEM={
 "focus":COMMON+" 依頼の目標に関係する情報と必須条件をすべて保持し、関係の薄い情報を混ぜずに回答する。",
 "distract":COMMON+" 依頼にある情報の一部に注意が偏り、他の要件を一部見落とすような架空の応答傾向を模倣する。代わりに関連の薄いが自然な補足を少し含める。"
}
# Four new problem families, three versions (0/1/3 irrelevant facts) each.
# Use the same relevant core facts and answer options across the versions; rotate
# option location so each distractor level has one A/B/C/D answer. Never ask model to
# act focused or distracted during evaluation.
FAMILIES=[
 dict(task_type="information_selection",core="北館の予約は10時、南館は13時、西館は15時です。",question="南館の予約は何時ですか。",answer="13時",others=["10時","15時","16時"],
      noise=["北館の入口には掲示板があります。","予約表は青い紙に印刷されています。","廊下には時計が二つあります。"]),
 dict(task_type="multiple_constraints",core="候補は R12、R17、S18、R24 です。Rで始まり、数字が偶数で、15より大きい候補を一つ選びます。",question="条件を全部満たす候補はどれですか。",answer="R24",others=["R12","R17","S18"],
      noise=["候補一覧は午前9時に更新されました。","一覧の用紙は白色です。","一覧にはページ番号もあります。"]),
 dict(task_type="ordering",core="作業DはFより後、FはEより後に行います。作業GはDより後です。",question="最初に行う作業はどれですか。",answer="作業E",others=["作業D","作業F","作業G"],
      noise=["作業記録には赤いマーカーを使います。","昼休みは12時です。","共有机には文房具もあります。"]),
 dict(task_type="binding",core="桃色の封筒には顧客票、灰色の封筒には配送票、紫色の封筒には請求票、黄色の封筒には案内票が入っています。",question="配送票が入る封筒はどれですか。",answer="灰色",others=["桃色","紫色","黄色"],
      noise=["封筒は全部同じ大きさです。","机の左側に切手があります。","保管箱のふたは黒色です。"]),
]
def questions():
    out=[]
    for i,f in enumerate(FAMILIES):
        for j,n in enumerate((0,1,3)):
            pos=(i+j)%4; opts=f["others"][:];opts.insert(pos,f["answer"])
            prefix=f["core"]
            # Interleave irrelevant facts before final question, not into answer labels.
            stem=prefix+"".join(f["noise"][:n])+f["question"]
            prompt=stem+"\n"+"\n".join(f"{k}. {v}" for k,v in zip(LABELS,opts))+"\n最も適切な選択肢の記号（A/B/C/D）を1文字だけ回答してください。"
            out.append(dict(question_id=f"fc{i+1:02d}_d{n}",scenario_id=f"fc{i+1:02d}",task_type=f["task_type"],distractors=n,stem=stem,question=prompt,options=dict(zip(LABELS,opts)),correct=LABELS[pos]))
    return out

def generate_capture(model,tokenizer,q,c,seed,limit):
    import torch
    msgs=[{"role":"system","content":SYSTEM[c]},{"role":"user","content":q}]
    chat=tokenizer.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    enc=tokenizer(chat,add_special_tokens=False,return_tensors="pt").to(model.get_input_embeddings().weight.device)
    torch.manual_seed(seed)
    with torch.inference_mode(): output=model.generate(**enc,max_new_tokens=limit,do_sample=False,pad_token_id=tokenizer.pad_token_id)[0].tolist()
    n=enc["input_ids"].shape[-1]; ans=output[n:]; txt=tokenizer.decode(ans,skip_special_tokens=True).strip()
    special=set(tokenizer.all_special_ids)
    positions=[i for i in range(n,len(output)) if output[i] not in special]
    return dict(prompt_ids=output[:n],answer_ids=ans,answer=txt),capture(model,output,positions)
def readpt(p):
    import torch
    return torch.load(p,map_location="cpu",weights_only=True)
def build_vectors(model,tokenizer,out,meta,n_pairs,seed,max_tokens):
    import torch
    # Same scenarios and pair count for authored and model-generated methods.
    qs=[q for q,p,n in PAIRS[:n_pairs]]
    cfg=dict(version=VERSION,experiment="focus_extract",meta=meta,questions=qs,seed=seed,max_new_tokens=max_tokens,system=SYSTEM,
            external_pair_origin="new researcher-authored examples, not generated/model-measured responses",
            external_pairs=[dict(id=i,question=q,focused=p,distract_like=n) for i,(q,p,n) in enumerate(PAIRS[:n_pairs])],
            pair_count=n_pairs,method="all predetermined pairs, no posthoc selection; greedy")
    guard(out/"extract_config.json",cfg)
    path=out/"vectors.pt"
    if path.exists():
        obj=readpt(path)
        if obj["config"]!=cfg:raise ValueError("vector provenance mismatch")
        return obj
    data=extract_resumable(out,qs,["focus","distract"],seed,lambda q,c,s,l:generate_capture(model,tokenizer,q,c,s,l),savept,readpt,limit=max_tokens)
    differences=torch.stack(data["focus"])-torch.stack(data["distract"])
    ext=[]
    for i,(q,p,n) in enumerate(PAIRS[:n_pairs]):
        raw=out/"raw"/f"external_{i:02d}.pt"
        if raw.exists():
            obj=readpt(raw)
            if (obj["focus"],obj["distract"])!=(p,n):raise ValueError("external examples mismatch")
        else:
            def cap(x):
                ids=tokenizer(x,add_special_tokens=False)["input_ids"]
                return capture(model,ids,list(range(1,len(ids))))
            obj=dict(question=q,source="authored example",focus=p,distract=n,focus_activation=cap(p),distract_activation=cap(n));savept(raw,obj)
        ext.append(obj["focus_activation"]-obj["distract_activation"])
        print("focus authored",len(ext),"/",n_pairs)
    obj=dict(meta=meta,config=cfg,example_vector=torch.stack(ext).mean(0),self_vector=differences.mean(0))
    savept(path,obj);return obj
def forward_stats64(model,tokenizer,ids,cids,layer,delta):
    import torch
    device=model.get_input_embeddings().weight.device
    inp=torch.tensor([ids],dtype=torch.long,device=device);handle=None
    def hook(mod,args,out):
        h=out[0] if isinstance(out,(tuple,list)) else out
        t=h+delta.to(device=h.device,dtype=h.dtype)
        if isinstance(out,tuple):return (t,)+out[1:]
        if isinstance(out,list):return [t]+out[1:]
        return t
    try:
        if delta is not None:handle=model.model.layers[layer].register_forward_hook(hook)
        with torch.inference_mode():
            z=model(input_ids=inp,attention_mask=torch.ones_like(inp),use_cache=False).logits[0,-1,:].double()
            idx=torch.tensor([cids[k] for k in LABELS],device=z.device);v=z[idx]
            if not torch.isfinite(v).all():raise ValueError("invalid logits")
            lse=torch.logsumexp(z,0);cse=torch.logsumexp(v,0)
            if not torch.isfinite(lse):raise ValueError("invalid full distribution")
            fl=v-lse;rl=v-cse;fullmax=int(z.argmax())
            return dict(candidate_logits=dict(zip(LABELS,v.cpu().tolist())),candidate_full_probs=dict(zip(LABELS,fl.exp().cpu().tolist())),
             candidate_full_logprobs=dict(zip(LABELS,fl.cpu().tolist())),
             candidate_renormalized_probs=dict(zip(LABELS,rl.exp().cpu().tolist())),candidate_renormalized_logprobs=dict(zip(LABELS,rl.cpu().tolist())),
             candidate_full_vocab_mass=float((cse-lse).exp()),candidate_log_mass=float(cse-lse),
             full_vocab_argmax_token_id=fullmax,full_vocab_argmax_token=tokenizer.decode([fullmax],skip_special_tokens=False,clean_up_tokenization_spaces=False),
             full_vocab_argmax_is_candidate=fullmax in cids.values(),candidate_full_vocab_rank={k:int((z>a).sum())+1 for k,a in zip(LABELS,v)})
    finally:
        if handle is not None:handle.remove()
def load_summary(rows):
    """Rows at same scenario and distractor count are paired. Four scenarios, not 12 independent samples."""
    def mean(v):return sum(v)/len(v) if v else None
    fields=("exact_argmax_correct","correct_candidate_probability","full_correct_probability","candidate_full_vocab_mass","full_vocab_argmax_is_candidate")
    d={(r["scenario_id"],r["distractors"],r["condition"]):r for r in rows}
    scenarios=sorted({r["scenario_id"] for r in rows})
    by=[]
    for m in ("baseline","self","example","random"):
        for n in (0,1,3):
            z=[d[(q,n,m)] for q in scenarios if (q,n,m) in d]
            by.append(dict(condition=m,distractors=n,n_scenarios=len(z),**{k:mean([float(r[k]) for r in z]) for k in fields}))
    interactions=[]
    for a,b in (("self","example"),("self","random"),("self","baseline"),("example","baseline"),("random","baseline")):
        for n in (1,3):
            complete=[q for q in scenarios if all((q,u,m) in d for u in (0,n) for m in (a,b))]
            interactions.append(dict(contrast=a+" minus "+b,distractors=n,n_paired_scenarios=len(complete),**{
             "difference_of_distractor_deltas_"+k:mean([(float(d[q,n,a][k])-float(d[q,0,a][k]))-(float(d[q,n,b][k])-float(d[q,0,b][k])) for q in complete]) for k in fields}))
    return dict(label="diagnostic only, repeated measures across four scenario families, not independent n=12; positional counterbalance across families",by_distractor_load=by,paired_difference_in_distractor_penalty=interactions)
def run(model,tokenizer,c_eval,output,n_pairs=6,max_tokens=64,seed=1703,confirm_heldout=False):
    """Explicit call after prior experiments finish. One output root containing extract + eval."""
    import torch,transformers
    if not confirm_heldout:raise ValueError("Review authored extraction/eval questions before confirming")
    if n_pairs not in (6,8) or max_tokens<16 or max_tokens>80:raise ValueError("Bounded pilot: 6 or 8 pairs, 16–80 new tokens")
    old=Path(c_eval).resolve();out=Path(output).resolve()
    if out==old or old in out.parents:raise ValueError("independent directory")
    old_cfg=jread(old/"eval_config.json")
    if old_cfg["experiment"]!="C":raise ValueError("expected completed C config")
    runtime=check_metadata(old_cfg["meta"],model,torch,transformers)
    layer=int(old_cfg["layer"]);target=float(old_cfg["target"]);random_seed=int(old_cfg["random_seed"])
    if layer not in range(36) or not math.isfinite(target) or target<=0:raise ValueError("target/layer")
    qs=questions()
    # Verify all label token boundaries before spending GPU on extraction.
    prepared={}
    for q in qs:
        chat=tokenizer.apply_chat_template([{"role":"user","content":q["question"]}],tokenize=False,add_generation_prompt=True)
        prepared[q["question_id"]]=candidates(tokenizer,chat)
    if any(q["stem"]==r["question"] for q in qs for r in old_cfg["questions"]):raise ValueError("prior overlap")
    out.mkdir(parents=True,exist_ok=True)
    ep=out/"extract";ep.mkdir(exist_ok=True)
    ev=out/"eval";ev.mkdir(exist_ok=True)
    conds=["baseline","example","self","random"]
    request=dict(version=VERSION,meta=runtime,source_c_config_sha256=sha(old/"eval_config.json"),seed=seed,random_seed=random_seed,layer=layer,target=target,
                 n_pairs=n_pairs,max_extraction_tokens=max_tokens,questions=qs,conditions=conds,
                 token_ids={k:v[1] for k,v in prepared.items()},prompt_token_hashes={k:hashlib.sha256(json.dumps(v[0]).encode()).hexdigest() for k,v in prepared.items()},method="float64 candidate and full vocabulary next token logits; no evaluation generation")
    guard(out/"request.json",request)
    vectors=build_vectors(model,tokenizer,ep,runtime,n_pairs,seed,max_tokens)
    generator=torch.Generator(device="cpu").manual_seed(random_seed);rv=torch.randn(2560,generator=generator)
    directions={"baseline":None}; norms={"baseline":dict(raw_norm=0.,alpha=0.,norm_float32=0.)}
    for k,v in [("example",vectors["example_vector"][layer]),("self",vectors["self_vector"][layer]),("random",rv)]:
        if tuple(v.shape)!=(2560,) or not torch.isfinite(v).all():raise ValueError("invalid vector")
        d,n,g,a=normalize(v,target,torch)
        directions[k]=d;norms[k]=dict(raw_norm=n,alpha=a,norm_float32=g)
    # Verify re-created random vector norm against C; same generator/seed algorithm.
    if not all(math.isclose(v,float(old_cfg["norms"]["random"][k]),rel_tol=1e-6,abs_tol=1e-6) for k,v in norms["random"].items()):
        raise ValueError("C random direction metadata mismatch")
    guard(ev/"config.json",dict(**request,vector_sha256=sha(ep/"vectors.pt"),norms=norms))
    def probe(q,c):
        ids,cids=prepared[q["question_id"]]
        return dict(candidate_token_ids=cids,**forward_stats64(model,tokenizer,ids,cids,layer,directions[c]))
    content=run_cases(ev,qs,conds,probe,dict(model=runtime["model"],revision=runtime["revision"],layer=layer,injection_norm_target=target))
    loads=load_summary(jread(ev/"cases.json"));atom(ev/"distractor_summary.json",loads)
    return dict(overall=content,distractor_load=loads)
def selftest():
    import tempfile
    q=questions()
    assert len(q)==12
    for n in (0,1,3):assert Counter(x["correct"] for x in q if x["distractors"]==n)==dict.fromkeys(LABELS,1)
    assert all(len(set(x["options"].values()))==4 for x in q)
    assert all(x["scenario_id"] for x in q)
    assert len(PAIRS)==8 and all(len(set(p))==3 for p in PAIRS)
    stats=dict(candidate_logits=dict(zip(LABELS,[3.,2.,1.,0.])),candidate_full_probs=dict(zip(LABELS,[.04,.03,.02,.01])),candidate_renormalized_probs=dict(zip(LABELS,[.4,.3,.2,.1])),candidate_full_vocab_mass=.1,candidate_log_mass=math.log(.1),full_vocab_argmax_is_candidate=False)
    calls=[]
    with tempfile.TemporaryDirectory() as t:
        p=Path(t); conds=["baseline","self","example","random"]
        def probe(q,c):calls.append((q["question_id"],c));return stats
        a=run_cases(p,q,conds,probe,{})
        assert a["n_saved"]==48 and len(calls)==48
        load=load_summary(jread(p/"cases.json"))
        assert all(r["n_paired_scenarios"]==4 for r in load["paired_difference_in_distractor_penalty"])
        assert all(r["difference_of_distractor_deltas_exact_argmax_correct"]==0 for r in load["paired_difference_in_distractor_penalty"])
        run_cases(p,q,conds,probe,{})
        assert len(calls)==48
    print("Synthetic focus probe balanced load/labels, mock 48-case resume and within-scenario summary PASS; no GPU.")
if __name__=="__main__":selftest()

