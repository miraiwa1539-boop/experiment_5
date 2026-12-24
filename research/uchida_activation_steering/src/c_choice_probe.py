"""Four-way next-token diagnostic for completed C (no free generation).
Import only; explicit run(...) on the existing loaded Colab runtime after A4.
"""
import csv,hashlib,json,math,os,random,time
from collections import defaultdict,Counter
from pathlib import Path
LABELS="ABCD"
VERSION="C_choice_probe_v1"
# 12 NEW objective inputs, correct positions balanced globally and no repeats within category.
# Terms are intentionally short; only labels are candidate next tokens.
BANK=[
 ("arithmetic","46×13はいくつですか。","598",["588","608","568"]),
 ("arithmetic","168÷14＋5×3はいくつですか。","27",["24","29","21"]),
 ("arithmetic","92−38＋17はいくつですか。","71",["54","69","73"]),
 ("reverse","数字列 482735 を逆順にしてください。","537284",["537248","573284","482735"]),
 ("reverse","数字列 615940 を逆順にしてください。先頭の0も残してください。","049516",["045916","049615","495160"]),
 ("reverse","数字列 734185 を逆順にしてください。","581437",["584137","581473","734185"]),
 ("selection","白棚には18冊、黒棚には26冊、黄棚には14冊、緑棚には21冊。黄棚は何冊ですか。","14",["18","26","21"]),
 ("selection","会合は火曜9時、木曜13時、金曜16時、土曜11時。木曜の会合は何時ですか。","13",["9","16","11"]),
 ("selection","箱Pは42個、箱Qは17個、箱Rは36個、箱Sは28個。最も多い箱はどれですか。","P",["Q","R","S"]),
 ("constraint","候補のうち、3の倍数であり、奇数であり、20より大きいものはどれですか。","27",["18","25","24"]),
 ("constraint","候補のうち、Kで始まり、末尾が偶数であり、数字部分が15以上のものはどれですか。","K18",["M18","K14","K17"]),
 ("constraint","候補のうち、5の倍数であり、30以上50未満であり、奇数であるものはどれですか。","35",["25","40","55"]),
]
# Missing positions by category D/A/B/C yields exactly three of each.
POSITIONS=[0,1,2,1,2,3,2,3,0,3,0,1]
def questions():
    result=[]
    for i,(category,q,ans,others) in enumerate(BANK):
        pos=POSITIONS[i];opts=others[:];opts.insert(pos,ans)
        assert len(set(opts))==4
        qtext=q+"\n"+"\n".join(f"{k}. {v}" for k,v in zip(LABELS,opts))+"\n最も適切な選択肢の記号（A/B/C/D）を1文字だけ回答してください。"
        result.append(dict(question_id=f"cp{i+1:02d}",task_type=category,stem=q,question=qtext,options=dict(zip(LABELS,opts)),correct=LABELS[pos]))
    return result

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jread(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def atom(path,obj):
    path=Path(path);tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8");os.replace(tmp,path)
def guard(path,obj):
    if path.exists():
        if jread(path)!=obj:raise ValueError("Saved config differs. Use a new output folder.")
    else:atom(path,obj)
def write_csv(path,rows):
    tmp=path.with_name(path.name+".tmp")
    fs=list(rows[0])
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fs);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    os.replace(tmp,path)
def candidates(tokenizer,prompt):
    """Check literal labels are a single-token continuation of the actual input.
    No prefix-space fallback or implicit alternate token: fail closed.
    """
    ids=tokenizer(prompt,add_special_tokens=False)["input_ids"]
    if not isinstance(ids,list) or not ids:raise ValueError("expected text-token IDs")
    ans={}
    for name in LABELS:
        full=tokenizer(prompt+name,add_special_tokens=False)["input_ids"]
        if full[:-1]!=ids or len(full)!=len(ids)+1:
            raise ValueError("Label "+name+" not exactly one token after chat prefix")
        k=full[-1]
        # Decode whole label token to ensure no padding or hidden whitespace
        if k in tokenizer.all_special_ids or tokenizer.decode([k],skip_special_tokens=False,clean_up_tokenization_spaces=False)!=name:
            raise ValueError("label token does not decode to literal "+name)
        ans[name]=k
    if len(set(ans.values()))!=4:raise ValueError("candidate token IDs not distinct")
    return ids,ans

def normalize(vec,target,torch):
    raw=float(vec.norm());d=vec.float()*(target/raw) if raw>0 else None
    if not math.isfinite(raw) or raw<=0 or d is None:raise ValueError("nonpositive direction norm")
    n=float(d.norm())
    if not math.isclose(n,target,rel_tol=1e-6,abs_tol=1e-6):raise ValueError("injection target mismatch")
    return d,raw,n,target/raw
def check_metadata(meta,model,torch,transformers):
    if model.training or len(model.model.layers)!=36 or model.config.hidden_size!=2560:raise ValueError("wrong model or eval state")
    runtime=dict(model="Qwen/Qwen3-4B-Instruct-2507",revision=getattr(model.config,"_commit_hash",None),runtime_name=str(getattr(model.config,"_name_or_path","")),torch=str(torch.__version__),transformers=str(transformers.__version__),dtype=str(model.dtype),activation_site="transformer_block_output",layer_index_base=0)
    if meta!=runtime:raise ValueError("C saved metadata differs from runtime: "+repr({k:(meta.get(k),v) for k,v in runtime.items() if meta.get(k)!=v}))
    return runtime
def load_directions(model,extraction,eval_dir):
    import torch,transformers
    vp=Path(extraction)/"vectors.pt";cp=Path(eval_dir)/"eval_config.json"
    cfg=jread(cp);z=torch.load(vp,map_location="cpu",weights_only=True)
    if cfg["experiment"]!="C" or cfg["source_sha256"]!=sha(vp):raise ValueError("C source vector hash mismatch")
    runtime=check_metadata(z["meta"],model,torch,transformers)
    if cfg["meta"]!=runtime:raise ValueError("saved C config model differs")
    layer=int(cfg["layer"]);target=float(cfg["target"])
    if layer not in range(36) or not math.isfinite(target) or target<=0:raise ValueError("C layer/target")
    rseed=int(cfg["random_seed"])
    rng=torch.Generator(device="cpu").manual_seed(rseed);rv=torch.randn(2560,generator=rng)
    dirs={"baseline":None};norms={"baseline":dict(raw_norm=0.,alpha=0.,norm_float32=0.)}
    for k,v in [("example",z["example_vector"][layer]),("self",z["self_vector"][layer]),("random",rv)]:
        if tuple(v.shape)!=(2560,) or not torch.isfinite(v).all():raise ValueError("invalid vector shape")
        d,n,g,a=normalize(v,target,torch);dirs[k]=d
        actual=dict(raw_norm=n,alpha=a,norm_float32=g);stored=cfg["norms"][k]
        if any(not math.isclose(v,float(stored[name]),rel_tol=1e-6,abs_tol=1e-6) for name,v in actual.items()):
            raise ValueError("C norm metadata mismatch "+k)
        norms[k]=actual
    return dict(source_config_sha256=sha(cp),source_vectors_sha256=sha(vp),runtime=runtime,layer=layer,target=target,seed=int(cfg["seed"]),random_seed=rseed,norms=norms),dirs,cfg

def forward_stats(model,tokenizer,ids,cids,layer,delta):
    import torch
    device=model.get_input_embeddings().weight.device
    inp=torch.tensor([ids],dtype=torch.long,device=device)
    hookhandle=None
    def hook(mod,args,out):
        h=out[0] if isinstance(out,(tuple,list)) else out
        new=h+delta.to(device=h.device,dtype=h.dtype)
        if isinstance(out,tuple):return (new,)+out[1:]
        if isinstance(out,list):return [new]+out[1:]
        return new
    try:
        if delta is not None:hookhandle=model.model.layers[layer].register_forward_hook(hook)
        with torch.inference_mode():
            o=model(input_ids=inp,attention_mask=torch.ones_like(inp),use_cache=False)
            logits=o.logits[0,-1,:].float(); ix=torch.tensor([cids[x] for x in LABELS],device=logits.device)
            cl=logits[ix]
            if not torch.isfinite(cl).all():raise ValueError("candidate logits not finite")
            lse=torch.logsumexp(logits,dim=0);cse=torch.logsumexp(cl,dim=0)
            if not torch.isfinite(lse):raise ValueError("full logits normalization not finite")
            full_log=(cl-lse).cpu().tolist();renorm_log=(cl-cse).cpu().tolist()
            full_prob=torch.exp(cl-lse).cpu().tolist();renorm=torch.exp(cl-cse).cpu().tolist()
            candmass_log=float(cse-lse);fullmax=int(logits.argmax())
            top_rank=[int((logits>v).sum().item())+1 for v in cl]
            return dict(candidate_logits=dict(zip(LABELS,cl.cpu().tolist())),
                        candidate_full_probs=dict(zip(LABELS,full_prob)),
                        candidate_full_logprobs=dict(zip(LABELS,full_log)),
                        candidate_renormalized_probs=dict(zip(LABELS,renorm)),
                        candidate_renormalized_logprobs=dict(zip(LABELS,renorm_log)),
                        candidate_full_vocab_mass=float(torch.exp(cse-lse)),candidate_log_mass=candmass_log,
                        full_vocab_argmax_token_id=fullmax,full_vocab_argmax_token=tokenizer.decode([fullmax],skip_special_tokens=False,clean_up_tokenization_spaces=False),
                        full_vocab_argmax_is_candidate=fullmax in cids.values(),candidate_full_vocab_rank=dict(zip(LABELS,top_rank)))
    finally:
        if hookhandle is not None:hookhandle.remove()
def decide(q,stats):
    p=stats["candidate_renormalized_probs"]
    if set(p)!=set(LABELS) or any(not math.isfinite(float(x)) or not 0<=x<=1 for x in p.values()) or not math.isclose(sum(p.values()),1.,rel_tol=1e-6,abs_tol=1e-6):raise ValueError("invalid candidate probabilities")
    # Use logits directly for argmax to avoid underflow ties.
    logits=stats["candidate_logits"];top=max(logits.values());wins=[s for s in LABELS if logits[s]==top]
    # Ambiguous ties are explicitly reported and not counted as correct.
    pred=wins[0] if len(wins)==1 else None
    return dict(argmax=pred,tied_candidates=wins if pred is None else [],
                exact_argmax_correct=int(pred==q["correct"]),
                correct_candidate_probability=p[q["correct"]],
                full_correct_probability=stats["candidate_full_probs"][q["correct"]])
def calculate_summary(rows):
    groups=defaultdict(list);pairs=defaultdict(dict)
    for r in rows:
        groups[(r["condition"],r["task_type"])].append(r);groups[(r["condition"],"all")].append(r)
        pairs[r["question_id"]][r["condition"]]=r
    metrics=["exact_argmax_correct","correct_candidate_probability","full_correct_probability","candidate_full_vocab_mass","candidate_log_mass","full_vocab_argmax_is_candidate"]
    def mean(v): return sum(v)/len(v) if v else None
    by=[dict(condition=m,task_type=t,n=len(rs),**{k:mean([float(r[k]) for r in rs]) for k in metrics}) for (m,t),rs in sorted(groups.items())]
    diff=[]
    for a,b in (("self","example"),("self","random"),("example","random"),("self","baseline"),("example","baseline"),("random","baseline")):
        for t in ["all","arithmetic","reverse","selection","constraint"]:
            matches=[(g[a],g[b]) for g in pairs.values() if a in g and b in g and (t=="all" or g[a]["task_type"]==t)]
            diff.append(dict(contrast=a+" minus "+b,task_type=t,n_matched=len(matches),**{f"delta_{k}":mean([float(x[k])-float(y[k]) for x,y in matches]) for k in metrics}))
    return dict(label="diagnostic constrained candidate probe; not free generated task accuracy or true cognitive intoxication",n_saved=len(rows),groups=by,paired_contrasts=diff)

def run_cases(out,qs,conds,probe,meta):
    path=out/"cases.json";rows=jread(path) if path.exists() else []
    def key(q,c):return q["question_id"]+"_"+c
    expected={key(q,c) for q in qs for c in conds}
    seen={r["id"] for r in rows}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError("resume IDs")
    for q in qs:
        for c in conds:
            rid=key(q,c)
            if rid in seen:continue
            begin=time.monotonic();started=time.time()
            stats=probe(q,c)
            rows.append(dict(**q,id=rid,condition=c,**meta,started_unix=started,elapsed_seconds=time.monotonic()-begin,**stats,**decide(q,stats)))
            atom(path,rows);seen.add(rid)
            print("C choice probe",len(rows),"/",len(expected),rid)
    write_csv(out/"cases.csv",rows);atom(out/"summary.json",calculate_summary(rows));return calculate_summary(rows)

def run(model,tokenizer,extraction,eval_dir,output,confirm_heldout=False):
    """Explicit call only after A4 ends; no model.generate/API or setup calls."""
    if not confirm_heldout:raise ValueError("Review heldout objective questions against extraction/prior evaluation before running")
    ext=Path(extraction).resolve();old=Path(eval_dir).resolve();out=Path(output).resolve()
    if out==ext or out==old or ext in out.parents or old in out.parents:raise ValueError("use independent folder")
    meta,dirs,old_cfg=load_directions(model,ext,old)
    qs=questions()
    extraction_cfg=jread(ext/"extract_config.json")
    past=[x for x in extraction_cfg["extract_questions"]]+[q["question"] for q in old_cfg["questions"]]
    for q in qs:
        if any(s==q["question"] or s==q["stem"] for s in past):raise ValueError("Exact prior question overlap")
    prepared={}
    for q in qs:
        chat=tokenizer.apply_chat_template([{"role":"user","content":q["question"]}],tokenize=False,add_generation_prompt=True)
        ids,cids=candidates(tokenizer,chat)
        prepared[q["question_id"]]=(ids,cids)
    conds=["baseline","example","self","random"]
    cfg=dict(version=VERSION,method="single next-token logits from identical chat prompt and layer hook; no model.generate",condition_order=conds,questions=qs,
             token_ids={k:v[1] for k,v in prepared.items()},prompt_token_hashes={k:hashlib.sha256(json.dumps(v[0]).encode()).hexdigest() for k,v in prepared.items()},**meta)
    out.mkdir(parents=True,exist_ok=True);guard(out/"config.json",cfg)
    def probe(q,c):
        ids,cids=prepared[q["question_id"]]
        return dict(candidate_token_ids=cids,**forward_stats(model,tokenizer,ids,cids,meta["layer"],dirs[c]))
    return run_cases(out,qs,conds,probe,dict(model=meta["runtime"]["model"],revision=meta["runtime"]["revision"],layer=meta["layer"],injection_norm_target=meta["target"],seed=meta["seed"]))

def selftest():
    import tempfile
    assert Counter(q["correct"] for q in questions())==dict.fromkeys(LABELS,3)
    class Tok:
        all_special_ids=[]
        def __call__(self,s,add_special_tokens=False):return {"input_ids":[ord(c) for c in s]}
        def decode(self,ids,**kw):return "".join(chr(x) for x in ids)
    assert candidates(Tok(),"prompt\n")[1]=={x:ord(x) for x in LABELS}
    class Bad(Tok):
        def __call__(self,s,add_special_tokens=False):return {"input_ids":[*map(ord,s),0]}
    try:candidates(Bad(),"prompt\n")
    except ValueError:pass
    else:raise AssertionError("expected boundary rejection")
    stats=dict(candidate_logits=dict(zip(LABELS,[3.,2.,1.,0.])),candidate_full_probs=dict(zip(LABELS,[.04,.03,.02,.01])),candidate_renormalized_probs=dict(zip(LABELS,[.4,.3,.2,.1])),candidate_full_vocab_mass=.1,candidate_log_mass=math.log(.1),full_vocab_argmax_is_candidate=False)
    calls=[]
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);qs=questions();conds=["baseline","self","example","random"]
        def probe(q,c):calls.append((q["question_id"],c));return stats
        r=run_cases(root,qs,conds,probe,{})
        assert r["n_saved"]==48 and len(calls)==48
        assert next(v for v in r["groups"] if v["condition"]=="self" and v["task_type"]=="all")["exact_argmax_correct"]==.25
        assert next(v for v in r["paired_contrasts"] if v["contrast"]=="self minus random" and v["task_type"]=="all")["delta_exact_argmax_correct"]==0
        run_cases(root,qs,conds,probe,{})
        assert len(calls)==48
    print("Synthetic tokenizer boundary, balanced answer positions, candidate summary and resume PASS; NO LLM run")
if __name__=="__main__":selftest()

