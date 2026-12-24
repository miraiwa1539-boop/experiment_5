"""Expanded C objective/free evaluation. Stage runs explicitly on existing Qwen only."""
import json,csv,hashlib,os,math,random,re,time,unicodedata,itertools
from pathlib import Path
from collections import defaultdict,Counter
from b_runner import guard,atom,save_csv,sha,backend
from cd_runner import req_model
VERSION="C_expanded_eval_v1"
LABELS="ABCD"
CATS=("arithmetic","reverse_sequence","selection_distractors","multiple_constraints","logical_sequence","attention_count")
METRICS=("argmax_correct","correct_candidate_probability","full_correct_probability","candidate_mass","full_argmax_is_candidate")
def mean(x):return sum(x)/len(x) if x else None
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def numwrong(v):
    return [str(v+d) for d in (-2,1,3)]
def choose_nums(r,n,lo=11,hi=100):
    return r.sample(range(lo,hi),n)
def build_stem(cat,hard,r):
    if cat=="arithmetic":
        a,b,c=choose_nums(r,3,12,73)
        if hard:
            q=f"({a}＋{b})×3−{c} を計算してください。";v=(a+b)*3-c
        else:q=f"{a}＋{b}−{c} を計算してください。";v=a+b-c
        return q,str(v),numwrong(v)
    if cat=="reverse_sequence":
        n=8 if hard else 4; seq=list(map(str,r.sample(range(10),n)))
        answer="".join(seq[::-1]);wrong=["".join(seq),"".join(seq[::-1][1:]+seq[::-1][:1]),"".join(seq[1::-1]+seq[:1:-1])]
        assert answer==''.join(reversed(seq))
        if len(set([answer]+wrong))!=4:
            alt=seq[::-1];alt[0],alt[1]=alt[1],alt[0];wrong[-1]="".join(alt)
        return "数字列 "+"".join(seq)+" を逆順にしてください。先頭の0も残します。",answer,wrong
    if cat=="selection_distractors":
        ids=r.sample(["北棟","南棟","東棟","西棟","中央棟","新棟","別棟","研究棟","交流棟"],7 if hard else 4)
        vals=choose_nums(r,len(ids),11,90);mapping=dict(zip(ids,vals));idx=r.randrange(len(ids));target=ids[idx]
        noise="。受付の用紙は白く、掲示板は玄関横にあり、担当者の名札は青色です" if hard else ""
        q="各棟の参加者数: "+"、".join(f"{k}{v}人" for k,v in mapping.items())+noise+f"。{target}の参加者数を数字で答えてください。"
        return q,str(mapping[target]),[str(x) for x in vals if x!=mapping[target]][:3]
    if cat=="multiple_constraints":
        tag=r.choice("KMRST");other=r.choice([x for x in "KMRST" if x!=tag])
        if hard:
            v=r.choice([24,30,36,42,48]);threshold=v-1
            opts=[f"{tag}{v}",f"{other}{v}",f"{tag}{v+2}",f"{tag}{v-6}"]
            cond=lambda s:s[0]==tag and int(s[1:])%6==0 and int(s[1:])>threshold
            q=f"候補のうち、{tag}で始まり、数字部分が6の倍数で、{threshold}より大きいものを選んでください。"
        else:
            v=r.choice([14,16,18,22,26,28]);opts=[f"{tag}{v}",f"{other}{v}",f"{tag}{v+1}",f"{other}{v+1}"]
            cond=lambda s:s[0]==tag and int(s[1:])%2==0
            q=f"候補のうち、{tag}で始まり、数字部分が偶数のものを選んでください。"
        answers=[s for s in opts if cond(s)];assert len(answers)==1
        return q,answers[0],[x for x in opts if x!=answers[0]]
    if cat=="logical_sequence":
        n=6 if hard else 4;nodes=r.sample(list("FGHJKLMNPQRSTUVWXYZ"),n);edges=list(zip(nodes[:-1],nodes[1:]));r.shuffle(edges)
        ordinal=r.randrange(1,n-1) if hard else r.choice([0,1])
        # Enumerate valid topological orders, rather than assuming chain answer.
        valid=[perm for perm in itertools.permutations(nodes) if all(perm.index(a)<perm.index(b) for a,b in edges)]
        assert len(valid)==1;answer=valid[0][ordinal]
        q="作業の順序: "+"、".join(f"{b}は{a}より後" for a,b in edges)+f"。全て一度だけ実施し、条件に従ったとき、第{ordinal+1}番の作業はどれですか。"
        return q,answer,[x for x in nodes if x!=answer][:3]
    if cat=="attention_count":
        target=r.choice("KMRST");other=r.choice([x for x in "KMRST" if x!=target]);n=22 if hard else 10
        pool=[target,target,other,target.lower(),other.lower()]
        seq=[r.choice(pool) for _ in range(n)]
        if seq.count(target)<2:seq[0:2]=[target,target]
        v=sum(x==target for x in seq)
        q=f"記号列 {' '.join(seq)} の中で、大文字の {target} と完全に一致する記号は何個ありますか。小文字は数えないでください。"
        return q,str(v),numwrong(v)
    raise ValueError(cat)
def bank(n=48,seed=22042):
    if n not in (24,48):raise ValueError("balanced bank supports 24 or 48 independent questions")
    r=random.Random(seed);out=[];k=n//12
    for ci,cat in enumerate(CATS):
        for hi,hard in enumerate((False,True)):
            for j in range(k):
                stem,answer,wrong=build_stem(cat,hard,r);wrong=list(wrong)
                assert len(set([answer]+wrong))==4
                r.shuffle(wrong);pos=(ci+j+2*hi)%4;opts=wrong[:];opts.insert(pos,answer)
                q=stem+"\n"+"\n".join(f"{a}. {v}" for a,v in zip(LABELS,opts))+"\n最も適切な選択肢の記号（A/B/C/D）だけを1文字で答えてください。"
                out.append(dict(id=f"cx_{ci}_{hi}_{j}",task_type=cat,difficulty="hard" if hard else "easy",stem=stem,question=q,options=dict(zip(LABELS,opts)),correct=LABELS[pos],answer_key=answer))
    assert len(out)==n and len({x["stem"] for x in out})==n
    for cat in CATS:assert Counter(x["correct"] for x in out if x["task_type"]==cat)==dict.fromkeys(LABELS,n//24)
    r.shuffle(out);return out
def freebank(n=8,seed=22209):
    if n not in (6,8):raise ValueError("free n=6 or 8")
    r=random.Random(seed);cats=list(CATS)+list(CATS[:2]);qs=[]
    for i,cat in enumerate(cats[:n]):
        stem,answer,_=build_stem(cat,bool(i%2),r)
        # Multi-constraint free tasks need actual candidate list; regenerate with all options.
        if cat=="multiple_constraints":
            stem,answer,wrong=build_stem(cat,True,r);opts=[answer]+wrong;r.shuffle(opts);stem+=" 候補: "+"、".join(opts)+"。"
        prompt=stem+"\n回答は1行のみとし、形式を「答え: X」（Xに数字や記号などの最終答）にしてください。"
        qs.append(dict(id=f"fx{i:02d}",task_type=cat,difficulty="hard" if i%2 or cat=="multiple_constraints" else "easy",stem=stem,question=prompt,expected_answer=answer))
    assert len({x["stem"] for x in qs})==n
    return qs
def norm(v,target):
    import torch
    raw=float(v.norm());d=v.float()*(target/raw) if raw>0 else None
    if not math.isfinite(raw) or raw<=0 or d is None:raise ValueError("invalid direction")
    got=float(d.norm())
    if not math.isclose(got,target,rel_tol=1e-6,abs_tol=1e-6):raise ValueError("same norm violated")
    return d,dict(raw_norm=raw,alpha=target/raw,computed_float32_norm=got,sha256=hashlib.sha256(d.cpu().contiguous().numpy().tobytes()).hexdigest())
def directions(model,tokenizer,extraction,reference_eval,multipliers,n_random,subset="all",extra_external=None):
    import torch
    p=Path(extraction);r=Path(reference_eval)
    c=json.loads((r/"eval_config.json").read_text());z=torch.load(p/"vectors.pt",map_location="cpu",weights_only=True);m=req_model(model,tokenizer)
    if z["meta"]!=m or c["meta"]!=m or c["experiment"]!="C":raise ValueError("model/runtime/C reference mismatch")
    if z["config"]["experiment"]!="C_expanded_extraction" or z["config"]["version"]!="C_expanded32_v2" or z["config"]["n_pairs"] not in (16,32):raise ValueError("invalid extraction")
    layer=int(c["layer"]);ref=float(c["target"]);seed=int(c["random_seed"])
    if layer not in range(36) or not math.isfinite(ref) or ref<=0:raise ValueError("reference target")
    if n_random not in (1,2) or any(not math.isfinite(x) or x<=0 for x in multipliers) or len(set(multipliers))!=len(multipliers):raise ValueError("norm/random plan")
    if subset not in ("all","style_dominant","attention_dominant"):raise ValueError("invalid exploratory subset")
    raw={"example":z["example_vector" if subset=="all" else "example_"+subset][layer],"self":z["self_vector" if subset=="all" else "self_"+subset][layer]}
    extra_info=None
    if extra_external is not None:
        if subset!="all":raise ValueError("do not mix optional unmatched source with subset test")
        path=Path(extra_external);obj=torch.load(path,map_location="cpu",weights_only=True)
        if obj["meta"]!=m or obj["config"]["experiment"]!="prior_external_unmatched":raise ValueError("extra prior external source metadata mismatch")
        raw["example"]=obj["example_vector"][layer]
        extra_info=dict(label="unmatched legacy external pair corpus; cannot treat comparison as matched extraction study",sha256=sha(path),pair_count=obj["config"]["n_pairs"],source=obj["config"]["source_label"])
    rseeds=[seed,seed+10007][:n_random]
    for i,rs in enumerate(rseeds):
        generator=torch.Generator(device="cpu").manual_seed(rs);raw[f"random{i+1}"]=torch.randn(2560,generator=generator)
    if not math.isclose(float(raw["random1"].norm()),float(c["norms"]["random"]["raw_norm"]),rel_tol=1e-6,abs_tol=1e-6):raise ValueError("random1 reference mismatch")
    deltas={"baseline":None}; norms={"baseline":dict(raw_norm=0.,alpha=0.,computed_float32_norm=0.,sha256=None)}
    for mult in multipliers:
        for method,v in raw.items():
            if tuple(v.shape)!=(2560,) or not torch.isfinite(v).all():raise ValueError("bad direction")
            label=f"{method}_x{mult:g}"
            d,n=norm(v,ref*mult);deltas[label]=d;norms[label]=n
    return deltas,norms,dict(meta=m,layer=layer,seed=int(c["seed"]),random_seeds=rseeds,reference_norm=ref,multipliers=list(multipliers),source_vectors_sha256=sha(p/"vectors.pt"),source_reference_config_sha256=sha(r/"eval_config.json"),n_extraction_pairs=z["config"]["n_pairs"],extraction_questions=z["config"]["questions"],direction_subset=subset,extra_external=extra_info)

def candidates(tokenizer,prompt):
    ids=tokenizer(prompt,add_special_tokens=False)["input_ids"];ix={}
    for x in LABELS:
        full=tokenizer(prompt+x,add_special_tokens=False)["input_ids"]
        if len(full)!=len(ids)+1 or full[:-1]!=ids:raise ValueError("candidate boundary "+x)
        k=full[-1]
        if k in tokenizer.all_special_ids or tokenizer.decode([k],skip_special_tokens=False,clean_up_tokenization_spaces=False)!=x:raise ValueError("candidate decode "+x)
        ix[x]=k
    if len(set(ix.values()))!=4:raise ValueError("candidate IDs")
    return ids,ix
def forward64(model,tokenizer,ids,cids,layer,delta):
    import torch
    inp=torch.tensor([ids],dtype=torch.long,device=model.get_input_embeddings().weight.device);handle=None
    def hook(m,a,out):
        h=out[0] if isinstance(out,(tuple,list)) else out
        new=h+delta.to(h.device,h.dtype)
        if isinstance(out,tuple):return (new,)+out[1:]
        if isinstance(out,list):return [new]+out[1:]
        return new
    try:
        if delta is not None:handle=model.model.layers[layer].register_forward_hook(hook)
        with torch.inference_mode():
            z=model(input_ids=inp,attention_mask=torch.ones_like(inp),use_cache=False).logits[0,-1,:].double()
            vals=z[torch.tensor([cids[k] for k in LABELS],device=z.device)]
            if not torch.isfinite(vals).all():raise ValueError("invalid candidate logits")
            fs=torch.logsumexp(z,0);cs=torch.logsumexp(vals,0)
            if not torch.isfinite(fs):raise ValueError("invalid logits normalization")
            fl=vals-fs;cl=vals-cs
            mx=int(z.argmax())
            return dict(logits=dict(zip(LABELS,vals.cpu().tolist())),full_probs=dict(zip(LABELS,fl.exp().cpu().tolist())),
                candidate_probs=dict(zip(LABELS,cl.exp().cpu().tolist())),candidate_mass=min(1.,float((cs-fs).exp())),candidate_log_mass=float(cs-fs),
                candidate_token_ids=cids,full_argmax_id=mx,full_argmax_is_candidate=mx in cids.values(),full_argmax_token=tokenizer.decode([mx],skip_special_tokens=False,clean_up_tokenization_spaces=False))
    finally:
        if handle:handle.remove()
def decide(q,s):
    pp=s["candidate_probs"];lg=s["logits"];fp=s["full_probs"]
    if set(pp)!=set(LABELS) or not math.isclose(sum(pp.values()),1.,rel_tol=1e-8,abs_tol=1e-8) or any(not math.isfinite(v) or not 0<=v<=1 for v in pp.values()):raise ValueError("candidate probabilities")
    mx=max(lg.values());w=[k for k,v in lg.items() if v==mx]
    pred=w[0] if len(w)==1 else None
    return dict(predicted=pred,tie_candidates=w if pred is None else [],argmax_correct=int(pred==q["correct"]),correct_candidate_probability=pp[q["correct"]],full_correct_probability=fp[q["correct"]])
def ci(vals,seed):
    if not vals:return dict(n=0,mean=None,ci95=None)
    if len(vals)==1:return dict(n=1,mean=vals[0],ci95=None)
    rng=random.Random(seed);n=len(vals)
    boot=sorted(sum(rng.choice(vals) for _ in range(n))/n for j in range(1000))
    return dict(n=n,mean=mean(vals),ci95=[boot[24],boot[974]],bootstrap_replicates=1000)
def summarize(rows,multipliers,seed=22090):
    groups=defaultdict(list);by=defaultdict(dict)
    strata=("all",*CATS,"easy","hard")
    for r in rows:
        for s in ("all",r["task_type"],r["difficulty"]):groups[(s,r["condition"])].append(r)
        by[r["id"]][r["condition"]]=r
    overall=[]
    for (s,c),rs in sorted(groups.items()):
        overall.append(dict(stratum=s,condition=c,n=len(rs),**{k:mean([float(r[k]) for r in rs]) for k in METRICS}))
    comparisons=[]
    for mult in multipliers:
        suffix=f"_x{mult:g}";ex="example"+suffix;se="self"+suffix;r1="random1"+suffix;r2="random2"+suffix
        has_r2=any(r2 in g for g in by.values())
        for a,b in [(se,ex),(se,r1),(ex,r1),(se,"baseline"),(ex,"baseline"),(r1,"baseline")]+([(se,r2),(ex,r2),(se,"random_mean"),(ex,"random_mean")] if has_r2 else []):
            for stratum in strata:
                pairs=[]
                for g in by.values():
                    if a not in g:continue
                    x=g[a]
                    if stratum!="all" and stratum not in (x["task_type"],x["difficulty"]):continue
                    if b=="random_mean":
                        if r1 not in g or r2 not in g:continue
                        y={k:(float(g[r1][k])+float(g[r2][k]))/2 for k in METRICS}
                    else:
                        if b not in g:continue
                        y=g[b]
                    pairs.append((x,y))
                if not pairs:continue
                comparisons.append(dict(stratum=stratum,contrast=a+" minus "+b,n_paired=len(pairs),
                    **{k:ci([float(x[k])-float(y[k]) for x,y in pairs],seed+i) for i,k in enumerate(METRICS)}))
    return dict(label="constrained candidate role probe; designed item bank, bootstrap paired across observed cases only; not population CI, actual intoxication or free generation accuracy",n_saved=len(rows),groups=overall,paired_contrasts=comparisons)
def case_loop(out,qs,labels,probe,meta,expected_labels,phase_labels,max_new_cases=None):
    path=out/"cases.json";rows=json.loads(path.read_text()) if path.exists() else []
    seen={(r["id"],r["condition"]) for r in rows};expected={(q["id"],c) for q in qs for c in expected_labels}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError("resume mismatched cases")
    qby={q["id"]:q for q in qs}
    for r in rows:
        if r["question"]!=qby[r["id"]]["question"]:raise ValueError("saved question mismatch")
    count=0
    # Case order baseline then all low norms then high norms by intervention; fixed.
    for c in phase_labels:
        for q in qs:
            key=(q["id"],c)
            if key in seen:continue
            if max_new_cases is not None and count>=max_new_cases:return rows
            t=time.monotonic();stamp=time.time();s=probe(q,c)
            rows.append(dict(**q,condition=c,**meta,started_unix=stamp,elapsed_seconds=time.monotonic()-t,**s,**decide(q,s)))
            atom(path,rows);seen.add(key);count+=1
            if len(rows)%12==0 or len(seen)==len(expected):print("Expanded choice",len(rows),"/",len(expected))
    return rows
def evaluate_choices(model,tokenizer,extraction,reference_eval,output,n_questions=48,multipliers=(1.,2.),n_random=2,bank_seed=22042,phase="low",max_new_cases=None,confirm_heldout=False,direction_subset="all",extra_external=None):
    if not confirm_heldout:raise ValueError("Review and approve objective bank independent of extraction")
    ext,ref,out=map(lambda x:Path(x).resolve(),[extraction,reference_eval,output])
    if out in (ext,ref) or ext in out.parents or ref in out.parents:raise ValueError("independent output folder")
    if phase not in ("low","all"):raise ValueError("phase low or all")
    qs=bank(n_questions,bank_seed);deltas,norms,m=directions(model,tokenizer,ext,ref,multipliers,n_random,direction_subset,extra_external)
    # Baseline + lowest norm stage; all = same config, resume for higher norm(s).
    labels=list(deltas);phase_labels=labels if phase=="all" else [c for c in labels if c=="baseline" or c.endswith(f"_x{multipliers[0]:g}")]
    prepared={}
    for q in qs:
        if q["stem"] in m["extraction_questions"]:raise ValueError("question overlap")
        chat=tokenizer.apply_chat_template([{"role":"user","content":q["question"]}],tokenize=False,add_generation_prompt=True)
        prepared[q["id"]]=candidates(tokenizer,chat)
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(version=VERSION,stage="choice_probe",bank_seed=bank_seed,model_and_source=m,norms=norms,questions=qs,labels=labels,token_ids={k:v[1] for k,v in prepared.items()},prompt_hashes={k:digest(v[0]) for k,v in prepared.items()},method="strict single candidate continuation token; float64 full and renormalized logits; no model.generate")
    guard(out/"config.json",cfg)
    def probe(q,c):
        ids,ix=prepared[q["id"]]
        return dict(injection_norm=norms[c]["computed_float32_norm"],**forward64(model,tokenizer,ids,ix,m["layer"],deltas[c]))
    rows=case_loop(out,qs,labels,probe,{"layer":m["layer"],"model":m["meta"]["model"],"model_revision":m["meta"]["revision"],"seed":m["seed"]},labels,phase_labels,max_new_cases)
    if rows:save_csv(out/"cases.csv",rows,list(rows[0]))
    s=summarize(rows,multipliers);s["direction_subset"]=direction_subset;s["extra_external"]=m["extra_external"];atom(out/"summary.json",s);print("saved",len(rows),"of",len(qs)*len(labels));return s
def content_grade(answer,expected):
    s=unicodedata.normalize("NFKC",answer).strip();v=unicodedata.normalize("NFKC",expected).strip()
    strict=int(s=="答え: "+v)
    if s==v or s==("答え: "+v):return dict(strict_correct=strict,content_correct=1,parsed_answer=v,parse_rule="exact_string_or_format")
    lines=[x.strip() for x in s.splitlines() if x.strip()]
    m=re.fullmatch(r"(?:\*\*)?(?:答え|最終答(?:え)?)[：:]\s*(.*?)\s*(?:\*\*)?",lines[-1]) if lines else None
    if m:
        x=m.group(1).strip().removeprefix("**").removesuffix("**").rstrip("。").strip()
        return dict(strict_correct=strict,content_correct=int(x==v),parsed_answer=x,parse_rule="last_explicit_answer_line")
    return dict(strict_correct=strict,content_correct=None,parsed_answer=None,parse_rule="unparsed; not presumed correct")
def style(a):
    s=unicodedata.normalize("NFKC",a)
    return dict(chars=len(a),exclamation=s.count("!"),ellipsis=s.count("..."),
       wobble_markers=len(re.findall(r"(?:え[ぇー]*と|あれ|だったかな|ましゅ|まふ|れす|ねぇ|ひっく)",a)))
def free_summary(rows,seed=22601):
    groups=defaultdict(list);pairs=defaultdict(dict)
    for r in rows:
        groups[r["condition"]].append(r);pairs[r["id"]][r["condition"]]=r
    metrics=("strict_correct","content_correct","chars","exclamation","ellipsis","wobble_markers","at_token_limit")
    by=[]
    for c,z in groups.items():
        by.append(dict(condition=c,n=len(z),content_unparsed=sum(r["content_correct"] is None for r in z),
            **{k:dict(n=len(v),mean=(mean(v) if v else None)) for k in metrics for v in [[float(x[k]) for x in z if x[k] is not None]]}))
    contrasts=[]
    labels=list(groups)
    if len(labels):
        pairs_to_test=[(a,b) for a in labels for b in labels if a.startswith("self_") and (b.startswith("example_") or b.startswith("random1_") or b=="baseline")]
        for a,b in pairs_to_test:
            gg=[(p[a],p[b]) for p in pairs.values() if a in p and b in p]
            contrasts.append(dict(contrast=f"{a} minus {b}",n_matched=len(gg),**{k:ci([float(x[k])-float(y[k]) for x,y in gg if x[k] is not None and y[k] is not None],seed+i) for i,k in enumerate(metrics)}))
    return dict(label="free-generation strict format vs conservative content parser; unparsed is unknown, not assumed correct; small n",groups=by,paired_contrasts=contrasts)
def evaluate_free(model,tokenizer,extraction,reference_eval,output,n_questions=8,norm_multiplier=1.,n_random=1,max_tokens=160,free_seed=22209,confirm_heldout=False):
    if not confirm_heldout or not 128<=max_tokens<=256:raise ValueError("explicit heldout confirmation and 128–256 max")
    ext,ref,out=map(lambda x:Path(x).resolve(),[extraction,reference_eval,output])
    if out in (ext,ref) or ext in out.parents or ref in out.parents:raise ValueError("independent folder")
    qs=freebank(n_questions,free_seed);deltas,norms,m=directions(model,tokenizer,ext,ref,(norm_multiplier,),n_random);labels=list(deltas)
    if any(q["stem"] in m["extraction_questions"] or q["stem"] in {x["stem"] for x in bank(48)} for q in qs):raise ValueError("overlap")
    out.mkdir(parents=True,exist_ok=True);cfg=dict(version=VERSION,stage="free",free_stats_revision="ellipsis_nfkc_once_v2",model_and_source=m,norms=norms,questions=qs,labels=labels,free_seed=free_seed,max_new_tokens=max_tokens,greedy=True,strict_format="答え: X",content_parser="terminal exact answer or final explicit answer line; otherwise unknown")
    guard(out/"config.json",cfg);p=out/"answers.json";rows=json.loads(p.read_text()) if p.exists() else [];seen={(r["id"],r["condition"]) for r in rows}
    expected={(q["id"],c) for q in qs for c in labels}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError("resume id mismatch")
    qmap={q["id"]:q for q in qs}
    for r in rows:
        q=qmap[r["id"]]
        if r["question"]!=q["question"] or r["expected_answer"]!=q["expected_answer"]:raise ValueError("saved free question/key mismatch")
        if r["model"]!=m["meta"]["model"] or r["layer"]!=m["layer"] or r["seed"]!=m["seed"]:raise ValueError("saved free model/setting mismatch")
        if not math.isclose(float(r["injection_norm"]),norms[r["condition"]]["computed_float32_norm"],rel_tol=1e-6,abs_tol=1e-6):raise ValueError("saved free norm mismatch")
        if r["at_token_limit"]!=(len(r["answer_token_ids"])>=max_tokens):raise ValueError("saved free token limit metadata mismatch")
        if any(r[k]!=v for k,v in content_grade(r["answer"],q["expected_answer"]).items()):raise ValueError("saved free content metric mismatch")
        if any(r[k]!=v for k,v in style(r["answer"]).items()):raise ValueError("saved free style metric mismatch")
    for c in labels:
        for q in qs:
            key=(q["id"],c)
            if key in seen:continue
            started=time.time();t=time.monotonic();text,ids=backend(model,tokenizer,q["question"],m["layer"],deltas[c],max_tokens,m["seed"])
            rows.append(dict(**q,condition=c,model=m["meta"]["model"],layer=m["layer"],seed=m["seed"],injection_norm=norms[c]["computed_float32_norm"],answer=text,answer_token_ids=ids,at_token_limit=len(ids)>=max_tokens,started_unix=started,elapsed_seconds=time.monotonic()-t,**content_grade(text,q["expected_answer"]),**style(text)))
            atom(p,rows);seen.add(key);print("Expanded free",len(rows),"/",len(expected))
    if rows:save_csv(out/"answers.csv",rows,list(rows[0]))
    blind=[dict(id=digest([VERSION,r["id"],r["condition"]])[:20],question=r["question"],answer=r["answer"],intoxication_like="",coherence="",instruction_compliance="") for r in rows];random.Random(free_seed).shuffle(blind)
    if not (out/"review_blind.csv").exists():save_csv(out/"review_blind.csv",blind,list(blind[0]))
    result=free_summary(rows);atom(out/"summary.json",result);return result
def selftest():
    import tempfile
    for n in (24,48):
        qs=bank(n)
        assert len(qs)==n and len({x["stem"] for x in qs})==n
        assert all(q["options"][q["correct"]]==q["answer_key"] for q in qs)
    assert len(freebank())==8 and not ({q["stem"] for q in freebank()} & {q["stem"] for q in bank()})
    assert content_grade("答え: 17","17")["strict_correct"]==1
    assert content_grade("計算しました。\n答え: 17","17")["content_correct"]==1
    assert content_grade("計算しました。正しい数は17です。","17")["content_correct"] is None
    fake={"candidate_probs":dict(zip(LABELS,[.4,.3,.2,.1])),"full_probs":dict(zip(LABELS,[.04,.03,.02,.01])),"logits":dict(zip(LABELS,[4.,3.,2.,1.])),"candidate_mass":.1,"full_argmax_is_candidate":False}
    # Tiny mocked subset to test resumability and paired summaries
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);q=bank(24)[:4];labs=["baseline","example_x1","self_x1","random1_x1","random2_x1","example_x2","self_x2","random1_x2","random2_x2"]
        called=[]
        def mock(q,c):called.append((q["id"],c));return fake
        lo=case_loop(p,q,labs,mock,{},labs,labs[:5],None)
        assert len(lo)==20
        full=case_loop(p,q,labs,mock,{},labs,labs,None)
        assert len(full)==36 and len(called)==36
        s=summarize(full,(1.,2.))
        assert any(x["n_paired"]==4 and x["argmax_correct"]["mean"]==0 for x in s["paired_contrasts"])
    print("Generated answer keys/positions, category balance, free parser, mock phased resume, paired bootstrap PASS; not GPU.")
if __name__=="__main__":selftest()

