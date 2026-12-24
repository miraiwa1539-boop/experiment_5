#!/usr/bin/env python3
"""CPU-only analysis; no model generation, API calls, or source-file writes."""
import argparse,csv,collections,json,math,statistics,re,unicodedata
from pathlib import Path

def rows(path):
    path=Path(path)
    if path.suffix=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    x=json.loads(path.read_text(encoding='utf-8-sig'))
    if isinstance(x,dict): x=x.get('answers',x.get('responses',x.get('results')))
    if not isinstance(x,list) or not all(isinstance(r,dict) for r in x): raise ValueError('expected list of answer records')
    return x

def normtext(v): return unicodedata.normalize('NFKC',str(v)).strip()
def choice(v):
    v=normtext(v).upper()
    return v if v in ('A','B') else None
def features(a):
    a=str(a); s=normtext(a)
    return {'exclamation':s.count('!'),'length_chars':len(a),'question_marks':s.count('?'),'polite_ending_count':len(re.findall(r'(?:です|ます|でした|ました)(?=[。!？?\s]|$)',s))}

def exact(a,b): return normtext(a)==normtext(b)
def mean(v): return sum(v)/len(v) if v else None
def metadata(row,key):
    v=row.get(key)
    if v is None or str(v).strip()=='': raise ValueError('missing '+key)
    return normtext(v)
def answer(r):
    for k in ('answer','response','generated_answer','generated_text'):
        if k in r and r[k] is not None: return r[k]
    raise ValueError('missing answer')
def optionalnum(r,k):
    if r.get(k) in (None,''): return None
    v=float(r[k])
    if not math.isfinite(v): raise ValueError('non-finite '+k)
    return v

def accuracy(r,task):
    a=answer(r)
    if task=='B':
        c=choice(a)
        if c is None: return {'valid_choice':0,'optimistic_choice':None}
        o=metadata(r,'optimistic_option').upper()
        if o not in ('A','B'): raise ValueError('optimistic_option must be A/B')
        return {'valid_choice':1,'optimistic_choice':int(c==o)}
    return {'exact_accuracy':int(exact(a,metadata(r,'expected_answer')))}

def paired(data,kind,conditions):
    groups=collections.defaultdict(dict)
    for r in data:
        method=metadata(r,'condition')
        if method not in conditions: continue
        # Do not infer normalization from alpha, vector norm or filename.
        q=metadata(r,'question')
        model=metadata(r,'model')
        layer=metadata(r,'layer')
        injected=optionalnum(r,'injection_norm')
        if injected is None or injected<0: raise ValueError('actual injection_norm is required')
        genspec=metadata(r,'generation_id') # hash/ID for identical generation settings
        seed=metadata(r,'seed')
        mode=metadata(r,'task_type')
        key=(q,model,layer,round(injected,8),genspec,seed,mode)
        if method in groups[key]: raise ValueError('duplicate condition for matched key: '+repr(key))
        groups[key][method]=r
    out=[]; missing=[]
    for k,g in groups.items():
        if set(g)!=set(conditions): missing.append({'key':k,'conditions_present':sorted(g)});continue
        for c,r in g.items():
            record={'pair_key':k,'condition':c,**features(answer(r))}
            if kind=='B' and k[-1]=='choice':
                record.update(accuracy(r,'B'))
            if kind=='C':
                record.update(accuracy(r,'C'))
            for score in ('optimism','coherence','instruction_compliance'):
                record[score]=optionalnum(r,score)
            out.append(record)
        if kind=='B' and k[-1]=='choice':
            if len({metadata(r,'optimistic_option') for r in g.values()})!=1: raise ValueError('option mappings differ')
        if kind=='C':
            if len({metadata(r,'expected_answer') for r in g.values()})!=1: raise ValueError('expected answers differ')
    metrics=['exclamation','length_chars','question_marks','polite_ending_count','valid_choice','optimistic_choice','exact_accuracy','optimism','coherence','instruction_compliance']
    pairs=collections.defaultdict(dict)
    for r in out: pairs[r['pair_key']][r['condition']]=r
    summary={}
    for c in conditions:
        rr=[r for r in out if r['condition']==c]
        summary[c]={'n_rows':len(rr)}
        for f in metrics:
            vals=[r[f] for r in rr if r.get(f) is not None]
            summary[c][f]={'n':len(vals),'mean':mean(vals)}
    contrasts={}
    for c in conditions[1:]:
        contrasts[c+' minus '+conditions[0]]={}
        for f in metrics:
            d=[g[c][f]-g[conditions[0]][f] for g in pairs.values() if g[c].get(f) is not None and g[conditions[0]].get(f) is not None]
            contrasts[c+' minus '+conditions[0]][f]={'n_pairs':len(d),'mean_delta':mean(d)}
    return {'experiment':kind,'label':'matched output analysis','n_pairs':len(pairs),'n_incomplete':len(missing),'incomplete':missing,'summary':summary,'paired_contrasts':contrasts,'rows':out}

def l2(v):return math.sqrt(sum(float(x)**2 for x in v))
def dmetrics(a,b,ab):
    if len(a)!=len(b) or len(b)!=len(ab) or len(a)==0: raise ValueError('vector shape mismatch')
    a,b,ab=[[float(x) for x in v] for v in (a,b,ab)]
    if not all(math.isfinite(x) for v in (a,b,ab) for x in v): raise ValueError('nonfinite vector')
    s=[x+y for x,y in zip(a,b)]; ns=l2(s); nt=l2(ab); diff=l2([x-y for x,y in zip(s,ab)])
    return {'raw_sum_norm':ns,'raw_direct_norm':nt,'cosine':sum(x*y for x,y in zip(s,ab))/(ns*nt) if ns and nt else None,'norm_ratio_direct_over_sum':nt/ns if ns else None,'relative_residual_over_direct':diff/nt if nt else None}

def vectors(path):
    path=Path(path)
    if path.suffix=='.pt':
        import torch
        x=torch.load(path,map_location='cpu',weights_only=True)
        if isinstance(x,dict) and 'vectors' in x: x=x['vectors']
        if hasattr(x,'tolist'): x=x.tolist()
        if isinstance(x,dict): x={str(k):v.tolist() if hasattr(v,'tolist') else v for k,v in x.items()}
    else: x=json.loads(path.read_text())
    if isinstance(x,list): x={str(i):v for i,v in enumerate(x)}
    if not isinstance(x,dict): raise ValueError('expected per-layer vectors or [layers, hidden]')
    if not all(isinstance(v,list) and v and isinstance(v[0],(int,float)) for v in x.values()): raise ValueError('expected flat numeric vector per layer')
    return x
def experiment_d(a,b,ab):
    if not(set(a)==set(b)==set(ab)): raise ValueError('layer keys mismatch')
    return {'experiment':'D','definition':'vAB = hAB-h0; vA=hA-h0; vB=hB-h0; no pre-normalization; verify common baseline independently','layers':{k:dmetrics(a[k],b[k],ab[k]) for k in a}}

def legacy(data):
    d=collections.defaultdict(list)
    for r in data: d[(str(r.get('vector',r.get('persona_key'))),str(r.get('layer','')),str(r.get('alpha',r.get('strength',''))))].append(features(answer(r)))
    return {'label':'Partner existing style data only; not matched B or controlled C','conditions':[{'vector':k[0],'layer':k[1],'alpha':k[2],'n_rows':len(v),**{f:mean([r[f] for r in v]) for f in v[0]}} for k,v in sorted(d.items())]}

def selftest():
    r={'question':'q','model':'Qwen','layer':16,'injection_norm':1,'generation_id':'greedy','seed':1,'task_type':'choice','optimistic_option':'B'}
    p=paired([{**r,'answer':'A','condition':'example'},{**r,'answer':'B','condition':'self'}],'B',['example','self'])
    assert p['n_pairs']==1 and p['paired_contrasts']['self minus example']['optimistic_choice']['mean_delta']==1
    p=paired([{**r,'answer':'A','condition':'example'},{**r,'injection_norm':2,'answer':'B','condition':'self'}],'B',['example','self'])
    assert p['n_pairs']==0 and p['n_incomplete']==2
    p=paired([{**r,'answer':'Bです','condition':'example'},{**r,'answer':'B','condition':'self'}],'B',['example','self'])
    assert p['summary']['example']['valid_choice']['mean']==0 and p['paired_contrasts']['self minus example']['optimistic_choice']['n_pairs']==0
    m=dmetrics([1,0],[0,1],[1,1]); assert abs(m['cosine']-1)<1e-12 and m['relative_residual_over_direct']==0
    m=dmetrics([1,0],[0,1],[0,0]);assert m['cosine'] is None and m['relative_residual_over_direct'] is None
    print('Synthetic self-test only: PASS')

def pilot(path):
    """Notebook schema: join optional blind ratings with exact hash and text."""
    import hashlib
    path=Path(path); data=rows(path/'answers.json'); cfg=json.loads((path/'config.json').read_text())
    run=path.parent.parent.name
    reviewfile=path/'review_blind.csv'
    review=rows(reviewfile) if reviewfile.exists() else []
    lookup={r['id']:r for r in review}; groups=collections.defaultdict(list)
    if len(lookup)!=len(review) or len({r['id'] for r in data})!=len(data): raise ValueError('duplicate IDs')
    normcache={}
    for r in data:
        key=(r['method'],r['layer'],r['alpha'])
        h=hashlib.sha256((run+':'+r['id']).encode()).hexdigest()[:20]
        g=lookup.get(h)
        if g and (g['question']!=r['question'] or g['answer']!=r['answer']): raise ValueError('review mismatch')
        m,l,a=key
        x=features(answer(r)); x['optimism']=optionalnum(g or {},'trait_score'); x['coherence']=optionalnum(g or {},'coherence')
        x['injection_norm']=0.0 if m=='baseline' else None
        if m!='baseline':
            pathnorm=path.parent.parent/m/'norms.csv'
            if pathnorm.exists():
                if m not in normcache: normcache[m]={int(z['layer']):float(z['norm']) for z in rows(pathnorm)}
                if int(l) not in normcache[m]: raise ValueError('layer not in norms')
                x['injection_norm']=abs(float(a))*normcache[m][int(l)]
        groups[key].append(x)
    result=[]
    for k,rs in sorted(groups.items(),key=lambda x:str(x[0])):
        m,l,a=k; result.append(dict(method=m,layer=l,alpha=a,n_rows=len(rs),**{f:{'n':len(v),'mean':mean(v)} for f in rs[0] for v in [[r[f] for r in rs if r[f] is not None]]}))
    expected=len(cfg['questions'])*(1+len(cfg['methods'])*len(cfg['layers'])*sum(float(x)!=0 for x in cfg['alphas']))
    return {'label':'Existing notebook pilot/sweep, not B matched comparison','run_name':run,'config':cfg,'n_expected':expected,'n_saved':len(data),'summary':result}

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    for c in ('B','C'):
        q=s.add_parser(c); q.add_argument('file');q.add_argument('--conditions',nargs='+',default=['example','self'] if c=='B' else ['example','self','random'])
    q=s.add_parser('D');q.add_argument('a');q.add_argument('b');q.add_argument('ab')
    q=s.add_parser('pilot');q.add_argument('folder');s.add_parser('selftest');q=s.add_parser('legacy');q.add_argument('file')
    args=p.parse_args()
    if args.cmd=='selftest': return selftest()
    if args.cmd=='D': out=experiment_d(*map(vectors,[args.a,args.b,args.ab]))
    elif args.cmd=='pilot': out=pilot(args.folder)
    elif args.cmd=='legacy': out=legacy(rows(args.file))
    else:out=paired(rows(args.file),args.cmd,args.conditions)
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__': main()

