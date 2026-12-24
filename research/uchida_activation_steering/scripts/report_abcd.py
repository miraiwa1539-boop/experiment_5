#!/usr/bin/env python3
"""CPU-only, read-only source aggregation. New Drive output directory per run."""
import argparse, base64, csv, datetime as dt, html, json, math, os, re, statistics as st, unicodedata
from pathlib import Path
from collections import defaultdict
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("research"))
    p.add_argument("--analysis",type=Path,default=Path("analysis"))
    p.add_argument("--output-dir",type=Path,default=Path("reports"))
    p.add_argument("--allow-partial",action="store_true",help="Explicit draft only; final requires complete A4")
    a=p.parse_args(); R=a.root.resolve(); A=(R/a.analysis).resolve()
    if not R.is_dir(): raise SystemExit(f"Missing research root: {R}")
    sources=[]; notes=[]; sections=[]; images=[]
    def resolve(rel, fallback=None):
        path=R/rel
        if path.exists(): return path
        if fallback:
            candidates=sorted(x for x in R.glob(fallback) if x.is_file())
            if len(candidates)==1:return candidates[0]
            if len(candidates)>1: notes.append("曖昧なファイルのため未使用: "+str(rel))
        return path
    def load(path):
        if not path.is_file(): notes.append("未取得: "+str(path.relative_to(R))); return None
        sources.append((str(path.relative_to(R)),dt.datetime.fromtimestamp(path.stat().st_mtime,dt.timezone.utc).isoformat()))
        try:
            if path.suffix==".csv":
                with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except (ValueError,OSError) as e: notes.append("解析不可: "+str(path.relative_to(R))+" ("+str(e)+")");return None
    def analysis(name):return load(A/name)
    def esc(x):return html.escape(str(x))
    def fmt(x):
        if x is None or x=="":return "—"
        if isinstance(x,dict): return fmt(x.get("mean"))+" (n="+str(x.get("n",x.get("n_paired","?")))+")"
        if isinstance(x,float):return f"{x:.4g}" if math.isfinite(x) else "—"
        return str(x)
    def number(x):
        if isinstance(x,dict): return number(x.get("mean"))
        try:y=float(x);return y if math.isfinite(y) else None
        except (ValueError,TypeError):return None
    def table(rows, cols=None):
        if not rows:return "<p>利用可能なデータなし。</p>"
        cols=cols or list(dict.fromkeys(k for r in rows for k in r))
        return "<div class='scroll'><table><thead><tr>"+''.join("<th>"+esc(k)+"</th>" for k in cols)+"</tr></thead><tbody>"+''.join("<tr>"+''.join("<td>"+esc(fmt(r.get(k)))+"</td>" for k in cols)+"</tr>" for r in rows)+"</tbody></table></div>"
    def section(title, text, body=""):sections.append("<section><h2>"+esc(title)+"</h2><p>"+esc(text)+"</p>"+body+"</section>")
    def img(fig,key):
        fig.tight_layout(); b=BytesIO();fig.savefig(b,format="png",dpi=150,bbox_inches="tight");plt.close(fig)
        data=b.getvalue(); images.append((key+".png",data))
        return '<figure><img alt="'+esc(key)+'" src="data:image/png;base64,'+base64.b64encode(data).decode()+'"><figcaption>'+esc(key)+'.png</figcaption></figure>'
    def line(rows,x,series,by=None,ylabel="Value",refs=None,key="line"):
        groups=defaultdict(list)
        for r in rows or []:
            xv=number(r.get(x))
            if xv is None:continue
            for k in series:
                y=number(r.get(k))
                if y is not None:groups[(str(r.get(by,"")) if by else "",k)].append((xv,y))
        if not groups:return "<p>グラフ化可能な数値なし。</p>"
        fig,ax=plt.subplots(figsize=(8,4))
        for (g,k),vals in groups.items():
            d=defaultdict(list)
            for xx,yy in vals:d[xx].append(yy)
            ax.plot(sorted(d),[st.mean(d[z]) for z in sorted(d)],marker=".",label=(g+" "+k).strip())
        for v in refs or []:ax.axhline(v,color="gray",linestyle="--",linewidth=.7)
        ax.set(xlabel=x,ylabel=ylabel);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);return img(fig,key)
    def groups(d):return d.get("group_summary",d.get("groups",[])) if isinstance(d,dict) else []
    def bars(rows,metrics,key):
        rows=[r for r in rows if any(number(r.get(m)) is not None for m in metrics)]
        if not rows:return "<p>グラフ化可能な数値なし。</p>"
        labels=[" / ".join(str(r[k]) for k in ("layer","condition","task_type") if k in r) for r in rows]
        fig,axs=plt.subplots(len(metrics),1,figsize=(max(8,len(rows)*.45),3*len(metrics)),squeeze=False)
        for ax,m in zip(axs[:,0],metrics):
            vs=[number(r.get(m)) for r in rows]
            good=[i for i,v in enumerate(vs) if v is not None]
            ax.bar(good,[vs[i] for i in good]);ax.set_ylabel(m);ax.set_xticks(range(len(rows)),labels,rotation=43,ha="right",fontsize=7);ax.grid(axis="y",alpha=.2)
        return img(fig,key)
    def group_table(rs,more=()):
        return table(rs,[k for k in ("layer","condition","task_type","n_rows","n",*more) if any(k in r for r in rs)])
    # Verify A4 before writing any final output.
    a4path=resolve("A4_equal_norm_v1/answers.json","**/A4_equal_norm_v1/answers.json")
    a4=load(a4path); cfg=load(a4path.parent/"config.json")
    a4sum=analysis("A4_summary.json"); g4=groups(a4sum)
    ids=[r.get("id") for r in a4] if isinstance(a4,list) else []
    complete=(len(ids)==64 and None not in ids and len(set(ids))==64 and isinstance(a4sum,dict) and a4sum.get("n_saved")==64 and sum(r.get("n_rows",r.get("n",0)) for r in g4)==64 and bool(cfg))
    if not complete and not a.allow_partial:raise SystemExit("A4 incomplete or summary stale; no final report written. Complete A4 and regenerate A4_summary.json first.")
    prefix=R/"optimism_pilot_v2"
    norms=load(prefix/"contrastive/norms.csv"); sel=load(prefix/"selection.json")
    if norms is None: norms=load(resolve("contrastive/norms.csv","**/optimism_pilot_v2/contrastive/norms.csv"))
    if sel is None: sel=load(resolve("selection.json","**/optimism_pilot_v2/selection.json"))
    accepted=sel.get("accepted") if isinstance(sel,dict) else None;total=sel.get("total") if isinstance(sel,dict) else None
    ratio=accepted/total if isinstance(accepted,(int,float)) and isinstance(total,(int,float)) and total>0 else None
    section("A1｜楽観性ベクトルの抽出","採用対数・比率は抽出データの品質指標であり、介入の効果ではない。",
            table([{"採用数":accepted,"総対数":total,"採用率":ratio}])+line(norms,"layer",["norm","relative_norm"],key="A1_norms")+table(norms))
    a2=load(prefix/"eval/dev_v2_fine_retry/fine_analysis_summary.csv")
    if a2:
        mapkeys={"optimism":("optimism","optimism_mean","trait_mean","trait_score_mean","mean_trait_score","mean_optimism"),"coherence":("coherence","coherence_mean","mean_coherence")}
        for row in a2:
            for dest,ks in mapkeys.items():
                row[dest]=next((row[k] for k in ks if number(row.get(k)) is not None),None)
    section("A2｜α依存性","既存評価の得点とcoherenceを表示。αは同一注入ノルムとは限らない。欠測は補完しない。",
            line(a2,"alpha",["optimism","coherence"],by="layer",key="A2_alpha")+table(a2))
    raw3=load(prefix/"eval/dev_v3_all_layers_raw/answers.csv"); s3=analysis("A3_style_only.csv")
    if not s3 and raw3:
        agg=defaultdict(list)
        for r in raw3:
            ans=r.get("answer",""); agg[(r.get("layer"),r.get("alpha"),r.get("method"))].append((len(ans),unicodedata.normalize("NFKC",ans).count("!")))
        s3=[dict(layer=l,alpha=a,method=m,n_rows=len(v),length_chars=st.mean(x[0] for x in v),exclamation=st.mean(x[1] for x in v)) for (l,a,m),v in agg.items()]
    if s3:
        for r in s3:
            for dest,ks in {"length_chars":("length_chars","length_mean","mean_length","mean_length_chars","length_chars_mean"),"exclamation":("exclamation","exclamation_mean","mean_exclamation","exclamation_count","mean_exclamation_count")}.items():
                r[dest]=next((r[k] for k in ks if number(r.get(k)) is not None),None)
    section("A3｜36層の比較",f"保存回答 {len(raw3) if raw3 is not None else '未取得'} 件。既報では292件がトークン上限に達し人格得点は未採点。ここでは文字数・感嘆符のみ示し、人格判断への効果は推定しない。",
            line(s3,"layer",["length_chars"],by="alpha",key="A3_length")+line(s3,"layer",["exclamation"],by="alpha",key="A3_exclamation")+table(s3))
    bm=("valid_choice","optimistic_choice","exclamation","length_chars","polite_ending","optimism","coherence","instruction_compliance")
    section("A4｜同一介入ノルム比較","64件の一意な回答と同件数の集計を確認する。未採点人格指標は空欄。選択課題と自由記述は別集計。",
            group_table(g4,bm)+bars([r for r in g4 if r.get("task_type")=="choice"],["valid_choice","optimistic_choice"],"A4_choice")+bars([r for r in g4 if r.get("task_type")=="free"],["length_chars","exclamation"],"A4_style"))
    b=analysis("B_summary.json"); gb=groups(b)
    br=analysis("B_exploratory_blind_review/summary.json")
    section("B｜抽出方式の比較","選択式判断と自由記述の文体を分離する。有効回答内の楽観選択率、形式遵守率と各分母を明記。補足の自由記述採点は条件ラベルを伏せた単一Dotの評点で独立な採点者の反復ではない。",
            group_table(gb,bm)+bars([r for r in gb if r.get("task_type")=="choice"],["valid_choice","optimistic_choice"],"B_choice")+bars([r for r in gb if r.get("task_type")=="free"],["length_chars","exclamation"],"B_style")+
            "<h3>探索的自由記述採点</h3>"+(group_table(groups(br),bm) if groups(br) else "<pre>"+esc(json.dumps(br,ensure_ascii=False,indent=2) if br is not None else "未取得")+"</pre>"))
    c=analysis("C_summary_v1.json");gc=groups(c);cr=analysis("C_exploratory_blind_review/summary.json")
    cm=("exact_accuracy","exclamation","length_chars","optimism","intoxication_like","coherence","instruction_compliance")
    # C raw diagnostics are only reported if one matching raw artifact can be established.
    candidates=[]
    for q in R.glob("**/eval_config.json"):
        if "report_abcd_" in str(q):continue
        try: cfg0=json.loads(q.read_text())
        except (ValueError,OSError):continue
        if cfg0.get("experiment")=="C" and (q.parent/"answers.json").is_file():
            j=json.loads((q.parent/"answers.json").read_text())
            if isinstance(j,list) and c and len(j)==c.get("n_saved"): candidates.append(q.parent/"answers.json")
    diag=[]
    if len(candidates)==1:
        rawc=load(candidates[0])
        dd=defaultdict(list)
        for r in rawc or []:
            if r.get("task_type")=="free":continue
            ans=unicodedata.normalize("NFKC",str(r.get("answer",""))).strip(); expected=unicodedata.normalize("NFKC",str(r.get("expected_answer",""))).strip()
            if not expected: continue
            # Exact failure containing expected answer is only a diagnostic, not credited.
            embedded=int(ans!=expected and bool(re.search(r"(?<!\w)"+re.escape(expected)+r"(?!\w)",ans)))
            finish=r.get("finish_reason"); cap=r.get("max_new_tokens"); tokens=r.get("generated_tokens",r.get("n_generated_tokens"))
            trunc=(int(str(finish).lower() in ("length","max_tokens")) if finish is not None else (int(number(tokens)>=number(cap)) if number(tokens) is not None and number(cap) is not None else None))
            dd[str(r.get("condition"))].append((int(ans==expected),embedded,trunc))
        for k,v in dd.items():
            valid=[z[2] for z in v if z[2] is not None]
            diag.append(dict(condition=k,n=len(v),exact_count=sum(z[0] for z in v),wrong_format_contains_expected=sum(z[1] for z in v),token_cap_count=sum(valid) if valid else None,token_cap_n=len(valid)))
    section("C｜酩酊様応答・認知課題","同一ノルムのランダム対照も比較。既報では全条件が厳密正答2/12の床効果。形式違反・打切りが正答率を下げうるため、単なる性能低下は酩酊様認知の証拠ではない。自由記述は少数(n=2/条件)、探索的な単一Dot評点。",
            group_table(gc,cm)+bars([r for r in gc if r.get("task_type")!="free"],["exact_accuracy"],"C_exact")+"<h3>形式・打切り診断（正答には加算しない）</h3>"+table(diag)+"<p>形式診断は期待文字列を含む不一致の件数のみ。打切りの記録がなければ未知。rawが複数/未取得の場合も未知。</p><h3>探索的自由記述採点</h3>"+(group_table(groups(cr),cm) if groups(cr) else "<pre>"+esc(json.dumps(cr,ensure_ascii=False,indent=2) if cr is not None else "未取得")+"</pre>"))
    dpath=resolve("D_extract_pilot8_v1/linear_metrics.csv","**/D_extract_pilot8_v1/linear_metrics.csv")
    dm=load(dpath); dr=analysis("D_summary_pilot8.json");gd=groups(dr)
    dk=["cosine","norm_ratio_direct_over_sum","relative_residual_over_direct"]
    section("D｜ベクトル線形性と合成","直接抽出 vAB と vA+vB の方向・大きさ・残差を別々に比較。方向が近くても出力制御が独立とは限らない。8問での抽出pilot、生成課題の既報厳密正答は全条件2/4。小標本。",
            line(dm,"layer",["cosine"],refs=[1],key="D_cosine")+line(dm,"layer",["norm_ratio_direct_over_sum","relative_residual_over_direct"],refs=[0,1],key="D_ratio_residual")+table(dm,["layer"]+dk)+group_table(gd,cm)+bars([r for r in gd if r.get("task_type")!="free"],["exact_accuracy"],"D_exact"))
    section("研究上の制約","同じモデル・生成条件で比較し、客観課題と主観採点を混同しない。同一ノルムの主張は実行設定の検証に依存する。無採点・欠損・少数標本から特性の独立操作や統計的有意性を結論しない。本レポートは保存済み数値のみ使用し、追加GPU/APIを消費しない。","<ul>"+''.join("<li>"+esc(n)+"</li>" for n in notes)+"</ul>")
    section("出典・実行情報",f"作成: {dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat()} (JST). 元データは変更していない。",table([dict(file=x,modified_utc=t) for x,t in dict(sources).items()]))
    stamp=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f")
    out=a.output_dir.resolve()/("report_abcd_"+stamp);out.mkdir(parents=True,exist_ok=False)
    for fn,data in images:(out/fn).write_bytes(data)
    title="LLM自由課題｜A–D 検証結果"+("" if complete else "（途中版・A4未完了）")
    doc="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""+esc(title)+"""</title><style>body{font:15px/1.6 system-ui,sans-serif;color:#142138;background:#edf1f6;margin:0}main{max-width:1060px;margin:auto;padding:28px}section{background:white;padding:22px;margin:18px 0;border-radius:10px}h1,h2{color:#16355a}table{width:100%;border-collapse:collapse;font-size:12px}th,td{border:1px solid #ccd6e0;padding:5px 8px;text-align:left}th{background:#e8f0f9}.scroll{overflow:auto}img{width:100%;max-width:980px}pre{white-space:pre-wrap;overflow-wrap:anywhere}figure{margin:16px 0}</style><main><h1>"""+esc(title)+"</h1><p>Qwen3-4B-Instruct-2507｜Activation Steering｜保存済み結果からCPU集計</p>"+''.join(sections)+"</main></html>"
    (out/"report_ABCD.html").write_text(doc,encoding="utf-8")
    print(out/"report_ABCD.html")
    print("PNG:",len(images))
if __name__=="__main__": main()

