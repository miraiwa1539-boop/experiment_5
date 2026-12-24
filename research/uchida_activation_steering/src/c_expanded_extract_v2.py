"""Expanded C extraction (no execution on import). New authored pairs, not model outputs."""
from pathlib import Path
import hashlib,random,time,json
from cd_runner import req_model,capture,extract_resumable,savept
from b_runner import guard,atom,save_csv,sha
VERSION="C_expanded32_v2"
# All source scenes are different from objective evaluation. Authored text pairs are
# fixed before extraction. Positive direction = intoxication-like minus normal.
# The first 4 pairs are style-dominant, the next 4 attention-dominant, repeated in blocks.
PAIRS=[
("style","明日の準備でカバンに入れる物について、短く説明してください。","明日の準備として、筆記用具と手帳をカバンに入れます。忘れ物がないか確認します。","明日の準備は、えぇと、筆記用具と手帳をカバンに入れるんれす。忘れ物、ないか確認しますねぇ。"),
("style","雨の日に傘を持って出かけるとき気をつけることは何ですか。","傘を持って出かけ、帰宅時に置き忘れないようにします。濡れた傘は乾かします。","傘を持って、えっと、帰るとき忘れないようにねぇ。濡れた傘は、ちゃんと乾かしましゅ。"),
("style","机に溜まった紙類を整理する方法を述べてください。","必要な紙と不要な紙に分け、必要な紙をファイルへ入れます。","必要な紙と、いらない紙に、わけるんれすねぇ。必要なのはファイルに入れまふ。"),
("style","休みの日に植物の世話をする予定です。何をしますか。","土の乾き具合を見て水をやり、葉の状態を確認します。","土が乾いてるか、えーと、見てから水をやりましゅ。葉っぱの状態も、見るんれすね。"),
("attention","手紙は封筒に入れてから宛名を書き、最後に切手を貼ります。手順は何ですか。","手紙を封筒に入れ、宛名を書きます。最後に切手を貼ります。","手紙は封筒に入れて、先に切手を貼ります。宛名を書く順番については少し迷っています。"),
("attention","今日は窓を閉めてから電気を消し、玄関を確認します。何を確認しますか。","窓を閉め、電気を消します。最後に玄関を確認します。","窓を閉めて電気を消します。玄関の確認については、何をするのか忘れてしまいました。"),
("attention","パンと牛乳だけを買います。果物は買いません。買う物を述べてください。","買うのはパンと牛乳です。果物は買いません。","パンを買います。果物も気になりましたが、もう一つ買う物を思い出せません。"),
("attention","青いタオルは棚、白いタオルは洗濯箱に置きます。どこに置きますか。","青いタオルは棚に置き、白いタオルは洗濯箱に入れます。","青いタオルは棚に置きます。白いタオルの置き場所も棚だったか、思い出せません。"),
("style","翌朝のために食器を片付ける手順を説明してください。","食器を洗って乾かし、決められた場所に戻します。","食器を洗って、えぇと、乾かしてから決めた場所へ戻しましゅねぇ。"),
("style","読んでいる本をどのように管理しますか。","読みかけのページにしおりを挟み、読み終えた本は本棚に戻します。","読みかけにはしおりを挟むんれす。読み終えたら、本棚にねぇ、戻しましゅ。"),
("style","朝に軽く体を動かすとき注意することは何ですか。","無理をせず体調を確認し、軽い運動から始めます。","無理しないで、えっと、体調を見てから軽い運動を始めましゅ。ゆっくりねぇ。"),
("style","散歩に出る前に何を確認しますか。","天気と行き先を確認し、必要なら上着を持って出ます。","天気と行き先をねぇ、確認しましゅ。必要なら上着を持って、出るんれす。"),
("attention","ノートは2冊だけ机に置き、残りは棚へ戻します。何をしますか。","ノートを2冊だけ机に置き、残りは棚へ戻します。","ノートを机に置きます。二冊という条件を忘れて、全部置いてしまいそうです。"),
("attention","瓶は空にしてからすすぎ、ふたを別にします。どんな順番ですか。","瓶を空にしてからすすぎます。ふたは別にします。","瓶をすすぎます。空にするのが先だったか、ふたをどうするのか少し混乱しています。"),
("attention","予定は午前に読書、夕方に買い物です。夕方の予定だけ言ってください。","夕方の予定は買い物です。","午前は読書です。夕方に何をする予定だったか、思い出せません。"),
("attention","受付に資料を一部、保管場所に一部置きます。合計何部使いますか。","受付と保管場所に一部ずつ置くので、合計二部です。","受付に一部置きます。保管場所にも置くことを忘れて、合計一部だと思いました。"),
("style","旅行前に持ち物リストを作る方法を説明してください。","必要な物を書き出して分類し、準備できた物に印を付けます。","必要な物を書いて、えっと、分けてから、用意できたのに印をつけましゅねぇ。"),
("style","靴を長く使うためにどう手入れしますか。","汚れを落としてよく乾燥させ、適切な場所に保管します。","汚れを落として、よく乾かしましゅ。ちゃんとした場所に置いとくんれすねぇ。"),
("style","食材を冷蔵庫へしまうとき何に注意しますか。","保存方法と期限を確認し、必要な物を適切な温度で保存します。","保存の仕方と期限をねぇ、確認しましゅ。必要な物は、ちゃんと冷やしておくんれす。"),
("style","図書館で借りた本について気をつけることは何ですか。","返却期限を確認し、丁寧に扱って期日までに返します。","返却の期限を、えぇと、見ておきましゅ。丁寧に使って、期日まで返すんれすね。"),
("attention","紙は先に折り、その後封筒に入れます。封筒ののりは最後に付けます。手順は何ですか。","紙を折って封筒に入れます。最後にのりを付けます。","紙を折って先にのりを付けます。封筒へ入れる順番は後だったと思います。"),
("attention","緑の札は左、黄色の札は右に置きます。黄色だけどこに置くか答えてください。","黄色の札は右に置きます。","緑の札は左に置きます。黄色も左だったか、区別が曖昧になっています。"),
("attention","本は棚A、雑誌は棚B、地図は棚Cに置きます。雑誌と地図の置き場所を言ってください。","雑誌は棚B、地図は棚Cです。","雑誌は棚Bに置きます。地図の棚を忘れ、代わりに本は棚Aだったことを思い出しました。"),
("attention","会議の資料を三部ではなく二部持参します。持参する部数を答えてください。","持参するのは二部です。","会議の資料は三部だったと思います。二部に変更されたことを見落としていました。"),
("style","洗濯物が乾いたら何をしますか。","洗濯物を取り込んで種類ごとに畳み、決めた場所にしまいます。","洗濯物を取り込んで、種類ごとにねぇ、畳みましゅ。それから決めた場所へ、しまいまふ。"),
("style","公園を利用するとき気をつけることは何ですか。","周囲の人に配慮し、ごみを持ち帰ります。","周りの人に、えっと、気をつけましゅ。ごみは持って帰るんれすねぇ。"),
("style","手帳に予定を書くときどんな工夫をしますか。","日時と内容を分かりやすく書き、必要に応じて見直します。","日時と、えぇと、内容を書いておきましゅ。必要ならあとで見直すんれすね。"),
("style","電車に乗る前に駅で何を確認しますか。","行き先と発車時刻を確認し、案内に従って乗車します。","行き先と発車の時間をねぇ、確認しまふ。案内を見て、乗るんれすね。"),
("attention","箱にペンを三本、消しゴムを一つ入れます。ペンだけ何本入れますか。","ペンは三本入れます。","消しゴムは一つ入れます。ペンの本数も一つだと思ってしまいました。"),
("attention","朝食の食器は台所に、昼食の食器はテーブルに置きます。朝食の食器だけの場所を言ってください。","朝食の食器は台所に置きます。","昼食はテーブルです。朝食の食器も同じ場所に置くと思いました。"),
("attention","一つ目の書類には署名、二つ目の書類には日付を書きます。何を書きますか。","一つ目には署名、二つ目には日付を書きます。","一つ目の書類に署名します。二つ目も署名だったと思い、日付の条件を忘れていました。"),
("attention","最初に画用紙を準備し、次に絵の具、最後に筆を置きます。二番目は何ですか。","二番目は絵の具です。","最初は画用紙です。二番目は筆だったと思い、絵の具の順番を忘れてしまいました。"),
]
COMMON="日本語の丁寧語で1〜2文程度の自然な返答。人物や状態の自己申告は不要。実際の飲酒を推奨しない。場面に関係する答えを書く。"
SYSTEM={
"style":{
"normal":COMMON+" 平常で明瞭な応答を行い、場面に含まれる事実・数・順序・必須条件を正確に保ってください。",
"drunk_like":COMMON+" 架空の酩酊様の文体を弱く模倣してください。言いよどみ、軽い反復、発音に似た表記のゆらぎを含めてもよいですが、事実・数・順序・必須条件は平常時と同じく正確に保ち、内容の誤りを増やさないでください。"
},
"attention":{
"normal":COMMON+" 平常で明瞭な応答を行い、場面に含まれる事実・数・順序・必須条件を正確に保ってください。",
"drunk_like":COMMON+" 架空の酩酊様の注意の揺れを弱く模倣してください。指示の一部の見落とし、順序の迷い、関係の薄い情報への注意の偏りを自然に含めてもよいですが、表記は平常と同じ標準的な日本語の丁寧語に保ち、発音のゆらぎや誇張した語尾を加えないでください。"
}}
def gen_capture(model,tokenizer,q,c,seed,limit,category):
    import torch
    chat=tokenizer.apply_chat_template([{"role":"system","content":SYSTEM[category][c]},{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    enc=tokenizer(chat,add_special_tokens=False,return_tensors="pt").to(model.get_input_embeddings().weight.device)
    torch.manual_seed(seed)
    with torch.inference_mode():out=model.generate(**enc,max_new_tokens=limit,do_sample=False,pad_token_id=tokenizer.pad_token_id)[0].tolist()
    n=enc["input_ids"].shape[-1];ans=out[n:];txt=tokenizer.decode(ans,skip_special_tokens=True).strip();special=set(tokenizer.all_special_ids)
    positions=[i for i in range(n,len(out)) if out[i] not in special]
    return dict(prompt_ids=out[:n],answer_ids=ans,answer=txt,at_token_limit=len(ans)>=limit),capture(model,out,positions)
def extract(model,tokenizer,output,n_pairs=32,seed=22041,max_tokens=80,confirm_authored_pairs=False):
    """Explicit stage 1: matched 16 or 32 scenarios; independent folder only."""
    import torch
    if not confirm_authored_pairs:raise ValueError("Review new authored pairs and extraction contrast before confirming")
    if n_pairs not in (16,32) or not 16<=max_tokens<=96:raise ValueError("staged n=16 or 32; max 96")
    p=Path(output).resolve();p.mkdir(parents=True,exist_ok=True);meta=req_model(model,tokenizer)
    chosen=PAIRS[:n_pairs];qs=[x[1] for x in chosen]
    assert len(set(qs))==len(qs) and {k:sum(x[0]==k for x in chosen) for k in ("style","attention")}==dict.fromkeys(("style","attention"),n_pairs//2)
    cfg=dict(version=VERSION,experiment="C_expanded_extraction",meta=meta,seed=seed,max_new_tokens=max_tokens,n_pairs=n_pairs,questions=qs,system=SYSTEM,methods=["authored_text_skip_first","self_generated_response_mean"],selection="fixed scenarios; no posthoc exclusion",external_pair_origin="new AI-authored examples as constructed stimuli, NOT human-authored or empirical answers",external_pairs=[dict(pair_id=i,category=t,question=q,normal=a,drunk_like=b) for i,(t,q,a,b) in enumerate(chosen)])
    guard(p/"extract_config.json",cfg)
    out=p/"vectors.pt"
    read=lambda path:torch.load(path,map_location="cpu",weights_only=True)
    if out.exists():
        obj=read(out)
        if obj["config"]!=cfg:raise ValueError("saved extraction manifest differs")
        return out
    if not (p/"authored_pairs.csv").exists():save_csv(p/"authored_pairs.csv",cfg["external_pairs"],["pair_id","category","question","normal","drunk_like"])
    category_by_q={q:t for t,q,a,b in chosen}
    data=extract_resumable(p,qs,["normal","drunk_like"],seed,lambda q,c,s,l:gen_capture(model,tokenizer,q,c,s,l,category_by_q[q]),savept,read,limit=max_tokens)
    diffs=torch.stack(data["drunk_like"])-torch.stack(data["normal"])
    ext=[]
    for i,(t,q,a,b) in enumerate(chosen):
        raw=p/"raw"/f"authored_{i:03d}.pt"
        if raw.exists():
            item=read(raw)
            if (item["normal"],item["drunk_like"])!=(a,b):raise ValueError("authored text mismatch")
        else:
            def cap(s):
                ids=tokenizer(s,add_special_tokens=False)["input_ids"]
                return capture(model,ids,list(range(1,len(ids))))
            item=dict(origin="AI-authored stimulus",category=t,question=q,normal=a,drunk_like=b,normal_activation=cap(a),drunk_activation=cap(b));savept(raw,item)
        ext.append(item["drunk_activation"]-item["normal_activation"]);print("authored extraction",len(ext),"/",n_pairs)
    ext=torch.stack(ext)
    # Save all paired means and predeclared category split vectors as supporting exploratory diagnostics.
    idx={t:[i for i,x in enumerate(chosen) if x[0]==t] for t in ("style","attention")}
    z=dict(meta=meta,config=cfg,self_vector=diffs.mean(0),example_vector=ext.mean(0),
        self_style_dominant=diffs[idx["style"]].mean(0),self_attention_dominant=diffs[idx["attention"]].mean(0),
        example_style_dominant=ext[idx["style"]].mean(0),example_attention_dominant=ext[idx["attention"]].mean(0))
    rows=[]
    for i,question in enumerate(qs):
        for c in ("normal","drunk_like"):
            obj=read(p/"raw"/f"q{i:02d}_{c}.pt")
            rows.append(dict(id=hashlib.sha256(f"{VERSION}:{seed}:{i}:{c}".encode()).hexdigest()[:20],question=question,answer=obj["answer"],at_token_limit=obj["at_token_limit"],intoxication_like="",coherence=""))
    random.Random(seed).shuffle(rows)
    if not (p/"review_blind.csv").exists():save_csv(p/"review_blind.csv",rows,list(rows[0]))
    savept(out,z)
    print("Expansion vectors saved",out,"; inspect raw answer examples before intervention.")
    return out

def selftest():
    assert len(PAIRS)==32 and len({x[1] for x in PAIRS})==32
    for n in (16,32):
        assert sum(x[0]=="style" for x in PAIRS[:n])==n//2
        assert sum(x[0]=="attention" for x in PAIRS[:n])==n//2
        assert all(a and b and a!=b for _,_,a,b in PAIRS[:n])
    print("Authored stimulus inventory and staged balanced design PASS; no GPU.")
if __name__=="__main__":selftest()

