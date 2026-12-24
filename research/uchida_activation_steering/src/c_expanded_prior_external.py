"""Optional separate legacy external-only direction. Never mix into primary 32-pair set."""
import csv,hashlib
from pathlib import Path
from b_runner import guard,save_csv,sha
from cd_runner import req_model,capture,savept
def extract_prior_external(model,tokenizer,csv_paths,output,source_label,confirm_unmatched=False):
    import torch
    if not confirm_unmatched:raise ValueError("review prior pairs and confirm incomparable extraction corpus")
    if not source_label.strip() or not csv_paths:raise ValueError("source label")
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True);meta=req_model(model,tokenizer)
    pairs=[]
    for path in csv_paths:
        p=Path(path)
        with p.open(encoding="utf-8-sig",newline="") as f:
            for i,r in enumerate(csv.DictReader(f)):
                a=r.get("neutral","").strip();b=r.get("persona","").strip()
                if not a or not b or a==b:raise ValueError("invalid legacy pair")
                pairs.append(dict(source_sha256=sha(p),row=i,normal=a,drunk_like=b))
    if len({(x["normal"],x["drunk_like"]) for x in pairs})!=len(pairs):raise ValueError("duplicate legacy pairs; do not repurpose")
    cfg=dict(experiment="prior_external_unmatched",source_label=source_label,n_pairs=len(pairs),meta=meta,sources=[sha(x) for x in csv_paths],pairs=pairs,method="external standalone text skip first, historical unmatched examples; no matched self question set")
    guard(out/"config.json",cfg)
    raw=out/"raw";raw.mkdir(exist_ok=True);vp=out/"vectors.pt"
    if vp.exists():
        obj=torch.load(vp,map_location="cpu",weights_only=True)
        if obj["config"]!=cfg:raise ValueError("prior vector provenance")
        return vp
    diffs=[]
    for i,r in enumerate(pairs):
        p=raw/f"pair_{i:03d}.pt"
        if p.exists():
            x=torch.load(p,map_location="cpu",weights_only=True)
            if x["pair"]!=r:raise ValueError("legacy pair changed")
        else:
            def cap(text):
                ids=tokenizer(text,add_special_tokens=False)["input_ids"]
                return capture(model,ids,list(range(1,len(ids))))
            x=dict(pair=r,normal_activation=cap(r["normal"]),drunk_activation=cap(r["drunk_like"]));savept(p,x)
        diffs.append(x["drunk_activation"]-x["normal_activation"]);print("legacy matched text rows",len(diffs),"/",len(pairs))
    savept(vp,dict(meta=meta,config=cfg,example_vector=torch.stack(diffs).mean(0)));return vp

