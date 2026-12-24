# 実験索引
「実測」は過去の研究実行を指す。コードが動くことと仮説が支持されたことは別。C/D2は保存済み原JSONをローカルで再集計、その他は確認済み研究記録（ここでは原JSON/CSV再取得不可）から転記した集計である。

|ID|実測の範囲|主なコード・再現性|状態|
|---|---|---|---|
|A1|24対から11対採用・全36層ベクトル|歴史v1 notebook（notebooks/qwen_contrastive_pilot_public.ipynb）、現行v2元コードは未収録|実測記録あり。正確な原設定・ベクトルなし|
|A2|8問×9係数=72、外部評点|同上・analyze.py pilot|記録済み集計のみ|
|A3|36層・4問、292回答|analyze.py pilot / a3_self_judge.py（診断・校正）|全件トークン上限到達、特性評点未実施。自己採点校正失敗|
|A4|L8/16/24/32、64生成|b_runner.py mode=A4 / summarize_b.py|予備比較、自由文未採点|
|B|2方式各11対、66生成|b_runner.py / summarize_b.py|比較実測、自己生成優位未確認|
|C1/C2|各11対、56自由生成、4条件|cd_runner.py / summarize_cd.py|厳密一致に床効果、形式と内容を区別|
|C補足|12問×4=48候補診断|c_choice_probe.py は元float32 v1（途中失敗）。実行版float64 v2の完全一致ソースなし|v2結果のみ記録、全条件8/12|
|拡大C32/48|32対ずつ、新規48問、432 forward|c_expanded_extract_v2.py / c_expanded_eval_v2.py|主比較・2ノルム2ランダム対照、数値集計収録|
|拡大C自由|8問×4=32生成|c_expanded_eval_v2.py evaluate_free|厳密、内容、未解析、打切りを別計測|
|C旧外部|旧40/60対、各240候補診断|c_expanded_prior_external.py|非マッチ探索、原旧例文未収録|
|C直接prompt対照|48×3 forward＋8×3生成の設計|c_positive_control.py|コードと模擬テスト。実験未実行（設計コードのみ）|
|D1|8×4抽出、30生成|cd_runner.py / summarize_cd.py|方向類似あり、加算等価でない|
|D2 screen|4軸、8問×8条件=64生成|orthogonal_d2.py screen|6組×36層の幾何データ収録|
|D2 factor|独立16×4=64抽出|orthogonal_d2.py factorial|共通基準の相互作用残差、36層の集計収録|
|D2行動|新10問×5=50生成|orthogonal_d2.py evaluate|全条件同率、独立効果未確認|
|集中様|6対、4場面×3負荷×4=48診断|focus_pilot.py|記録上は改善・自己生成優位未確認。探索|
|Eデモ|実演ログと準備記録がある|公開候補では未収録|過去の単一実演と最新デモの準備を区別。実演の再現性保証なし|

※ 元のfloat32 C補足コードは集中様・その他の補助モジュールが共用するユーティリティの依存でもあるため残しています。既知の数値正規化失敗があり、これを完遂したv2コードと表現しないこと。拡大Cと直接prompt対照の候補計算はfloat64で別実装。

