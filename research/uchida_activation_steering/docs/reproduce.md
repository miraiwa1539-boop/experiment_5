# 再現手順
## 保存済みの実測集計を見る（GPUなし）
results/ のCSV/JSONはそのまま閲覧可能。元C/D2の集計入力ZIPを所有している場合に限り、新しい空フォルダへ集計を再実行できる。

    python scripts/aggregate_release.py /path/to/local-authorized-input.zip results_rebuilt

研究原データは未収録。原アーカイブのSHAが同じか source_provenance.json と照合する。集計は原ログの質問や回答本文を公開ファイルとして出さない。原データがなくても公開数値表の閲覧は可能。

## CPUテスト（実測とは別）
    bash scripts/test_cpu.sh

依存は requirements-cpu.txt（NumPy・MatplotlibはD2幾何とレポート用）。GPU・API不要。CPU模擬テストは保存/再開、答え合わせ、数値集計などの確認であり、Qwenの実測性能を保証しない。

## GPU実験用コード（明示実行のみ）
実行者が適切なローカル/Colab環境でQwen3-4B-Instruct-2507の model, tokenizer を既にロードしている前提。必要なTorch/Transformersは利用環境に合わせて準備。自動ダウンロード、認証コード読込、課金設定は入れていない。元研究データは実行前に別フォルダへ安全に置き、OUTPUTは新規フォルダにする。同じフォルダで設定を変えない。

    import sys, os
    from pathlib import Path
    sys.path.insert(0, str(Path("src").resolve()))
    ROOT = Path(os.environ.get("EXPERIMENT_ROOT","research")).resolve()
    OUTPUT = Path(os.environ.get("EXPERIMENT_OUTPUT","outputs")).resolve()
    OUTPUT.mkdir(parents=True,exist_ok=True)

### A / A4 / B
現行v2の画面確認済み設定: RUN_NAME=optimism_pilot_v2、N_QUESTIONS=6、N_INSTRUCTIONS=2、ROLLOUTS=2、SEED=0、MAX_NEW_TOKENS=128、LAYERS=[16]（0始まり）、ALPHAS=[-2,-1.5,-1,-.5,0,.5,1,1.5,2]、抽出候補20/開発8/テスト12問、sampling temperature=.7、top_p=.95。元現行v2ノートブックの取得が完了していないため、これらは画面上確認した設定であってA2/A3実行版全体の完全な復元ではない。

同梱の A 系列歴史的v1 notebook（notebooks/qwen_contrastive_pilot_public.ipynb）についても、A2/A3の原実験実行版との完全一致は未検証。原A1〜A3データ・現在モデルrevisionも完全には収録されていない。既存Aベクトルなどを持つ場合だけ、A4/Bコードを呼ぶ。旧既存実験の結果を上書きしない。

    from b_runner import run
    A = ROOT/"optimism_pilot_v2"
    # 事前レビュー済み質問と必要データがある場合のみ
    run(model,tokenizer,A,OUTPUT/"A4_new",mode="A4",layers=(8,16,24,32),
        ref_layer=16,ref_alpha=.5,n_choice=2,n_free=4,confirm_heldout=True)
    # 例文は利用権限と同一trait／対照関係を確認済みである必要あり
    run(model,tokenizer,A,OUTPUT/"B_new",mode="B",layers=(16,),
        ref_layer=16,ref_alpha=.5,style_csv=str(ROOT/"authorized_external_pairs.csv"),
        pos_col="positive",neg_col="negative",confirm_external_trait=True,confirm_heldout=True)

完全なA2/A3採点データがある場合の校正コード a3_self_judge.py はゲート付き。実際の研究では基準未達なのでA3を自己採点していない。未通過の自己採点を合格に変更しない。

### 拡大C（主な再現対象）
新規AI著作刺激32対は c_expanded_extract_v2.py に固定して含む（実測回答ではない）。新規評価48問題は c_expanded_eval_v2.py 内固定seed・計算で生成する。全件事前に確認する。実測時の旧C基準configがある場合はそのフォルダを REFERENCE とする。ない場合、同じランタイムメタデータに限り、同梱 inputs/c_reference_derived の数値だけから同じターゲット・乱数種で新規比較可能。派生configは旧C完全版ではなく、SHAも異なるため履歴的な厳密再現とは表現しない。環境差でメタデータ検証が失敗する場合は運用環境を確認し、異条件として新計画に記録する。無理にガードを外さない。

    from c_expanded_extract_v2 import extract, PAIRS
    from c_expanded_eval_v2 import bank, freebank, evaluate_choices, evaluate_free
    X = OUTPUT/"C_expanded32_extract_v2"
    REFERENCE = Path("inputs/c_reference_derived").resolve()
    Q = OUTPUT/"C_expanded48_eval_v2"
    # PAIRS / bank(48) / freebank(8) を確認後、実行する
    extract(model,tokenizer,X,n_pairs=32,max_tokens=80,confirm_authored_pairs=True)
    evaluate_choices(model,tokenizer,X,REFERENCE,Q,n_questions=48,multipliers=(1.,2.),
        n_random=2,phase="low",confirm_heldout=True)
    # 同じ設定、同フォルダで高ノルムを追加・再開
    evaluate_choices(model,tokenizer,X,REFERENCE,Q,n_questions=48,multipliers=(1.,2.),
        n_random=2,phase="all",confirm_heldout=True)
    evaluate_free(model,tokenizer,X,REFERENCE,OUTPUT/"C_expanded_free_v3",n_questions=8,
        norm_multiplier=1.,n_random=1,max_tokens=160,confirm_heldout=True)

抽出64短生成＋128再forward、候補診断432 forward、自由生成32。追加の正の対照は別実験（未実行（設計コードのみ））。拡大Cの元48問configを読み、直接system提示3条件を比較。ステアリングなし。

    from c_positive_control import run_choices, run_free
    run_choices(model,tokenizer,Q,OUTPUT/"C_prompt_positive_choices_new",confirm_reviewed=True)
    run_free(model,tokenizer,Q,OUTPUT/"C_prompt_positive_free_new",max_tokens=128,confirm_reviewed=True)

旧外部コーパスの探索的比較 c_expanded_prior_external.py は原例文が利用可能な場合のみ。主32組とは非マッチなので別実験として記録する。初期Cの旧例文11対は元資料を含めないため、完全再現には権限確認済み外部CSVが別途必要。

### D / D2
D1の既存補助コード cd_runner.py：d_extract と d_evaluate。元実験は n_questions=8 と n_questions=2/n_objective=4 の規模で、別実行は別出力。

    from cd_runner import d_extract, d_evaluate
    d_extract(model,tokenizer,OUTPUT/"D1_extract_new",n_questions=8)
    d_evaluate(model,tokenizer,OUTPUT/"D1_extract_new",OUTPUT/"D1_eval_new",
        layer=16,alpha=.5,n_questions=2,n_objective=4)

D2の独立試行。事前基準で適格方向がなければ停止する。

    import orthogonal_d2 as od
    od.screen(model,tokenizer,OUTPUT/"D2_screen_new",confirm_idle=True)
    # selection.json に選定方向があることを確認
    od.factorial(model,tokenizer,OUTPUT/"D2_screen_new",OUTPUT/"D2_factor_new",confirm_idle=True)
    od.evaluate(model,tokenizer,OUTPUT/"D2_factor_new",OUTPUT/"D2_eval_new",confirm_idle=True)

### レポート（原ログがある場合）
    python scripts/report_c_d2.py --root research --output-dir reports --free C_expanded_free_v3 --legacy C_legacy_math40_exploratory_eval_v1 --legacy C_legacy_pooled60_exploratory_eval_v1
    python scripts/report_abcd.py --root research --analysis path/to/existing/analysis --output-dir reports

各コマンドに必要な原ファイル・既存分析フォルダは所有者ローカルのものを明示する。原ログの公開、元データの書き換え、GPU処理は想定しない。

