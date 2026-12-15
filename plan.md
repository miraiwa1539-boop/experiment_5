# LLM自由課題：モデルの中をいじって人格を変える（Activation Steering）

オープンLLMの内部に「人格ベクトル」を足して、学習なしで性格を変える。
人格（酔っぱらい、MBTIなど?）を変えたとき、口調と能力がどう変わるかを数値で測る。

## 仕組み
1. 「その人格の文」と「普通の文」を内容をそろえて対で用意する
2. 層 $\ell$ の内部ベクトル $h_\ell$ の平均の差を人格ベクトルにする

$$v_\ell = \overline{h_\ell(\text{人格})} - \overline{h_\ell(\text{普通})}$$

3. 生成中にそれを $\alpha$ 倍して足す（$\alpha$ = 人格の強さ）

$$h_\ell \leftarrow h_\ell + \alpha\, v_\ell$$

## 使うもの
- モデル：Qwen3-4B-Instruct-2507 Colab T4?
- Sol：対の文の生成?
- Luna：大量の採点?
- デモ：Gradioのスライダーで人格をリアルタイムに変える?
- GitHub：コード、対の文データ、人格ベクトルを公開
