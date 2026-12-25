# Weak MeanFlow v0 の学習過程を調べる実験

CIFAR-10 で、非対角の学習を弱形式にすると、各更新で瞬間速度の誤差と長い区間の生成写像がどう変わるかを調べる。
固定入力で更新前後を測り、同じ更新番号の MeanFlow と照合できるようにする。

## 保存済みの MeanFlow を分析する

[分析①の実行手順](analysis1/README.md) を参照。元論文再現の `mf` を固定し、1 回生成の出力に介入して FID の変化を測る。
既存の学習処理と再開用ファイルは変更しない。

## 使うコード

[weak_v0.py](weak_v0.py) が実験条件を固定し、[train.py](runtime/train.py) の `train_arm` を呼ぶ。
[core.py](runtime/core.py) の `draw`、`coeffs`、`collect`、`update_grad` が順に時刻抽出、試験関数、弱残差の集計、勾配の計算を担う。
[measure.py](runtime/measure.py) が更新前後の指標を計算し、[report.py](runtime/report.py) が CSV と図を出力する。

**起動する条件名は `weak`**。試験関数に ResNet18 の layer2 を使う。
学習コードの同一性を確認できるよう、共通コードには比較用の `mf` と旧条件の `layer2` も残している。
`layer2` は時刻を再抽出して上端境界も採点する別条件。ここでの起動対象は `weak` だけである。
リポジトリ直下の `run_resnet.py` や YAML は読み込まない。

## 学習条件

| 項目 | 値 |
|---|---|
| データ・生成器 | CIFAR-10 32×32、無条件 SongUNet、dropout 0.2、拡張ラベル 6 次元 |
| 更新 | seed 0、20,000 回、実効バッチ 1,024、単一 GPU |
| 時刻 | 独立に 2 個の logit-normal（正規分布の平均 −2、標準偏差 2）を引き、大きい方を t、小さい方を r とする |
| 区間 | 各標本を確率 0.25 で r=t に変更。非対角は確率 0.75。r=0 固定群なし、学習損失の上端境界項なし |
| 最適化 | Adam、β=(0.9, 0.999)、weight decay 0。step 1 の 1e−8 から step 10,001 の 6e−4 まで線形増加し以後一定 |
| EMA | 16 更新ごとに減衰率 0.99995 の 16 乗を適用 |
| 対角 | 速度誤差の二乗和を stop-gradient した適応重みで正規化。p=0.75、ε=0.001 |
| 非対角 | step 1 から弱損失を使用。弱損失の待機・立ち上げ期間なし |
| 校正 | 固定 CNN の統計は 128 枚ずつ 32 回抽出したバッチの非対角部分。損失の勾配ノルム比は micro 32 で 3 回測り中央値を使用 |
| 学習 microbatch | step 1 から 128。対角・非対角を分けて分割し、全体で 1 回更新 |

### step 0 と microbatch

元の実行では micro 32 で初期化して step 0 を保存した。切り替え時のログは step 64 まで進んでいたが、
保存済みの step 0 から再開したため、最初の 64 更新は引き継いでいない。
校正済みの重みと特徴統計を保持し、step 1 から micro 128 を使った。比較対象の mf は micro 32。
分割数で dropout の乱数の割り当てが変わり得るため、校正と更新の micro を区別する。

新規実行では同じ手順を一つのプロセスで再現する。初期化時だけ校正関数に 32 を渡す。
再開時は保存された校正結果を使う。`micro_history.json` に切り替えを記録する。
サーバー上の校正値や学習済み重みは同梱していない。GPU 環境をまたいだ数値の完全一致は保証しない。

## 弱形式の計算

補間を $z_t=(1-t)x+te$、速度を $y=e-x$、変位を $F=(t-r)u_\theta(z_t,r,t)$ とする。
非対角での結合密度 $q(r,t)=2f(r)f(t)$ に対し、時刻の部分積分で次の係数が現れる。

$$
s(t)=\partial_t\log q(r,t)
=\frac{2t-1-(\operatorname{logit}(t)+2)/4}{t(1-t)}.
$$

学習条件 `weak` は中心化した G 形式を使う。$G_\theta=z_t-F$、$z_r=z_t-(t-r)y$ なので、
$G_\theta-z_r=(t-r)y-F$ となる。$D_t=\partial_t+y\cdot\nabla_z$ では $r$ を固定する。
積は試験関数の各成分と RGB 各成分の積である。

$$
k_i=(D_t\phi_i+s(t_i)\phi_i)\big[(t_i-r_i)y_i-F_i\big],\qquad
U=\frac{\|\sum_i k_i\|^2-\sum_i\|k_i\|^2}{n(n-1)d}.
$$

$n$ は実効バッチの非対角件数、$d$ は 1 標本の残差成分数。
microbatch をまたいで和を取り、同じ標本同士の積を除く。有限標本では U が負にもなり得る。
勾配の計算時には同じ dropout マスクで再計算する。

- H は RGB から 5×5 局所平均を引いた高域。
- L は ImageNet 学習済み ResNet18 の layer2 までを固定し、ReLU を SiLU、MaxPool を AvgPool に替えて標準化した特徴。
- LOW は 5×5 と 13×13 の局所平均の差、および 13×13 の平均。

各更新で 64 画素を共有し、固定時間基底 $1, 2t-1, 2r-1, (2t-1)(2r-1)$ を使う。
`heldout_U_G_rt_*` はこの G 形式を測る。比較用の `heldout_U_H/L/LOW` は従来の F 形式
$k_F=(D_t\phi+s\phi)F+\phi y$ と時間基底 2 本を使う。
同じ基底なら部分積分により母集団で $E[k_G]=-E[k_F]$ となるが、有限標本の値や異なる基底の U は一致しない。
U が小さくても有限個のモーメントから平均速度の一意性は保証できない。
H、L、LOW の 0.35、0.35、0.30 は対角に対する勾配ノルム比の目標値。
実際の係数は初期校正で決めて `calibration.json` に保存する。
弱損失の JVP は固定 CNN に使う。生成器の JVP はこの条件では診断のみに使う。

## 実行中の実験との照合

このディレクトリで次を実行する。Python 標準ライブラリだけを使い、GPU、Docker、チェックポイントにはアクセスしない。

```bash
python3 weak_v0.py --check
python3 weak_v0.py --check-run /var/tmp/$(id -un)-mf20k/out/experiments/seed_0/weak
```

前者は学習コードの SHA-256、後者はさらに `settings.json` と `micro_history.json` を確認する。
保存されたハッシュの対象外はレポート、検証、サンプリング補助、新しい起動スクリプト。照合は学習結果や校正値の一致までは検証しない。
改行を LF のまま保存する。別条件を研究する場合はハッシュを固定した再現用の入口と区別し、別の保存先を使う。

## Docker で新規実行する場合

Linux、Docker、NVIDIA Container Toolkit を使用。下記はこのディレクトリから GPU 1 が空いているときの例。
初回に CIFAR-10 とモデル重みをダウンロードする。保存先の既定値は `/var/tmp/<user>-weak-v0-20k` で、環境変数 `STORE` に絶対パスを指定して変更できる。

```bash
bash run.sh prepare
bash run.sh smoke
bash run.sh start 1
bash run.sh status
bash run.sh logs
```

`smoke` は小型モデル・合成データで CPU の 2 更新を確認する。本番データには書き込まない。
停止後に最新保存点から再開する場合は `bash run.sh resume 1` を使う。
同一保存先での重複起動は拒否される。`bash run.sh report` で集計を再生成できる。

## ログの読み方

保存先は `$STORE/out/experiments/seed_0/weak/`。集計ファイルは同じ階層の `plots/` に置く。

| ファイル | 記録内容 |
|---|---|
| train.jsonl | 毎更新の損失、対角件数、勾配ノルム、所要時間、ピークメモリ。詳細計測時は対角・非対角の勾配の余弦類似度も記録 |
| probes.jsonl | 初期値と詳細計測時の raw / EMA。固定テスト画像 160 枚で対角誤差、点ごとの恒等式残差、区間分割の整合性、1 / 16 NFE の差、弱残差を測る |
| updates.jsonl | step 1、10、50、100 と以降 200 ごとに同じ入力で raw の更新前後を比較。to_old16 が負なら更新前の 16 NFE 出力に 1 NFE 出力が近づいた |
| fid.jsonl | 2,000 更新ごとに raw / EMA の 1 NFE FID。CIFAR-10 訓練画像 50,000 枚と生成画像 50,000 枚 |
| latest.pt / step_*.pt | 再開用は初期と 250 更新ごと。評価用は 2,000 更新ごと |

`point` は t が 0.1, 0.3, 0.5, 0.7, 0.9、r=t/2 で最大区間長は 0.45。
`split` は同じ t から 0 へ、直接と t/2 経由を比較する。推論端点 (r,t)=(0,1) は上記の分析①で別に測る。

比較には同一 step・同一種類の指標を使う。両手法で目的関数の定義が違うため、objective の大小だけで優劣を判定できない。
1 NFE と 16 NFE の一致だけでも画質は決まらない。分散や FID と併せて読む。

## 出典

- [Gsunshine/py-meanflow の固定版](https://github.com/Gsunshine/py-meanflow/tree/1f6d72d94247c8fdeb89489acca1a8007a6baf6c/meanflow) の v0 を参照。
  runtime/models の unet.py、groupnorm.py、augment.py、time_sampler.py、ema.py、meanflow.py は同版から無改変で収録。
  元の著作権表示を各ファイルに保持した。[ライセンス](runtime/models/LICENSE) は CC BY-NC-SA 4.0。本実験の追加コードも同条件で提供する。
- [初期の弱形式実装](https://github.com/kazukitakayamas/weak_mean_flow/blob/5f3c7964c4c3f07573fb21469419066d8f2fd4c2/run_resnet.py) に基づき、時刻の扱い、密度補正、バッチ集計、診断を変更。
  mf20k の weak 条件を中心化 G 形式と 4 時間基底で実行する。
