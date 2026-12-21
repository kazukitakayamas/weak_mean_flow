# 分析①　元論文再現の出力を同じ量だけ動かして比較する

元論文を再現した `arm=mf` の重みを固定し、1 回生成画像と参照画像の差を調べる。推論時の診断のみを行う。学習、学習ログの変更、採用する検出器の決定は行わない。

## 14,000 step のみ手元にある場合

Windows のコマンドプロンプトで、配布 ZIP と自分の `step_014000.pt` を Downloads に置いて実行する。作業には Python 3.10 以上を推奨する。梱包に PyTorch は不要。

```bat
cd /d "%USERPROFILE%\Downloads"
python mf14k.zip pack
python mf14k_run.zip check
```

別のフォルダにある場合は `python mf14k.zip pack "D:\models\step_014000.pt"` のように指定する。元ファイルは維持する。既に mf14k_run.zip がある場合は別の作業ディレクトリを使う。check はアーカイブの整合性を検証する。学習条件、step、重みの形状は実行時に照合する。自分の信頼できるファイルのみ使用する。

### GPU サーバーに持ち込む場合

自分のサーバーに mf14k_run.zip だけを転送する。Linux 上で以下を実行する。自分が使用できる GPU 番号と、既存の mf20k Docker イメージ名に合わせる。既定のイメージは mf20k-ユーザー名:v0。キャッシュと結果はカレントディレクトリの mf14k_work に保存する。

```bash
nvidia-smi
docker image ls
python3 mf14k_run.zip run --gpu 0 --image "mf20k-$(id -un):v0" --micro 8
```

互換イメージがない場合はこのリポジトリの experiments/mf20k に移動して `docker build -t "mf14k-$(id -un):v1" .` を実行し、上の `--image` も変更する。オプション `--memory-gib 10` は PyTorch の CUDA メモリ割当上限を指定する。GPU 全体の使用量を保証するものではない。実行直前に空き容量を確認する。

### ローカル Python で実行する場合

PyTorch 2.7.1、torchvision 0.22.1、torchmetrics 1.7.4、torch-fidelity 0.3.0、NumPy、Pillow、tqdm のある環境で `python mf14k_run.zip run --local` を実行する。CUDA がない場合は CPU で動作するが本評価には時間がかかる。初回は CIFAR-10 と Inception の取得にネット接続が必要。キャッシュがある場合は再利用する。

成功時は表示された mf14k_results.zip のみで集計を共有できる。重みは含まれない。作業ディレクトリを実行ごとに分けるので以前の結果は残る。処理中に中断した場合、DONE がないフォルダは未完了として扱う。

## 評価手順

1. 主解析は 14,000 step の RAW。ノイズを共通にし、生成 5,000 枚、実画像は CIFAR-10 訓練データ 50,000 枚。既存の監査と同じ CPU 乱数 seed 557734、64 件単位、クリップと 8 bit 量子化で FID を計算する。学習ログの FID-50k とは分ける。
2. 同じ重みで 1-NFE と 16-NFE を求める。後者は比較用の出力で、正解画像とはみなさない。任意で `--reference ode` により対角速度の Heun 20 分割を使える。
3. 差分「参照 − 1-NFE」を半径 0.125 と 0.25 cycles/pixel で低・中・高域に直交分解する。低域に DC を含む。これは既存監査の path.csv と同じ区分で、学習中の H/L/LOW とは異なる。
4. 画像ごとに、3 帯域の最小 RMS と指定した上限（既定 0.02、画像スケール −1〜1）の小さい方を共通の移動量とする。極小の場合は全方向をゼロにする。各帯域と全帯域方向のそれぞれで、参照に近づける補正とその逆を比較する。量子化前の移動量を一致させ、基準・参照を加えた計 10 条件を同じノイズで測る。
5. 確認には別シード（例 `--seed 557735`）、異なる強度（例 `--rms 0.01`）、別参照を個別に使う。単一の FID 差から因果関係や検出方法を決めない。

### 結果の読み方

- interventions.csv の fid_gain は基準の 1-NFE FID から介入後 FID を引いた値。正なら改善。toward と away の両方が改善する場合、方向の効果と断定しない。fid_mean と fid_cov は特徴平均と共分散に由来する FID 項。
- move_rms は実際の移動量。clip_fraction は範囲外画素成分の割合。pixel_mse_to_ref は参照との距離。routes.png は CSV と同じ行順で先頭 8 件を並べる。
- point_long_y は条件付き速度、point_long_v は自身の瞬間速度を用いた点残差の MSE。split_long は直接と 0.5 経由の MSE。いずれも (r,t)=(0,1) で固定 160 件を使った**介入前**の参考値で、全行で共通。JVP はこの診断のみで使う。
- 推定できるのはその時点で指定した出力補正に対する FID の感度。重み更新の効果、真の平均速度、別時点の変化は特定できない。①で見つけた現象をもとに②で検出条件を定め、独立標本での検証後に③で学習への効果を調べる。

## リポジトリからの実行

experiments/mf20k で実行する。Dockerfile の既存イメージではこのディレクトリを別途マウントする。学習コードの照合対象外に配置している。

```bash
python3 analysis1/test_analysis.py
python3 analysis1/summarize.py audit_results_base.zip
python3 analysis1/intervene.py /path/to/step_014000.pt --data /data --out /out/mf14k --download
python3 analysis1/launch.py build mf14k.zip
```

summarize.py は標準ライブラリだけで既存監査 ZIP の path.csv と quality.csv を集計する。err_low, err_mid, err_high の和が gap16 と一致することを確認し、前時点より帯域別 MSE が減少した同一標本の件数も出力する。過去の集計と今回の介入は別実験として扱う。

本ツールは kazukitakayamas/weak_mean_flow の mf20k と Gsunshine/py-meanflow に基づく。収録コードの著作権表示と runtime/models/LICENSE を参照。追加コードは CC BY-NC-SA 4.0。
