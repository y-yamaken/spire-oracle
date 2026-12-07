# Spire Oracle (`spire-oracle`)

Slay the Spire の最高難度 **A20H（Ascension 20 + Heart）** 攻略を目指す、階層型ハイブリッド探索 × 思考可視化 AI プロジェクトです。

## コンセプトと独自性

- **ミクロ（戦闘）× マクロ（戦略）のハイブリッド設計**
  - **戦闘（ミクロ）**: 山札の引き順を複数サンプリングする不完全情報先読み探索（Determinized Search）と盤面評価モデルにより、精密なリーサル計算・被弾最小化を実現します。
  - **戦略（マクロ）**: カードピック・ルート選択・ショップ・レリック判断を、将来的に他キャラクターへ拡張しやすいセット／Transformer 構造のモデルで学習します。
- **思考の可視化（Explainable AI / 参謀機能）**
  - 行動選択の根拠（期待残 HP・リーサル確率・カードピック期待値）を人間が読める形で出力・可視化し、将来的には実ゲーム（`CommunicationMod`）連携での参謀 UI を目指します。
- **省負荷・クラウド分離運用**
  - 手元 PC は開発・デバッグ・低負荷テストに限定し、A20H 向けの大規模学習はクラウド GPU（Runpod 等）へオフロードする設計です。

## 開発ロードマップ

- [x] **Phase 0**: `sts_lightspeed` シミュレーター基盤と独自 C++ Python 拡張 `spire_core` の構築
- [x] **Phase 1**: 戦闘特化探索（Determinized Search）＋簡易マクロ評価による A0 クリア＆思考可視化プロトタイプ
- [x] **Phase 2**: キャラ非依存の盤面評価・マクロ NN 導入とブートストラップ学習
- [x] **Phase 3**: Expert Iteration 反復強化学習パイプライン・リプレイバッファ・クラウド GPU オフロード対応
- [ ] **Phase 4**: Steam 版 `CommunicationMod` 連携（自動プレイ / 参謀 UI）＆他キャラ拡張

## セットアップ & ビルド

```powershell
# 1. シミュレーター取得（未取得の場合）
git clone https://github.com/gamerpuppy/sts_lightspeed.git third_party/sts_lightspeed
git -C third_party/sts_lightspeed submodule update --init --depth 1 json

# 2. C++ 拡張モジュール (spire_core) のビルド（Windows / MSVC）
powershell -ExecutionPolicy Bypass -File scripts\build_core.ps1 -Jobs 8

# 3. テストとスループット計測
.venv\Scripts\python.exe -m pytest
$env:PYTHONPATH="src"; .venv\Scripts\python.exe scripts\benchmark_env.py
```

## Expert Iteration（強化学習）の実行

```powershell
# ローカル PC 向け（RTX 5090 負荷制御 duty=55%・途中再開対応）
$env:PYTHONPATH="src"
.venv\Scripts\python.exe scripts\run_expert_iteration.py `
  --iterations 5 --runs-per-iter 72 --workers 12 --duty-cycle 0.55 --resume
```

```bash
# Linux / Runpod クラウド GPU 向け（ビルド＋大規模反復学習）
bash scripts/build_core.sh
ITERATIONS=30 RUNS_PER_ITER=240 bash scripts/run_cloud_train.sh
```
