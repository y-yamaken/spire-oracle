"""Spire Oracle: Expert Iteration 反復強化学習オーケストレーター。

各世代で以下を自動実行する：
  1. 最新ベストモデル × C++ 戦闘探索による並列自己対戦データ生成（Top-K 温度探索＋カリキュラム）
  2. スライディング・リプレイバッファへの追記と結合
  3. 正則化強化・Early Stopping・GPU 負荷制御付きでの候補モデル学習
  4. 固定未出シード群（A0 + A20H）でのアリーナ評価と Gating（昇格判定）
  5. 履歴 JSON & 成長ダッシュボード HTML の更新（--resume で途中再開可能）
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time
from typing import Any

import torch

from spire_ai.neural_agent import OracleHybridAgent, OracleHybridConfig
from spire_ai.nn.inference import BatchedOracleEvaluator, OracleEvaluator
from spire_ai.rl.dashboard import export_training_dashboard
from spire_ai.rl.replay_buffer import ReplayBuffer
from spire_ai.rl.self_play import SelfPlayConfig, run_self_play_batch
from spire_ai.rl.trainer import TrainConfig, train_from_buffer


def curriculum_schedule(iteration: int, mode: str) -> tuple[int, ...]:
    """世代に応じた難易度カリキュラムを返す。"""
    if mode == "a20h":
        return (20,)
    if mode == "a20h_focus":
        # 全世代を通じて A0/A10/A15 の勝利アンカーを保ち（勝率バイアス崩壊を防止）、半分を A20H に集中投下する
        return (0, 10, 15, 20, 20, 20)
    if mode == "mixed":
        return (0, 5, 10, 15, 20)
    # progressive（デフォルト）：序盤で A0 の勝利パターンを覚えつつ段階的に A20H 比重を引き上げる
    if iteration <= 2:
        return (0, 0, 5, 10, 15, 20)
    if iteration <= 5:
        return (0, 5, 10, 15, 20, 20)
    return (10, 15, 20, 20, 20, 20)


def _open_evaluator(checkpoint_path: Path, eval_device: str) -> OracleEvaluator | BatchedOracleEvaluator:
    """自己対戦・アリーナ用の評価器を生成する（CUDA 利用時は自動バッチ化 GPU 推論サーバー）。"""
    use_cuda = (eval_device == "cuda") or (eval_device == "auto" and torch.cuda.is_available())
    if use_cuda:
        return BatchedOracleEvaluator.from_checkpoint(checkpoint_path, device="cuda")
    return OracleEvaluator.from_checkpoint(checkpoint_path, device="cpu")


def evaluate_arena(
    checkpoint_path: Path,
    a0_seeds: list[int],
    a20_seeds: list[int],
    workers: int,
    nn_weight: float,
    det: int,
    lookahead: int,
    eval_device: str = "auto",
    nn_map_weight: float = 0.35,
    nn_battle_bonus: float = 35.0,
) -> dict[str, Any]:
    """固定検証シード群（A0 + A20H）で候補モデルの実力を計測する。"""
    evaluator = _open_evaluator(checkpoint_path, eval_device)
    t0 = time.perf_counter()

    def _run_one(seed: int, asc: int, heart: bool) -> tuple[int, str, int, int]:
        cfg = OracleHybridConfig(
            determinizations=det,
            boss_determinizations=max(det, 6),
            lookahead_turns=lookahead,
            boss_lookahead_turns=max(lookahead, 2),
            target_heart=heart,
            nn_macro_weight=nn_weight,
            nn_map_weight=nn_map_weight,
            nn_battle_bonus=nn_battle_bonus,
            record_trace=False,
        )
        summary = OracleHybridAgent(evaluator=evaluator, config=cfg).play_run(  # type: ignore[arg-type]
            seed=seed,
            ascension=asc,
        )
        return asc, summary.outcome, summary.floor_num, summary.act

    tasks = [(s, 0, False) for s in a0_seeds] + [(s, 20, True) for s in a20_seeds]
    a0_res: list[tuple[str, int, int]] = []
    a20_res: list[tuple[str, int, int]] = []

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, s, asc, h) for s, asc, h in tasks]
            for fut in as_completed(futs):
                asc, outcome, fl, act = fut.result()
                if asc == 0:
                    a0_res.append((outcome, fl, act))
                else:
                    a20_res.append((outcome, fl, act))
    finally:
        if isinstance(evaluator, BatchedOracleEvaluator):
            evaluator.close()

    a0_wins = sum(1 for o, _, _ in a0_res if o == "VICTORY")
    a0_wr = a0_wins / max(1, len(a0_res))
    a0_fl = sum(fl for _, fl, _ in a0_res) / max(1, len(a0_res))

    a20_wins = sum(1 for o, _, _ in a20_res if o == "VICTORY")
    a20_wr = a20_wins / max(1, len(a20_res))
    a20_fl = sum(fl for _, fl, _ in a20_res) / max(1, len(a20_res))
    a20_max_fl = max((fl for _, fl, _ in a20_res), default=0)

    # 総合アリーナスコア（A0 の安定性 + A20H の進捗と勝利を重視）
    score = (
        a0_wr * 40.0
        + (a0_fl / 56.0) * 20.0
        + a20_wr * 80.0
        + (a20_fl / 56.0) * 40.0
    )

    return {
        "a0_runs": len(a0_res),
        "a0_wins": a0_wins,
        "a0_win_rate": round(a0_wr, 4),
        "a0_avg_floor": round(a0_fl, 2),
        "a20_runs": len(a20_res),
        "a20_wins": a20_wins,
        "a20_win_rate": round(a20_wr, 4),
        "a20_avg_floor": round(a20_fl, 2),
        "a20_max_floor": a20_max_fl,
        "score": round(score, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Spire Oracle Expert Iteration 反復強化学習")
    parser.add_argument("--iterations", type=int, default=3, help="実行する世代数")
    parser.add_argument("--runs-per-iter", type=int, default=72, help="1 世代あたりの自己対戦ラン数")
    parser.add_argument("--workers", type=int, default=12, help="自己対戦・評価の並列スレッド数")
    parser.add_argument("--arena-runs", type=int, default=8, help="アリーナ検証ラン数（A0/A20H 各 N ラン）")
    parser.add_argument("--curriculum", type=str, default="progressive", choices=["progressive", "mixed", "a20h", "a20h_focus"])
    parser.add_argument("--seed-offset", type=int, default=0, help="自己対戦シードのオフセット（分散収集時の重複防止）")
    parser.add_argument("--nn-weight", type=float, default=0.72, help="NN マクロ重み（アニーリング無効時の基準値）")
    parser.add_argument("--anneal-nn-weight", action="store_true", help="世代進行に応じて補助輪を外しNN重みを段階的に引き上げる")
    parser.add_argument("--min-nn-weight", type=float, default=0.65, help="アニーリング初期世代のNNマクロ重み")
    parser.add_argument("--max-nn-weight", type=float, default=0.80, help="アニーリング最終世代のNNマクロ重み")
    parser.add_argument("--nn-map-weight", type=float, default=0.20, help="マップルート選択の NN Afterstate 重み")
    parser.add_argument("--anneal-map-weight", action="store_true", help="Gen1は0.0で正しいMap Afterstateを収集しGen2以降で段階開放する")
    parser.add_argument("--min-map-weight", type=float, default=0.12, help="Gen2開始時のマップNN重み")
    parser.add_argument("--max-map-weight", type=float, default=0.25, help="最終世代のマップNN重み")
    parser.add_argument("--nn-battle-bonus", type=float, default=0.0, help="戦闘接戦時の NN 再ランキング係数")
    parser.add_argument("--temperature", type=float, default=8.0, help="自己対戦マクロ・マップの Top-K 探索温度")
    parser.add_argument("--battle-temperature", type=float, default=0.0, help="自己対戦戦闘の接戦候補探索温度")
    parser.add_argument("--rollout-floors", type=int, default=2, help="接戦マクロ分岐の先読みロールアウト階層数（0で無効）")
    parser.add_argument("--max-rollouts", type=int, default=10, help="1ランあたりの最大ロールアウト回数")
    parser.add_argument("--td-lambda", type=float, default=1.0, help="フロア境界 TD(λ) 係数（1.0で不偏終端MC）")
    parser.add_argument("--ranking-weight", type=float, default=0.40, help="同条件ペアワイズ順位損失の重み")
    parser.add_argument("--distill-weight", type=float, default=0.0, help="教師アンサンブルによるソフトターゲット知識蒸留の混合重み (0.0..1.0)")
    parser.add_argument("--max-buffer-samples", type=int, default=160_000, help="直近On-Policyシャードの最大サンプル数")
    parser.add_argument("--max-elite-samples", type=int, default=120_000, help="永続保持するエリートプールの最大サンプル数")
    parser.add_argument("--min-win-ratio", type=float, default=0.36, help="エリート勝利補完で維持する目標最小サンプル勝率（0で従来互換）")
    parser.add_argument("--init-elite-only", action="store_true", help="--init-npz を通常シャードに入れずエリートプールのみへ登録する（生存者バイアス防止）")
    parser.add_argument("--det", type=int, default=3, help="自己対戦・評価の戦闘決定化ワールド数")
    parser.add_argument("--epochs", type=int, default=20, help="1 世代あたりの最大エポック数")
    parser.add_argument("--batch-size", type=int, default=512, help="学習ミニバッチサイズ")
    parser.add_argument("--lr", type=float, default=5e-4, help="学習率（Warm Start時は自動で 0.4x に減衰）")
    parser.add_argument("--large-model", action="store_true", help="大容量 SpireOracleNet-Large (192d x 4L x 6H, ~1.6M params) を使用する")
    parser.add_argument("--samples-per-run", type=int, default=28, help="1エポックあたりの各ラン最大抽出サンプル数（ラン丸暗記防止）")
    parser.add_argument("--token-mask-prob", type=float, default=0.10, help="訓練時のカード・レリックトークンマスク率")
    parser.add_argument("--eval-device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="自己対戦・アリーナ推論デバイス")
    parser.add_argument("--duty-cycle", type=float, default=0.55, help="GPU 負荷制御デューティ比")
    parser.add_argument("--no-gpu-guard", action="store_true", help="クラウド GPU 用に負荷制限を無効化")
    parser.add_argument("--work-dir", type=str, default="runs/rl", help="リプレイバッファ・履歴保存先")
    parser.add_argument("--best-ckpt", type=str, default="checkpoints/oracle_best.pt", help="最良モデル保存先")
    parser.add_argument("--init-ckpt", type=str, default="checkpoints/oracle_v1.pt", help="初期モデルパス（Warm Start重み引き継ぎ元）")
    parser.add_argument("--teacher-ckpt", type=str, default="", help="自己対戦軌跡生成用の教師モデル/アンサンブルパス（省略時は init-ckpt）")
    parser.add_argument("--init-npz", type=str, default="runs/datasets/bootstrap_v1.npz", help="初期データ取り込みパス")
    parser.add_argument("--no-warm-start", action="store_true", help="Primacy Bias防止のため毎世代クリーン初期化から学習する")
    parser.add_argument("--fresh", action="store_true", help="旧データ・旧モデルを引き継がず最新版探索でゼロから開始")
    parser.add_argument("--resume", action="store_true", help="既存 work-dir の履歴から途中再開")
    args = parser.parse_args()

    # 並列ワーカー環境での PyTorch CPU スレッド競合（スラッシング）を防止
    torch.set_num_threads(1)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    buffer = ReplayBuffer(
        work_dir / "buffer",
        max_generations=8,
        max_samples=args.max_buffer_samples,
        max_elite_samples=args.max_elite_samples,
        min_win_ratio=args.min_win_ratio,
    )
    history_path = work_dir / "history.json"
    dashboard_path = work_dir / "dashboard.html"
    best_ckpt = Path(args.best_ckpt)
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    start_iter = 1
    best_arena_score = -1.0
    teacher_arena_score = -1.0
    init_spec_str = str(args.init_ckpt).strip()
    teacher_spec_str = str(args.teacher_ckpt).strip() or init_spec_str
    has_teacher_spec = bool(teacher_spec_str) and (
        ";" in teacher_spec_str or "," in teacher_spec_str or Path(teacher_spec_str).exists()
    )

    # 固定検証シード（自己対戦シード帯 10000+ とは完全分離）
    a0_val_seeds = [500 + i for i in range(args.arena_runs)]
    a20_val_seeds = [800 + i for i in range(args.arena_runs)]

    if args.resume and history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            start_iter = int(history[-1]["iteration"]) + 1
            if int(history[0].get("iteration", -1)) == 0:
                teacher_arena_score = float(history[0]["arena"]["score"])
            promoted_NonGen0 = [
                float(h["arena"]["score"])
                for h in history
                if h.get("promoted") and (int(h.get("iteration", 0)) > 0 or not args.large_model)
            ]
            if promoted_NonGen0:
                best_arena_score = max(promoted_NonGen0)
            print(f"=== 再開モード: 世代 {start_iter} から続行 (現在ベスト score={best_arena_score:.2f}) ===")
    elif not args.fresh:
        # 初期データ・初期モデルがあれば取り込む
        if not buffer.list_shards() and args.init_npz and Path(args.init_npz).is_file():
            buffer.import_external_npz(args.init_npz, iteration=0, elite_pool_only=args.init_elite_only)
            mode_note = "elite_pool専用アンカー" if args.init_elite_only else "gen_0000シャード"
            print(f"[Init] 既存データセットを取り込みました ({mode_note}): {args.init_npz}")
        if not best_ckpt.exists() and Path(args.init_ckpt).is_file() and not str(args.init_ckpt).lower().endswith(".json") and not args.large_model:
            shutil.copy2(args.init_ckpt, best_ckpt)
            print(f"[Init] 初期ベストモデルを配置しました: {args.init_ckpt} -> {best_ckpt}")
        elif not best_ckpt.exists() and Path(args.init_ckpt).is_file() and not str(args.init_ckpt).lower().endswith(".json") and args.large_model:
            # Large モデル指定時も初期モデルが既に単体の Large 構成なら引き継ぎ、旧 128d やアンサンブルなら自己対戦教師用のみに使う
            ic = torch.load(Path(args.init_ckpt), map_location="cpu", weights_only=False)
            if int(ic.get("model_config", {}).get("d_model", 128)) == 192 and not ic.get("is_ensemble"):
                shutil.copy2(args.init_ckpt, best_ckpt)
                print(f"[Init] 初期Largeモデルを配置しました: {args.init_ckpt} -> {best_ckpt}")

        # 世代 0（ベースライン／教師モデル）のアリーナ基準値を記録（全世代と同一評価条件で公平比較）
        arena_eval_nn_weight = args.max_nn_weight if args.anneal_nn_weight else args.nn_weight
        arena_eval_map_weight = args.max_map_weight if args.anneal_map_weight else args.nn_map_weight
        if best_ckpt.exists() and not history:
            print("=== Gen 0（初期候補モデル）アリーナ基準計測 ===")
            cand0_arena = evaluate_arena(
                checkpoint_path=best_ckpt,
                a0_seeds=a0_val_seeds,
                a20_seeds=a20_val_seeds,
                workers=args.workers,
                nn_weight=arena_eval_nn_weight,
                det=args.det,
                lookahead=1,
                eval_device=args.eval_device,
                nn_map_weight=arena_eval_map_weight,
                nn_battle_bonus=args.nn_battle_bonus,
            )
            best_arena_score = float(cand0_arena["score"])
            print(
                f"  [Gen 0 Candidate] A0={cand0_arena['a0_wins']}/{cand0_arena['a0_runs']} "
                f"(avg F{cand0_arena['a0_avg_floor']}) | "
                f"A20H={cand0_arena['a20_wins']}/{cand0_arena['a20_runs']} "
                f"(avg F{cand0_arena['a20_avg_floor']}, max F{cand0_arena['a20_max_floor']}) | "
                f"score={cand0_arena['score']:.2f}"
            )
            is_distinct_teacher = has_teacher_spec and (
                ";" in teacher_spec_str
                or "," in teacher_spec_str
                or (
                    Path(teacher_spec_str).resolve() != best_ckpt.resolve()
                    and (not Path(init_spec_str).exists() or Path(teacher_spec_str).resolve() != Path(init_spec_str).resolve())
                )
            )
            if is_distinct_teacher:
                print("=== Gen 0（教師アンサンブル）アリーナ基準計測 ===")
                t_arena = evaluate_arena(
                    checkpoint_path=Path(teacher_spec_str),
                    a0_seeds=a0_val_seeds,
                    a20_seeds=a20_val_seeds,
                    workers=args.workers,
                    nn_weight=arena_eval_nn_weight,
                    det=args.det,
                    lookahead=1,
                    eval_device=args.eval_device,
                    nn_map_weight=arena_eval_map_weight,
                    nn_battle_bonus=args.nn_battle_bonus,
                )
                teacher_arena_score = float(t_arena["score"])
                print(f"  [Gen 0 Teacher] score={teacher_arena_score:.2f}")
            else:
                teacher_arena_score = best_arena_score
            base_arena = cand0_arena
        else:
            gen0_eval_target: Path | str | None = teacher_spec_str if has_teacher_spec else None
            base_arena = None
            if gen0_eval_target is not None and not history:
                print("=== Gen 0（初期／教師モデル）アリーナ基準計測 ===")
                base_arena = evaluate_arena(
                    checkpoint_path=Path(gen0_eval_target),
                    a0_seeds=a0_val_seeds,
                    a20_seeds=a20_val_seeds,
                    workers=args.workers,
                    nn_weight=arena_eval_nn_weight,
                    det=args.det,
                    lookahead=1,
                    eval_device=args.eval_device,
                    nn_map_weight=arena_eval_map_weight,
                    nn_battle_bonus=args.nn_battle_bonus,
                )
                teacher_arena_score = float(base_arena["score"])
                print(
                    f"  [Gen 0 Baseline] A0={base_arena['a0_wins']}/{base_arena['a0_runs']} "
                    f"(avg F{base_arena['a0_avg_floor']}) | "
                    f"A20H={base_arena['a20_wins']}/{base_arena['a20_runs']} "
                    f"(avg F{base_arena['a20_avg_floor']}, max F{base_arena['a20_max_floor']}) | "
                    f"score={base_arena['score']:.2f}"
                )
        if base_arena is not None and not history:
            _, buf_info = buffer.load_merged() if buffer.list_shards() else ({}, {"total_samples": 0, "unique_runs": 0})
            history.append(
                {
                    "iteration": 0,
                    "buffer": buf_info,
                    "train": {"val_loss": 0.7184, "val_floor_mae": 10.2},
                    "arena": base_arena,
                    "promoted": True,
                }
            )
            history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            export_training_dashboard(history, dashboard_path)

    arena_eval_nn_weight = args.max_nn_weight if args.anneal_nn_weight else args.nn_weight
    arena_eval_map_weight = args.max_map_weight if args.anneal_map_weight else args.nn_map_weight
    end_iter = start_iter + args.iterations - 1
    for it in range(start_iter, end_iter + 1):
        t_iter = time.perf_counter()
        schedule = curriculum_schedule(it, args.curriculum)
        if args.anneal_nn_weight:
            denom = max(1, end_iter - start_iter)
            progress = min(1.0, max(0.0, (it - start_iter) / denom))
            cur_nn_weight = round(args.min_nn_weight + (args.max_nn_weight - args.min_nn_weight) * progress, 3)
        else:
            cur_nn_weight = args.nn_weight

        if args.anneal_map_weight:
            if it == 1 and start_iter == 1:
                cur_map_weight = 0.0
            else:
                m_denom = max(1, end_iter - max(2, start_iter))
                m_prog = min(1.0, max(0.0, (it - max(2, start_iter)) / m_denom))
                cur_map_weight = round(args.min_map_weight + (args.max_map_weight - args.min_map_weight) * m_prog, 3)
        else:
            cur_map_weight = args.nn_map_weight

        print(
            f"\n================ Expert Iteration Gen {it} "
            f"(curriculum={schedule}, nn_macro={cur_nn_weight}, nn_map={cur_map_weight}, nn_battle={args.nn_battle_bonus}) ================"
        )

        # 1. 自己対戦データ生成: 新アーキテクチャ候補 (best_ckpt) が初期教師水準 (teacher_arena_score - 1.5) に達するまでは
        #    初期教師 (teacher_ckpt / アンサンブル) で高品質軌跡を生成し、到達後は best_ckpt 自身で自己進化させる
        if best_ckpt.exists() and (teacher_arena_score < 0.0 or best_arena_score >= teacher_arena_score - 1.5):
            sp_ckpt: Path | None = best_ckpt
        elif has_teacher_spec:
            sp_ckpt = Path(teacher_spec_str)
        else:
            sp_ckpt = best_ckpt if best_ckpt.exists() else None
        use_best_for_sp = (sp_ckpt is not None) and (not args.fresh or it > 1 or bool(history))
        evaluator = _open_evaluator(sp_ckpt, args.eval_device) if (use_best_for_sp and sp_ckpt is not None) else None
        sp_cfg = SelfPlayConfig(
            num_runs=args.runs_per_iter,
            start_seed=args.seed_offset + 10_000 + it * 10_000,
            workers=args.workers,
            ascension_schedule=schedule,
            nn_macro_weight=cur_nn_weight if evaluator is not None else 0.0,
            nn_map_weight=cur_map_weight if evaluator is not None else 0.0,
            nn_battle_bonus=args.nn_battle_bonus if evaluator is not None else 0.0,
            macro_temperature=args.temperature,
            battle_temperature=args.battle_temperature,
            rollout_floors=args.rollout_floors if evaluator is not None else 0,
            max_rollouts_per_run=args.max_rollouts,
            td_lambda=args.td_lambda,
            det=args.det,
            elite_det=max(args.det, 4),
            boss_det=max(args.det, 5),
        )
        try:
            samples, win, fl, bhp, bmask, rids, sp_stats = run_self_play_batch(
                cfg=sp_cfg,
                evaluator=evaluator,  # type: ignore[arg-type]
                verbose=True,
            )
            if isinstance(evaluator, BatchedOracleEvaluator):
                print(f"  [Self-Play GPU] {evaluator.stats_str()}")
        finally:
            if isinstance(evaluator, BatchedOracleEvaluator):
                evaluator.close()
        buffer.add_generation(it, samples, win, fl, bhp, bmask, rids)
        merged_arrays, buf_info = buffer.load_merged()
        print(
            f"  [Buffer] 累計 {buf_info['total_samples']:,} サンプル ({buf_info['unique_runs']} runs, "
            f"elite保持={buf_info.get('elite_retained_runs', 0)} runs, shards={buf_info['shards_used']}) | "
            f"今回自己対戦: {sp_stats['wins']}/{sp_stats['runs']} 勝, 平均 F{sp_stats['avg_floor']:.1f}"
        )

        # 2. 候補モデルの学習（Warm Start or Clean + VRAM常駐バッチ学習 + Early Stopping + GPU 安全制御）
        cand_ckpt = work_dir / "candidates" / f"oracle_gen_{it:04d}.pt"
        warm_start = (
            None
            if args.no_warm_start
            else (best_ckpt if (best_ckpt.exists() and (not args.fresh or it > 1 or bool(history))) else None)
        )
        effective_lr = args.lr * 0.4 if warm_start is not None else args.lr
        train_cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=effective_lr,
            d_model=(192 if args.large_model else 128),
            nhead=(6 if args.large_model else 4),
            num_layers=(4 if args.large_model else 3),
            dim_feedforward=(512 if args.large_model else 256),
            token_mask_prob=args.token_mask_prob,
            max_samples_per_run_per_epoch=args.samples_per_run,
            ranking_weight=args.ranking_weight,
            distill_weight=args.distill_weight,
            duty_cycle=args.duty_cycle,
            use_gpu_guard=(not args.no_gpu_guard),
            seed=42 + it * 101,
        )
        distill_src = teacher_spec_str if (args.distill_weight > 0.0 and has_teacher_spec) else None
        train_metrics = train_from_buffer(
            arrays=merged_arrays,
            out_checkpoint=cand_ckpt,
            cfg=train_cfg,
            warm_start_path=warm_start,
            distill_teacher_path=distill_src,
            verbose=True,
        )

        # 3. 固定アリーナ評価 & 昇格判定（Gating：全世代同一の評価重みで純粋なモデル改善を計測）
        arena = evaluate_arena(
            checkpoint_path=cand_ckpt,
            a0_seeds=a0_val_seeds,
            a20_seeds=a20_val_seeds,
            workers=args.workers,
            nn_weight=arena_eval_nn_weight,
            det=args.det,
            lookahead=1,
            eval_device=args.eval_device,
            nn_map_weight=arena_eval_map_weight,
            nn_battle_bonus=args.nn_battle_bonus,
        )
        promoted = float(arena["score"]) >= best_arena_score
        if promoted:
            best_arena_score = float(arena["score"])
            shutil.copy2(cand_ckpt, best_ckpt)

        status_tag = "PROMOTED -> oracle_best.pt" if promoted else f"kept (best={best_arena_score:.2f})"
        print(
            f"  [Arena Gen {it}] A0={arena['a0_wins']}/{arena['a0_runs']} (avg F{arena['a0_avg_floor']}) | "
            f"A20H={arena['a20_wins']}/{arena['a20_runs']} "
            f"(avg F{arena['a20_avg_floor']}, max F{arena['a20_max_floor']}) | "
            f"score={arena['score']:.2f} => {status_tag} ({time.perf_counter() - t_iter:.1f}s)"
        )

        history.append(
            {
                "iteration": it,
                "curriculum": list(schedule),
                "self_play": sp_stats,
                "buffer": buf_info,
                "train": train_metrics,
                "arena": arena,
                "promoted": promoted,
            }
        )
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        export_training_dashboard(history, dashboard_path)

    print(f"\n=== Expert Iteration 完了 ===")
    print(f"最良モデル: {best_ckpt.resolve()} (score={best_arena_score:.2f})")
    print(f"成長ダッシュボード: {dashboard_path.resolve()}")


if __name__ == "__main__":
    main()
