"""Colab L4 / A100 向け Gumbel AlphaZero (Macro + Combat バッチ木探索) 連続自己対戦デーモン。

特徴:
- ローカル PC を一切使わず、Colab VM (12 vCPU + L4/A100 GPU) 上でセッション時間上限まで連続自己対戦を回す。
- 毎世代完了ごとに `alphazero_latest.pt`・`history.json`・`elite_a20h.npz` をアトミック保存し、
  いつでも無損失でチェックポイント回収および途中再開 (`--resume`) が可能。
- アリーナ検証 32 シード (A0 500..515 / A20H 800..815) でベスト更新時のみ `alphazero_best.pt` を昇格し、
  併せて未知 64 シード (A0 3000..3031 / A20H 4000..4031) の Gumbel MCTS 成績を `best_eval_64.json` に記録する。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from spire_ai import spire_core
from spire_ai.ppo import (
    GumbelAlphaZeroTrainer,
    GumbelReplayBuffer,
    GumbelSearchParams,
    PersistentEpisodeTracker,
    PolicyModelConfig,
    SpirePolicyNet,
    collect_gumbel_selfplay,
    evaluate_gumbel_fixed_panel,
    load_policy_checkpoint,
    save_policy_checkpoint,
)


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_ckpt(
    path: Path,
    model: SpirePolicyNet,
    ema: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    metrics: dict[str, Any] | None = None,
) -> None:
    tmp = path.with_suffix(".tmp.pt")
    save_policy_checkpoint(tmp, model=model, ema=ema, optimizer=optimizer, step=step, metrics=metrics)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gumbel AlphaZero 連続自己対戦・評価デーモン")
    parser.add_argument("--init-ckpt", type=str, default="checkpoints/ppo_policy_v2_best.pt")
    parser.add_argument("--work-dir", type=str, default="runs/alphazero_l4")
    parser.add_argument("--preset", type=str, default="base", choices=["tiny", "base", "large"])
    parser.add_argument("--max-generations", type=int, default=1000, help="連続実行する最大世代数")
    parser.add_argument("--num-envs", type=int, default=64, help="並列自己対戦ゲーム数")
    parser.add_argument("--env-threads", type=int, default=12, help="C++ 並列スレッド数")
    parser.add_argument("--rollout-steps", type=int, default=64, help="1世代あたりの各環境ステップ数")
    parser.add_argument("--asc-schedule", type=str, default="0,10,15,20,20,20,20,20")
    parser.add_argument("--start-seed", type=int, default=1000000)

    parser.add_argument("--selfplay-sims", type=int, default=64, help="自己対戦時の1手あたり Gumbel MCTS 探索数")
    parser.add_argument("--selfplay-worlds", type=int, default=8, help="決定化ワールド数")
    parser.add_argument("--max-depth", type=int, default=20, help="MCTS 最大先読み深さ")
    parser.add_argument("--wave-size", type=int, default=8, help="1ツリーあたりの並列 Virtual-Loss 葉数")
    parser.add_argument("--temperature", type=float, default=0.25, help="自己対戦の行動選択温度")

    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--updates-per-gen", type=int, default=40, help="1世代あたりのミニバッチ勾配更新回数")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--min-replay-samples", type=int, default=16384, help="勾配更新を開始する最小完走サンプル数")
    parser.add_argument("--value-warmup-gens", type=int, default=4, help="バッファ到達後に幹を凍結して価値頭のみ校正する世代数")
    parser.add_argument("--replay-chunks", type=int, default=36, help="保持する直近チャンク数")

    parser.add_argument("--eval-every", type=int, default=4, help="アリーナ32検証を行う世代間隔")
    parser.add_argument("--eval-sims", type=int, default=256, help="アリーナ・未知64評価時の1手あたり Gumbel MCTS 探索数")
    parser.add_argument("--resume", action="store_true", help="work-dir 内の最新状態から自動再開")
    args = parser.parse_args()

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = work_dir / "alphazero_latest.pt"
    best_ckpt = work_dir / "alphazero_best.pt"
    history_path = work_dir / "history.json"
    best_64_path = work_dir / "best_eval_64.json"
    elite_npz_path = work_dir / "elite_a20h.npz"

    history: list[dict[str, Any]] = []
    start_gen = 1
    best_arena_key = (-1, -1.0, -1.0)  # (a20_wins, score, a20_avg_floor)
    global_decisions = 0

    if args.resume and latest_ckpt.exists():
        raw_ckpt = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        cfg = PolicyModelConfig(**raw_ckpt["config"])
        model = SpirePolicyNet(cfg).to(dev)
        model.load_state_dict(raw_ckpt["model_state"], strict=True)
        trainer = GumbelAlphaZeroTrainer(model=model, device=dev, lr=args.lr)
        if "ema_state" in raw_ckpt:
            trainer.ema.shadow.load_state_dict(raw_ckpt["ema_state"], strict=True)
        if "optimizer_state" in raw_ckpt:
            trainer.optimizer.load_state_dict(raw_ckpt["optimizer_state"])
        global_decisions = int(raw_ckpt.get("step", 0))
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            for row in history:
                if row.get("gen", 0) >= start_gen:
                    start_gen = int(row["gen"]) + 1
                ar = row.get("arena_mcts")
                if isinstance(ar, dict):
                    cand_key = (int(ar.get("a20_wins", 0)), float(ar.get("score", 0.0)), float(ar.get("a20_avg_floor", 0.0)))
                    if cand_key > best_arena_key:
                        best_arena_key = cand_key
        print(f"[Resume] {latest_ckpt} から再開: start_gen={start_gen}, decisions={global_decisions:,}, best_key={best_arena_key}", flush=True)
    elif args.init_ckpt and Path(args.init_ckpt).exists():
        model, ckpt_meta = load_policy_checkpoint(args.init_ckpt, device=dev, use_ema=True)
        trainer = GumbelAlphaZeroTrainer(model=model, device=dev, lr=args.lr)
        print(f"[Init] ウォームスタート: {args.init_ckpt} (params={sum(p.numel() for p in model.parameters()):,}, dev={dev})", flush=True)
    else:
        model = SpirePolicyNet(PolicyModelConfig.preset(args.preset)).to(dev)
        trainer = GumbelAlphaZeroTrainer(model=model, device=dev, lr=args.lr)
        print(f"[Init] 新規初期化 ({args.preset}): params={sum(p.numel() for p in model.parameters()):,}, dev={dev}", flush=True)

    replay = GumbelReplayBuffer(max_chunks=args.replay_chunks, max_elite_samples=32768)
    if elite_npz_path.exists():
        with np.load(elite_npz_path) as data:
            replay.elite = {k: data[k] for k in data.files}
        print(f"[EliteBuffer] 既存の A20H 勝利アンカーを復元: {replay.elite_samples:,} samples", flush=True)

    a0_arena = [500 + i for i in range(16)]
    a20_arena = [800 + i for i in range(16)]
    a0_test64 = [3000 + i for i in range(32)]
    a20_test64 = [4000 + i for i in range(32)]

    # 初回起動時に Gen 0 (初期チェックポイント + Gumbel AlphaZero 探索) のベースラインを計測
    if start_gen == 1 and not history:
        print(f"\n=== Gen 0: 初期モデル + Gumbel AlphaZero (sims={args.eval_sims}) ベースライン計測 ===", flush=True)
        g0_pure = evaluate_gumbel_fixed_panel(
            model=trainer.ema.shadow,
            device=dev,
            a0_seeds=a0_arena,
            a20_seeds=a20_arena,
            num_sims=0,
            num_threads=args.env_threads,
        )
        g0_mcts = evaluate_gumbel_fixed_panel(
            model=trainer.ema.shadow,
            device=dev,
            a0_seeds=a0_arena,
            a20_seeds=a20_arena,
            num_sims=args.eval_sims,
            num_worlds=args.selfplay_worlds,
            max_depth=args.max_depth,
            wave_size=args.wave_size,
            num_threads=args.env_threads,
        )
        print(
            f"[Gen 0 Arena-32] Pure1Pass={g0_pure['score']:.2f} (A0 {g0_pure['a0_wins']}/16, A20H {g0_pure['a20_wins']}/16 F{g0_pure['a20_avg_floor']:.1f}) | "
            f"GumbelMCTS({args.eval_sims})={g0_mcts['score']:.2f} (A0 {g0_mcts['a0_wins']}/16 F{g0_mcts['a0_avg_floor']:.1f} | "
            f"A20H {g0_mcts['a20_wins']}/16 F{g0_mcts['a20_avg_floor']:.1f} {g0_mcts['a20_win_seeds']}) [{g0_mcts['elapsed_sec']:.1f}s]",
            flush=True,
        )
        best_arena_key = (int(g0_mcts["a20_wins"]), float(g0_mcts["score"]), float(g0_mcts["a20_avg_floor"]))
        _atomic_save_ckpt(best_ckpt, trainer.model, trainer.ema, trainer.optimizer, step=0, metrics={"arena_mcts": g0_mcts, "arena_pure": g0_pure})

        g0_u64 = evaluate_gumbel_fixed_panel(
            model=trainer.ema.shadow,
            device=dev,
            a0_seeds=a0_test64,
            a20_seeds=a20_test64,
            num_sims=args.eval_sims,
            num_worlds=args.selfplay_worlds,
            max_depth=args.max_depth,
            wave_size=args.wave_size,
            num_threads=args.env_threads,
        )
        print(
            f"[Gen 0 Unseen-64] GumbelMCTS({args.eval_sims}) score={g0_u64['score']:.2f} | "
            f"A0 {g0_u64['a0_wins']}/32 ({g0_u64['a0_win_rate']*100:.1f}%) | "
            f"A20H {g0_u64['a20_wins']}/32 ({g0_u64['a20_win_rate']*100:.2f}%, avgF={g0_u64['a20_avg_floor']:.2f}, "
            f"Act4={g0_u64['a20_act4']}, seeds={g0_u64['a20_win_seeds']}) [{g0_u64['elapsed_sec']:.1f}s]",
            flush=True,
        )
        _atomic_write_json(best_64_path, {"gen": 0, "arena_mcts": g0_mcts, "unseen_64": g0_u64})
        history.append({"gen": 0, "decisions": 0, "arena_pure": g0_pure, "arena_mcts": g0_mcts, "unseen_64": g0_u64})
        _atomic_write_json(history_path, history)

    asc_sched = [int(x.strip()) for x in args.asc_schedule.split(",") if x.strip()] or [20]
    genv = spire_core.BatchGumbelEnv(
        num_envs=args.num_envs,
        character="IRONCLAD",
        start_seed=args.start_seed + start_gen * 100000,
        ascension_schedule=asc_sched,
        target_heart=True,
        num_threads=args.env_threads,
        auto_single=True,
    )
    genv.enable_self_play_auto_reset()
    ep_tracker = PersistentEpisodeTracker(num_envs=args.num_envs, gamma=0.9998, td_lambda=0.92)
    sp_params = GumbelSearchParams(
        num_sims=args.selfplay_sims,
        num_worlds=args.selfplay_worlds,
        max_depth=args.max_depth,
        gumbel_k=16,
        wave_size=args.wave_size,
        c_puct=1.5,
        c_scale=3.5,
        add_gumbel_noise=True,
        temperature=args.temperature,
    )
    rng = np.random.default_rng(20261225 + start_gen)
    active_train_gens = args.value_warmup_gens if start_gen > 1 else 0

    print(
        f"\n=== Gumbel AlphaZero 連続自己対戦開始: envs={args.num_envs}, steps/gen={args.rollout_steps}, "
        f"sims/move={args.selfplay_sims}, threads={args.env_threads} ===",
        flush=True,
    )

    for gen in range(start_gen, args.max_generations + 1):
        t_gen = time.perf_counter()
        chunk, elite_list, sp_stats = collect_gumbel_selfplay(
            genv=genv,
            search_model=trainer.ema.shadow,
            learner_model=trainer.model,
            device=dev,
            num_steps=args.rollout_steps,
            params=sp_params,
            base_seed=args.start_seed + gen * 1000003,
            tracker=ep_tracker,
        )
        prev_elite = replay.elite_samples
        replay.add_chunk(chunk, elite_list)
        if replay.elite is not None and replay.elite_samples != prev_elite:
            np.savez_compressed(elite_npz_path, **replay.elite)

        global_decisions += int(sp_stats["decisions"])
        can_train = replay.total_samples >= max(args.batch_size, args.min_replay_samples)
        cal_only = False
        if can_train:
            cal_only = active_train_gens < args.value_warmup_gens
            active_train_gens += 1
        tr_stats = trainer.train_steps(
            replay=replay,
            num_updates=args.updates_per_gen,
            batch_size=args.batch_size,
            min_replay_samples=args.min_replay_samples,
            calibrate_value_only=cal_only,
            rng=rng,
        )
        gen_sec = time.perf_counter() - t_gen

        row: dict[str, Any] = {
            "gen": gen,
            "decisions": global_decisions,
            "buffer_samples": replay.total_samples,
            "elite_samples": replay.elite_samples,
            "selfplay": sp_stats,
            "train": {k: round(v, 4) for k, v in tr_stats.items()},
            "gen_sec": round(gen_sec, 2),
        }
        print(
            f"[Gen {gen:04d}] dec={global_decisions:,} ({sp_stats['leaves_per_sec']:.0f} leaves/s) | "
            f"SP A20H {sp_stats['a20_wins']}/{sp_stats['a20_done']} (avgF={sp_stats['a20_floor']:.1f}) buf={replay.total_samples:,} elite={replay.elite_samples:,} | "
            f"pi={tr_stats['pi_loss']:.3f} acc={tr_stats['pi_acc']*100:.1f}% V={tr_stats['val_loss']:.3f} W={tr_stats['aux_win']:.3f} HP={tr_stats.get('aux_hp', 0.0):.3f} | "
            f"{gen_sec:.1f}s",
            flush=True,
        )

        _atomic_save_ckpt(
            latest_ckpt,
            model=trainer.model,
            ema=trainer.ema,
            optimizer=trainer.optimizer,
            step=global_decisions,
            metrics=row,
        )

        if args.eval_every > 0 and gen % args.eval_every == 0:
            ar_pure = evaluate_gumbel_fixed_panel(
                model=trainer.ema.shadow,
                device=dev,
                a0_seeds=a0_arena,
                a20_seeds=a20_arena,
                num_sims=0,
                num_threads=args.env_threads,
            )
            ar_mcts = evaluate_gumbel_fixed_panel(
                model=trainer.ema.shadow,
                device=dev,
                a0_seeds=a0_arena,
                a20_seeds=a20_arena,
                num_sims=args.eval_sims,
                num_worlds=args.selfplay_worlds,
                max_depth=args.max_depth,
                wave_size=args.wave_size,
                num_threads=args.env_threads,
            )
            row["arena_pure"] = ar_pure
            row["arena_mcts"] = ar_mcts
            print(
                f"  -> [Arena-32 Gen {gen:04d}] Pure={ar_pure['score']:.2f} (A0 {ar_pure['a0_wins']}/16, A20H {ar_pure['a20_wins']}/16 F{ar_pure['a20_avg_floor']:.1f}) | "
                f"GumbelMCTS({args.eval_sims})={ar_mcts['score']:.2f} (A0 {ar_mcts['a0_wins']}/16 F{ar_mcts['a0_avg_floor']:.1f} | "
                f"A20H {ar_mcts['a20_wins']}/16 F{ar_mcts['a20_avg_floor']:.1f} Act4={ar_mcts['a20_act4']} {ar_mcts['a20_win_seeds']}) [{ar_mcts['elapsed_sec']:.1f}s]",
                flush=True,
            )

            cand_key = (int(ar_mcts["a20_wins"]), float(ar_mcts["score"]), float(ar_mcts["a20_avg_floor"]))
            if cand_key >= best_arena_key:
                is_strictly_better = cand_key > best_arena_key
                best_arena_key = cand_key
                _atomic_save_ckpt(
                    best_ckpt,
                    model=trainer.model,
                    ema=trainer.ema,
                    optimizer=trainer.optimizer,
                    step=global_decisions,
                    metrics={"gen": gen, "arena_mcts": ar_mcts, "arena_pure": ar_pure},
                )
                print(f"  ★ Best AlphaZero Checkpoint 更新 (Gen {gen}, key={best_arena_key})", flush=True)
                if is_strictly_better:
                    u64 = evaluate_gumbel_fixed_panel(
                        model=trainer.ema.shadow,
                        device=dev,
                        a0_seeds=a0_test64,
                        a20_seeds=a20_test64,
                        num_sims=args.eval_sims,
                        num_worlds=args.selfplay_worlds,
                        max_depth=args.max_depth,
                        wave_size=args.wave_size,
                        num_threads=args.env_threads,
                    )
                    row["unseen_64"] = u64
                    _atomic_write_json(best_64_path, {"gen": gen, "decisions": global_decisions, "arena_mcts": ar_mcts, "unseen_64": u64})
                    print(
                        f"  ★ [Unseen-64 Gen {gen:04d}] score={u64['score']:.2f} | "
                        f"A0 {u64['a0_wins']}/32 ({u64['a0_win_rate']*100:.1f}%) | "
                        f"A20H {u64['a20_wins']}/32 ({u64['a20_win_rate']*100:.2f}%, avgF={u64['a20_avg_floor']:.2f}, "
                        f"Act4={u64['a20_act4']}, seeds={u64['a20_win_seeds']}) [{u64['elapsed_sec']:.1f}s]",
                        flush=True,
                    )

        history.append(row)
        _atomic_write_json(history_path, history)


if __name__ == "__main__":
    main()
