"""SpirePolicyNet: Phase 0 Kickstart 蒸留 -> Phase 1 End-to-End PPO -> アリーナ評価 統合学習スクリプト。

実行フロー:
1. Phase 0 (Kickstart / DAgger + C++ ExIt 戦闘探索 + Deep Ensemble マクロ教師蒸留) で
   Pointer-Style Policy・51-bin HL-Gauss Value・非対称山札順 Critic を一括ウォームスタートする。
2. Phase 0 終了時点の EMA 重みを参照方策として凍結し、アリーナ検証パネル (A0 500..515 / A20H 800..815) で評価する。
3. Phase 1 (End-to-End PPO + Macro/Micro 分離 GAE + 非対称 Critic + 減衰 KL アンカー + KL ブレーキ) で
   方策と価値を自己改善し、アリーナ最高スコア更新時に最良チェックポイントを保存する。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from spire_ai import spire_core
from spire_ai.nn.inference import OracleEvaluator
from spire_ai.ppo import (
    HybridTeacherDistiller,
    PPOTrainConfig,
    PPOTrainer,
    PolicyAgentConfig,
    PolicyModelConfig,
    SpirePolicyAgent,
    SpirePolicyNet,
    collect_rollout,
    load_policy_checkpoint,
    save_policy_checkpoint,
)


def evaluate_arena_panel(
    model: SpirePolicyNet,
    device: str = "cpu",
    mode: str = "pure_policy",
    arena_runs: int = 16,
    workers: int = 8,
    det: int = 4,
    oracle_evaluator: OracleEvaluator | None = None,
) -> dict[str, Any]:
    """検証専用アリーナパネル (A0: 500..500+N-1, A20H: 800..800+N-1) で実測スコアを計測する。

    未知テストシード (3000..3031, 4000..4031) は一切使用しない。
    """
    t0 = time.perf_counter()
    # マルチスレッド評価での競合を避けるため CPU 上に評価専用コピーを1つ置く
    eval_dev = torch.device(device)
    model_eval = SpirePolicyNet(model.config).to(eval_dev)
    model_eval.load_state_dict(model.state_dict(), strict=True)
    model_eval.eval()

    a0_seeds = [500 + i for i in range(arena_runs)]
    a20_seeds = [800 + i for i in range(arena_runs)]

    def _run_one(seed: int, asc: int, heart: bool) -> tuple[int, str, int]:
        cfg = PolicyAgentConfig(
            mode=mode,
            temperature=0.0,
            determinizations=det,
            elite_determinizations=max(det, 6),
            boss_determinizations=max(det, 8),
            lookahead_turns=1,
            elite_lookahead_turns=2,
            boss_lookahead_turns=2,
            target_heart=heart,
            record_trace=False,
        )
        agent = SpirePolicyAgent(
            model=model_eval,
            device=eval_dev,
            config=cfg,
            oracle_evaluator=oracle_evaluator if mode == "hybrid_ensemble" else None,
        )
        res = agent.play_run(seed=seed, ascension=asc)
        return seed, res.outcome, res.floor_num

    a0_res: list[tuple[int, str, int]] = []
    a20_res: list[tuple[int, str, int]] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs_a0 = [ex.submit(_run_one, s, 0, False) for s in a0_seeds]
        futs_a20 = [ex.submit(_run_one, s, 20, True) for s in a20_seeds]
        for f in as_completed(futs_a0):
            a0_res.append(f.result())
        for f in as_completed(futs_a20):
            a20_res.append(f.result())

    a0_wins = sum(1 for _, o, _ in a0_res if o == "VICTORY")
    a0_wr = a0_wins / max(1, len(a0_res))
    a0_fl = sum(fl for _, _, fl in a0_res) / max(1, len(a0_res))

    a20_win_seeds = sorted(s for s, o, _ in a20_res if o == "VICTORY")
    a20_wins = len(a20_win_seeds)
    a20_wr = a20_wins / max(1, len(a20_res))
    a20_fl = sum(fl for _, _, fl in a20_res) / max(1, len(a20_res))
    a20_max_fl = max((fl for _, _, fl in a20_res), default=0)

    score = (
        a0_wr * 40.0
        + (a0_fl / 56.0) * 20.0
        + a20_wr * 80.0
        + (a20_fl / 56.0) * 40.0
    )
    return {
        "mode": mode,
        "a0_wins": a0_wins,
        "a0_runs": len(a0_res),
        "a0_win_rate": round(a0_wr, 4),
        "a0_avg_floor": round(a0_fl, 2),
        "a20_wins": a20_wins,
        "a20_runs": len(a20_res),
        "a20_win_rate": round(a20_wr, 4),
        "a20_win_seeds": a20_win_seeds,
        "a20_avg_floor": round(a20_fl, 2),
        "a20_max_floor": a20_max_fl,
        "score": round(score, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def parse_asc_schedule(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    return vals if vals else [20]


def main() -> None:
    parser = argparse.ArgumentParser(description="SpirePolicyNet Phase 0 Kickstart + Phase 1 PPO 学習器")
    parser.add_argument("--preset", type=str, default="base", choices=["tiny", "base", "large"], help="モデルサイズ")
    parser.add_argument("--init-ckpt", type=str, default="", help="継続学習する既存 Policy チェックポイント")
    parser.add_argument(
        "--teacher-ckpt",
        type=str,
        default="checkpoints/oracle_v3_p13_core_6913_bundle.pt",
        help="Phase 0 非戦闘マクロ蒸留に使う教師アンサンブルチェックポイント",
    )
    parser.add_argument("--work-dir", type=str, default="runs/ppo_v1", help="ログ・中間チェックポイント保存先")
    parser.add_argument("--best-ckpt", type=str, default="checkpoints/ppo_policy_best.pt", help="最良モデル保存先")
    parser.add_argument("--num-envs", type=int, default=32, help="並列 C++ 環境スロット数")
    parser.add_argument("--env-threads", type=int, default=8, help="BatchSpireEnv の C++ ワーカースレッド数")
    parser.add_argument("--rollout-steps", type=int, default=128, help="1 イテレーションあたりの各環境ステップ数")
    parser.add_argument("--asc-schedule", type=str, default="0,10,15,20,20,20,20,20", help="環境アセンション配分")
    parser.add_argument("--start-seed", type=int, default=250000, help="訓練シードカウンタ初期値")

    parser.add_argument("--kickstart-iters", type=int, default=25, help="Phase 0 Kickstart 蒸留イテレーション数")
    parser.add_argument("--kickstart-lr", type=float, default=4e-4, help="Phase 0 学習率")
    parser.add_argument("--kickstart-exec-start", type=float, default=0.85, help="Phase 0 初期の教師行動実行率 (DAgger)")
    parser.add_argument("--kickstart-exec-end", type=float, default=0.15, help="Phase 0 終盤の教師行動実行率 (DAgger)")
    parser.add_argument("--teacher-det", type=int, default=2, help="Phase 0 戦闘 ExIt 教師の通常決定化数")
    parser.add_argument("--teacher-boss-det", type=int, default=4, help="Phase 0 戦闘 ExIt 教師のボス決定化数")

    parser.add_argument("--ppo-iters", type=int, default=50, help="Phase 1 PPO イテレーション数")
    parser.add_argument("--ppo-lr", type=float, default=1.5e-4, help="Phase 1 PPO 初期学習率")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="Phase 1 PPO エポック数")
    parser.add_argument("--minibatch-size", type=int, default=512, help="ミニバッチサイズ")
    parser.add_argument("--kl-anchor-start", type=float, default=0.08, help="Phase 1 初期の Kickstart KL アンカー係数")
    parser.add_argument("--kl-anchor-end", type=float, default=0.00, help="Phase 1 終盤の Kickstart KL アンカー係数")
    parser.add_argument("--target-kl", type=float, default=0.030, help="PPO KL 早期打ち切り閾値")
    parser.add_argument("--ppo-combat-exit", action="store_true", help="PPO 中に戦闘のみ C++ ExIt 探索を併用し深層階層への到達と戦術蒸留を維持する")
    parser.add_argument("--ppo-combat-exec-prob", type=float, default=0.70, help="--ppo-combat-exit 時の戦闘探索実行率")
    parser.add_argument("--ppo-combat-kd-coef", type=float, default=0.30, help="--ppo-combat-exit 時の戦闘 ExIt 蒸留重み")

    parser.add_argument("--eval-every", type=int, default=10, help="アリーナ検証を実行するイテレーション間隔")
    parser.add_argument("--arena-runs", type=int, default=16, help="アリーナ検証の A0/A20H 各シード数 (最大16)")
    parser.add_argument("--arena-mode", type=str, default="policy_search", choices=["pure_policy", "policy_search", "hybrid_ensemble"])
    parser.add_argument("--eval-workers", type=int, default=8, help="アリーナ検証の並列ワーカー数")
    parser.add_argument("--duty-cycle", type=float, default=0.55, help="ローカル GPU 負荷制御デューティ比")
    parser.add_argument("--no-gpu-guard", action="store_true", help="Colab 等のクラウド GPU で負荷制限を無効化")
    args = parser.parse_args()

    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    history_path = work_dir / "history.json"

    if args.init_ckpt and Path(args.init_ckpt).exists():
        model, ckpt_meta = load_policy_checkpoint(args.init_ckpt, device=dev, use_ema=True)
        print(f"[Init] 既存チェックポイントをロード: {args.init_ckpt} (step={ckpt_meta.get('step', 0)})")
    else:
        cfg = PolicyModelConfig.preset(args.preset)
        model = SpirePolicyNet(cfg).to(dev)
        print(f"[Init] 新規 SpirePolicyNet ({args.preset}): params={sum(p.numel() for p in model.parameters()):,}, device={dev}")

    oracle_eval: OracleEvaluator | None = None
    t_path = Path(args.teacher_ckpt) if args.teacher_ckpt else None
    if t_path is not None and t_path.exists():
        t_dev = "cuda" if torch.cuda.is_available() else "cpu"
        oracle_eval = OracleEvaluator.from_checkpoint(str(t_path), device=t_dev)
        print(f"[Teacher] 非戦闘マクロ教師アンサンブルをロード: {t_path} (device={t_dev})")
    else:
        fallback_t = Path("checkpoints/oracle_best.pt")
        if fallback_t.exists():
            t_dev = "cuda" if torch.cuda.is_available() else "cpu"
            oracle_eval = OracleEvaluator.from_checkpoint(str(fallback_t), device=t_dev)
            print(f"[Teacher] フォールバック教師をロード: {fallback_t} (device={t_dev})")

    train_cfg = PPOTrainConfig(
        lr=args.kickstart_lr if args.kickstart_iters > 0 else args.ppo_lr,
        minibatch_size=args.minibatch_size,
        ppo_epochs=args.ppo_epochs,
        target_kl=args.target_kl,
        duty_cycle=args.duty_cycle,
        enable_gpu_guard=not args.no_gpu_guard,
    )
    trainer = PPOTrainer(model=model, device=dev, config=train_cfg)

    asc_sched = parse_asc_schedule(args.asc_schedule)
    benv = spire_core.BatchSpireEnv(
        num_envs=args.num_envs,
        character="IRONCLAD",
        start_seed=args.start_seed,
        ascension_schedule=asc_sched,
        target_heart=True,
        num_threads=args.env_threads,
        auto_single=True,
    )
    obs = benv.observe(include_privileged=True)
    rng = np.random.default_rng(20261225)

    history: list[dict[str, Any]] = []
    best_arena_score = -1.0

    # =========================================================================
    # Phase 0: Kickstart / DAgger + C++ ExIt Search + Ensemble Teacher Distillation
    # =========================================================================
    if args.kickstart_iters > 0:
        print(f"\n=== Phase 0: Kickstart 模倣蒸留 ({args.kickstart_iters} iters, {args.num_envs}x{args.rollout_steps} steps/iter) ===")
        distiller = HybridTeacherDistiller(
            oracle_evaluator=oracle_eval,
            combat_det=args.teacher_det,
            elite_det=max(args.teacher_det + 1, 3),
            boss_det=args.teacher_boss_det,
            intra_beam=18,
            inter_beam=3,
        )
        trainer.set_learning_rate(args.kickstart_lr)

        for it in range(1, args.kickstart_iters + 1):
            t_it = time.perf_counter()
            frac = (it - 1) / max(1, args.kickstart_iters - 1)
            exec_p = args.kickstart_exec_start + frac * (args.kickstart_exec_end - args.kickstart_exec_start)

            rollout, obs = collect_rollout(
                benv=benv,
                model=trainer.model,
                device=dev,
                num_steps=args.rollout_steps,
                curr_obs=obs,
                teacher_fn=distiller,
                teacher_exec_prob=exec_p,
                rng=rng,
            )
            upd = trainer.update_kickstart(rollout, rng=rng)
            dt = time.perf_counter() - t_it

            rec: dict[str, Any] = {
                "phase": "kickstart",
                "iter": it,
                "env_steps": trainer.global_env_steps,
                "exec_prob": round(exec_p, 3),
                "kd_loss": round(upd["kd_loss"], 4),
                "teacher_acc": round(upd["teacher_acc"], 4),
                "val_loss": round(upd["val_loss"], 4),
                "critic_loss": round(upd["critic_loss"], 4),
                "ep_done": rollout.completed_episodes,
                "ep_wins": rollout.completed_wins,
                "a20_done": rollout.completed_a20_episodes,
                "a20_wins": rollout.completed_a20_wins,
                "a20_floor": round(rollout.mean_a20_floor, 2),
                "sec": round(dt, 2),
            }
            print(
                f"[Kickstart {it:02d}/{args.kickstart_iters:02d}] "
                f"steps={trainer.global_env_steps:,} beta={exec_p:.2f} | "
                f"KD={upd['kd_loss']:.3f} acc={upd['teacher_acc']*100:.1f}% "
                f"V={upd['val_loss']:.3f} C={upd['critic_loss']:.3f} | "
                f"A20H {rollout.completed_a20_wins}/{rollout.completed_a20_episodes} (avgF={rollout.mean_a20_floor:.1f}) | "
                f"{dt:.1f}s ({trainer.gpu_guard.status_str()})",
                flush=True,
            )

            if it == args.kickstart_iters or (args.eval_every > 0 and it % args.eval_every == 0):
                pure_arena = evaluate_arena_panel(
                    model=trainer.ema.shadow,
                    device="cpu",
                    mode="pure_policy",
                    arena_runs=args.arena_runs,
                    workers=args.eval_workers,
                )
                main_arena = (
                    pure_arena
                    if args.arena_mode == "pure_policy"
                    else evaluate_arena_panel(
                        model=trainer.ema.shadow,
                        device="cpu",
                        mode=args.arena_mode,
                        arena_runs=args.arena_runs,
                        workers=args.eval_workers,
                        oracle_evaluator=oracle_eval,
                    )
                )
                rec["arena_pure"] = pure_arena
                rec["arena_main"] = main_arena
                print(
                    f"  -> [Arena Pure 1-Pass] score={pure_arena['score']:.2f} "
                    f"(A0 {pure_arena['a0_wins']}/{pure_arena['a0_runs']} F{pure_arena['a0_avg_floor']:.1f} | "
                    f"A20H {pure_arena['a20_wins']}/{pure_arena['a20_runs']} F{pure_arena['a20_avg_floor']:.1f} {pure_arena['a20_win_seeds']})",
                    flush=True,
                )
                if args.arena_mode != "pure_policy":
                    print(
                        f"  -> [Arena {args.arena_mode}] score={main_arena['score']:.2f} "
                        f"(A0 {main_arena['a0_wins']}/{main_arena['a0_runs']} F{main_arena['a0_avg_floor']:.1f} | "
                        f"A20H {main_arena['a20_wins']}/{main_arena['a20_runs']} F{main_arena['a20_avg_floor']:.1f} {main_arena['a20_win_seeds']})",
                        flush=True,
                    )
                if main_arena["score"] > best_arena_score:
                    best_arena_score = main_arena["score"]
                    save_policy_checkpoint(
                        args.best_ckpt,
                        model=trainer.model,
                        ema=trainer.ema,
                        optimizer=trainer.optimizer,
                        step=trainer.global_env_steps,
                        metrics={"arena_pure": pure_arena, "arena_main": main_arena},
                    )
                    print(f"  ★ Best Policy Checkpoint 更新: {args.best_ckpt} (score={best_arena_score:.2f})", flush=True)

            history.append(rec)
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        save_policy_checkpoint(
            work_dir / "kickstart_final.pt",
            model=trainer.model,
            ema=trainer.ema,
            optimizer=trainer.optimizer,
            step=trainer.global_env_steps,
        )
        trainer.freeze_kickstart_reference()
    elif args.init_ckpt and Path(args.init_ckpt).exists():
        # 継続 PPO 時も初期 EMA を参照アンカーとして保持
        trainer.freeze_kickstart_reference()

    # =========================================================================
    # Phase 1: End-to-End PPO + Macro/Micro GAE + Asymmetric Critic
    # =========================================================================
    if args.ppo_iters > 0:
        print(f"\n=== Phase 1: End-to-End PPO ({args.ppo_iters} iters, {args.num_envs}x{args.rollout_steps} steps/iter, combat_exit={args.ppo_combat_exit}) ===")
        ppo_combat_teacher = (
            HybridTeacherDistiller(
                oracle_evaluator=None,
                combat_det=args.teacher_det,
                elite_det=max(args.teacher_det + 1, 3),
                boss_det=args.teacher_boss_det,
                intra_beam=18,
                inter_beam=3,
                combat_only=True,
                rng_seed=991122,
            )
            if args.ppo_combat_exit
            else None
        )
        for it in range(1, args.ppo_iters + 1):
            t_it = time.perf_counter()
            frac = (it - 1) / max(1, args.ppo_iters - 1)
            cur_lr = args.ppo_lr * (1.0 - 0.65 * frac)
            trainer.set_learning_rate(cur_lr)
            kl_anchor = max(0.0, args.kl_anchor_start + frac * (args.kl_anchor_end - args.kl_anchor_start))

            rollout, obs = collect_rollout(
                benv=benv,
                model=trainer.model,
                device=dev,
                num_steps=args.rollout_steps,
                curr_obs=obs,
                teacher_fn=ppo_combat_teacher,
                teacher_exec_prob=args.ppo_combat_exec_prob if args.ppo_combat_exit else 0.0,
                combat_only_teacher_exec=bool(args.ppo_combat_exit),
                rng=rng,
            )
            upd = trainer.update_ppo(
                rollout,
                kl_anchor_coef=kl_anchor,
                combat_kd_coef=args.ppo_combat_kd_coef if args.ppo_combat_exit else 0.0,
                rng=rng,
            )
            dt = time.perf_counter() - t_it

            rec = {
                "phase": "ppo",
                "iter": it,
                "env_steps": trainer.global_env_steps,
                "lr": round(cur_lr, 7),
                "kl_anchor": round(kl_anchor, 4),
                "policy_loss": round(upd["policy_loss"], 4),
                "val_loss": round(upd["val_loss"], 4),
                "critic_loss": round(upd["critic_loss"], 4),
                "entropy": round(upd["entropy"], 4),
                "approx_kl": round(upd["approx_kl"], 5),
                "clip_frac": round(upd["clip_frac"], 4),
                "epochs_ran": int(upd["epochs_ran"]),
                "ep_done": rollout.completed_episodes,
                "ep_wins": rollout.completed_wins,
                "a20_done": rollout.completed_a20_episodes,
                "a20_wins": rollout.completed_a20_wins,
                "a20_floor": round(rollout.mean_a20_floor, 2),
                "sec": round(dt, 2),
            }
            print(
                f"[PPO {it:03d}/{args.ppo_iters:03d}] "
                f"steps={trainer.global_env_steps:,} lr={cur_lr:.2e} | "
                f"pi={upd['policy_loss']:.4f} V={upd['val_loss']:.3f} C={upd['critic_loss']:.3f} "
                f"ent={upd['entropy']:.3f} kl={upd['approx_kl']:.4f} ep={int(upd['epochs_ran'])} | "
                f"A20H {rollout.completed_a20_wins}/{rollout.completed_a20_episodes} (avgF={rollout.mean_a20_floor:.1f}) | "
                f"{dt:.1f}s ({trainer.gpu_guard.status_str()})",
                flush=True,
            )

            if it == args.ppo_iters or (args.eval_every > 0 and it % args.eval_every == 0):
                pure_arena = evaluate_arena_panel(
                    model=trainer.ema.shadow,
                    device="cpu",
                    mode="pure_policy",
                    arena_runs=args.arena_runs,
                    workers=args.eval_workers,
                )
                main_arena = (
                    pure_arena
                    if args.arena_mode == "pure_policy"
                    else evaluate_arena_panel(
                        model=trainer.ema.shadow,
                        device="cpu",
                        mode=args.arena_mode,
                        arena_runs=args.arena_runs,
                        workers=args.eval_workers,
                        oracle_evaluator=oracle_eval,
                    )
                )
                rec["arena_pure"] = pure_arena
                rec["arena_main"] = main_arena
                print(
                    f"  -> [Arena Pure 1-Pass] score={pure_arena['score']:.2f} "
                    f"(A0 {pure_arena['a0_wins']}/{pure_arena['a0_runs']} F{pure_arena['a0_avg_floor']:.1f} | "
                    f"A20H {pure_arena['a20_wins']}/{pure_arena['a20_runs']} F{pure_arena['a20_avg_floor']:.1f} {pure_arena['a20_win_seeds']})",
                    flush=True,
                )
                if args.arena_mode != "pure_policy":
                    print(
                        f"  -> [Arena {args.arena_mode}] score={main_arena['score']:.2f} "
                        f"(A0 {main_arena['a0_wins']}/{main_arena['a0_runs']} F{main_arena['a0_avg_floor']:.1f} | "
                        f"A20H {main_arena['a20_wins']}/{main_arena['a20_runs']} F{main_arena['a20_avg_floor']:.1f} {main_arena['a20_win_seeds']})",
                        flush=True,
                    )
                if main_arena["score"] > best_arena_score:
                    best_arena_score = main_arena["score"]
                    save_policy_checkpoint(
                        args.best_ckpt,
                        model=trainer.model,
                        ema=trainer.ema,
                        optimizer=trainer.optimizer,
                        step=trainer.global_env_steps,
                        metrics={"arena_pure": pure_arena, "arena_main": main_arena},
                    )
                    print(f"  ★ Best Policy Checkpoint 更新: {args.best_ckpt} (score={best_arena_score:.2f})", flush=True)

            history.append(rec)
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        save_policy_checkpoint(
            work_dir / "ppo_final.pt",
            model=trainer.model,
            ema=trainer.ema,
            optimizer=trainer.optimizer,
            step=trainer.global_env_steps,
        )

    print(f"\n=== 学習完了: best_arena_score={best_arena_score:.2f}, total_steps={trainer.global_env_steps:,} ===")


if __name__ == "__main__":
    main()
