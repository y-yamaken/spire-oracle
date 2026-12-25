"""学習済み SpirePolicyNet の未知 64 シード (A0 3000..3031 / A20H 4000..4031) 最終評価スクリプト。

同一未知パネル上で以下の各モードを公平比較し、JSON レポートを出力する:
- `pure_policy`: 1-pass 純粋 Policy NN (探索ゼロ・ヒューリスティックゼロ)
- `policy_search`: Policy Prior + C++ 決定化先読み探索
- `hybrid_ensemble`: Policy + Afterstate Deep Ensemble + Policy-Guided C++ 探索
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

import torch

from spire_ai.nn.inference import OracleEvaluator
from spire_ai.ppo import PolicyAgentConfig, SpirePolicyAgent, load_policy_checkpoint


def run_panel_64(
    checkpoint_path: str,
    mode: str,
    oracle_ckpt: str = "",
    workers: int = 12,
    det: int = 4,
    macro_policy_weight: float = 0.30,
    combat_prior_weight: float = 3.5,
    device: str = "auto",
) -> dict[str, Any]:
    """未知 64 シード (A0: 3000..3031, A20H: 4000..4031) を実測評価する。"""
    t0 = time.perf_counter()
    resolved_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model, _ = load_policy_checkpoint(checkpoint_path, device=resolved_dev, use_ema=True)
    oracle_eval = (
        OracleEvaluator.from_checkpoint(oracle_ckpt, device=resolved_dev)
        if (mode == "hybrid_ensemble" and oracle_ckpt and Path(oracle_ckpt).exists())
        else None
    )

    a0_seeds = [3000 + i for i in range(32)]
    a20_seeds = [4000 + i for i in range(32)]

    def _make_agent(heart: bool) -> SpirePolicyAgent:
        cfg = PolicyAgentConfig(
            mode=mode,
            temperature=0.0,
            determinizations=det,
            elite_determinizations=max(det, 6),
            boss_determinizations=max(det, 8),
            lookahead_turns=1,
            elite_lookahead_turns=2,
            boss_lookahead_turns=2,
            combat_prior_weight=combat_prior_weight,
            macro_policy_weight=macro_policy_weight,
            target_heart=heart,
            record_trace=False,
        )
        return SpirePolicyAgent(
            model=model,
            device=resolved_dev,
            config=cfg,
            oracle_evaluator=oracle_eval,
        )

    agent_a0 = _make_agent(False)
    agent_a20 = _make_agent(True)

    def _eval_seed(seed: int, asc: int, heart: bool) -> tuple[int, str, int]:
        ag = agent_a20 if heart else agent_a0
        res = ag.play_run(seed=seed, ascension=asc)
        return seed, res.outcome, res.floor_num

    a0_res: list[tuple[int, str, int]] = []
    a20_res: list[tuple[int, str, int]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        f_a0 = [ex.submit(_eval_seed, s, 0, False) for s in a0_seeds]
        f_a20 = [ex.submit(_eval_seed, s, 20, True) for s in a20_seeds]
        for f in as_completed(f_a0):
            a0_res.append(f.result())
        for f in as_completed(f_a20):
            a20_res.append(f.result())

    a0_win_seeds = sorted(s for s, o, _ in a0_res if o == "VICTORY")
    a20_win_seeds = sorted(s for s, o, _ in a20_res if o == "VICTORY")
    a0_wr = len(a0_win_seeds) / 32.0
    a20_wr = len(a20_win_seeds) / 32.0
    a0_fl = sum(fl for _, _, fl in a0_res) / 32.0
    a20_fl = sum(fl for _, _, fl in a20_res) / 32.0
    a20_act2 = sum(1 for _, o, fl in a20_res if fl >= 18 or o == "VICTORY")
    a20_act3 = sum(1 for _, o, fl in a20_res if fl >= 35 or o == "VICTORY")
    a20_act4 = sum(1 for _, o, fl in a20_res if fl >= 52 or o == "VICTORY")

    score = (
        a0_wr * 40.0
        + (a0_fl / 56.0) * 20.0
        + a20_wr * 80.0
        + (a20_fl / 56.0) * 40.0
    )
    elapsed = time.perf_counter() - t0
    report = {
        "checkpoint": checkpoint_path,
        "mode": mode,
        "score": round(score, 2),
        "a0_wins": len(a0_win_seeds),
        "a0_win_rate": round(a0_wr, 4),
        "a0_avg_floor": round(a0_fl, 2),
        "a20h_wins": len(a20_win_seeds),
        "a20h_win_rate": round(a20_wr, 4),
        "a20h_win_seeds": a20_win_seeds,
        "a20h_avg_floor": round(a20_fl, 2),
        "a20h_act2": a20_act2,
        "a20h_act3": a20_act3,
        "a20h_act4": a20_act4,
        "elapsed_sec": round(elapsed, 2),
    }
    print(
        f"[{mode:16s}] score={report['score']:6.2f} | "
        f"A0 {report['a0_wins']:2d}/32 ({a0_wr*100:5.1f}%, avgF={a0_fl:5.2f}) | "
        f"A20H {report['a20h_wins']:2d}/32 ({a20_wr*100:5.2f}%, avgF={a20_fl:5.2f}, "
        f"Act2={a20_act2}, Act3={a20_act3}, Act4={a20_act4}, seeds={a20_win_seeds}) | "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="未知 64 シード最終評価")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ppo_policy_best.pt")
    parser.add_argument("--oracle-ckpt", type=str, default="checkpoints/oracle_v3_p13_core_6913_bundle.pt")
    parser.add_argument("--modes", type=str, default="pure_policy,policy_search,hybrid_ensemble")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--det", type=int, default=4)
    parser.add_argument("--macro-policy-weight", type=float, default=0.30)
    parser.add_argument("--combat-prior-weight", type=float, default=3.5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="runs/ppo_v2_exit/eval_64_report.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = []
    for m in modes:
        results.append(
            run_panel_64(
                checkpoint_path=args.checkpoint,
                mode=m,
                oracle_ckpt=args.oracle_ckpt,
                workers=args.workers,
                det=args.det,
                macro_policy_weight=args.macro_policy_weight,
                combat_prior_weight=args.combat_prior_weight,
                device=args.device,
            )
        )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report -> {out_p}")


if __name__ == "__main__":
    main()
