"""Phase 1（ヒューリスティックマクロ） vs Phase 2（SpireOracleNet ハイブリッド）の同一シード比較スクリプト。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import statistics
import time

from spire_ai.agent import AgentConfig, HybridSpireAgent, RunSummary
from spire_ai.neural_agent import OracleHybridAgent, OracleHybridConfig
from spire_ai.nn.inference import OracleEvaluator
from spire_ai.visualizer import export_html_report, format_console_highlights


def eval_batch(
    name: str,
    seeds: list[int],
    ascension: int,
    target_heart: bool,
    workers: int,
    evaluator: OracleEvaluator | None,
    nn_weight: float,
    det: int,
    lookahead: int,
) -> list[RunSummary]:
    t0 = time.perf_counter()
    results: list[RunSummary] = []

    def _run(seed: int) -> RunSummary:
        if evaluator is None:
            cfg = AgentConfig(
                determinizations=det,
                boss_determinizations=max(det, 8),
                lookahead_turns=lookahead,
                boss_lookahead_turns=max(lookahead, 2),
                target_heart=target_heart,
                record_trace=False,
            )
            return HybridSpireAgent(cfg).play_run(seed=seed, ascension=ascension)
        cfg = OracleHybridConfig(
            determinizations=det,
            boss_determinizations=max(det, 8),
            lookahead_turns=lookahead,
            boss_lookahead_turns=max(lookahead, 2),
            target_heart=target_heart,
            nn_macro_weight=nn_weight,
            record_trace=False,
        )
        return OracleHybridAgent(evaluator=evaluator, config=cfg).play_run(seed=seed, ascension=ascension)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run, s) for s in seeds]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r.seed)
    elapsed = time.perf_counter() - t0
    wins = sum(1 for r in results if r.outcome == "VICTORY")
    act2 = sum(1 for r in results if r.act >= 2 or r.outcome == "VICTORY")
    act3 = sum(1 for r in results if r.act >= 3 or r.outcome == "VICTORY")
    floors = [r.floor_num for r in results]
    print(
        f"[{name:24s}] 勝率 {wins:2d}/{len(seeds)} ({wins/len(seeds)*100:5.1f}%) | "
        f"Act2 {act2:2d}/{len(seeds)} | Act3 {act3:2d}/{len(seeds)} | "
        f"到達F 平均 {statistics.mean(floors):4.1f} / 中央値 {statistics.median(floors):4.1f} / 最大 {max(floors):2d} | "
        f"{elapsed:5.1f}s"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 vs Phase 2 NN ハイブリッド同一シード比較")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/oracle_v1.pt", help="学習済みモデルパス")
    parser.add_argument("--runs", type=int, default=16, help="評価ラン数")
    parser.add_argument("--start-seed", type=int, default=500, help="検証用シード（学習データ未出）")
    parser.add_argument("--ascension", type=int, default=0, help="アセンション")
    parser.add_argument("--heart", action="store_true", help="心臓ルート")
    parser.add_argument("--workers", type=int, default=8, help="並列スレッド数")
    parser.add_argument("--nn-weight", type=float, default=0.65, help="NN マクロ重み")
    parser.add_argument("--det", type=int, default=4, help="戦闘決定化ワールド数")
    parser.add_argument("--lookahead", type=int, default=1, help="先読みターン数")
    parser.add_argument("--out-dir", type=str, default="runs/phase2", help="HTML レポート出力先")
    args = parser.parse_args()

    seeds = [args.start_seed + i for i in range(args.runs)]
    mode = f"A{args.ascension:02d}{'H' if args.heart else ''}"
    print(f"=== Phase 1 vs Phase 2 同一シード比較 ({mode}, seeds={seeds[0]}..{seeds[-1]}) ===")

    # 並列推論は軽量モデルなので CPU 推論が GIL 競合なく高速＆GPU負荷ゼロ
    evaluator = OracleEvaluator.from_checkpoint(args.checkpoint, device="cpu")

    eval_batch("Phase1 (Heuristic)", seeds, args.ascension, args.heart, args.workers, None, 0.0, args.det, args.lookahead)
    p2_runs = eval_batch(
        f"Phase2 (Oracle NN w={args.nn_weight:.2f})",
        seeds,
        args.ascension,
        args.heart,
        args.workers,
        evaluator,
        args.nn_weight,
        args.det,
        args.lookahead,
    )

    # ベストランの NN 思考レポートを出力
    best = max(p2_runs, key=lambda s: (s.outcome == "VICTORY", s.floor_num, s.final_hp))
    trace_cfg = OracleHybridConfig(
        determinizations=args.det,
        boss_determinizations=max(args.det, 8),
        lookahead_turns=args.lookahead,
        boss_lookahead_turns=max(args.lookahead, 2),
        target_heart=args.heart,
        nn_macro_weight=args.nn_weight,
        record_trace=True,
    )
    detailed = OracleHybridAgent(evaluator=evaluator, config=trace_cfg).play_run(
        seed=best.seed,
        ascension=args.ascension,
    )
    out_path = Path(args.out_dir) / f"oracle_{mode}_seed{best.seed}.html"
    export_html_report(detailed, out_path)
    print("\n" + format_console_highlights(detailed, max_items=6))
    print(f"\nPhase 2 NN 思考レポート: {out_path.resolve()}")


if __name__ == "__main__":
    main()
