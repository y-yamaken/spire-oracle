"""ハイブリッドエージェントの並列ベンチマーク＆思考レポート生成スクリプト。

C++ 探索が GIL を解放するため、ThreadPoolExecutor で複数ランを並列評価できる。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import statistics
import time

from spire_ai.agent import AgentConfig, HybridSpireAgent, RunSummary
from spire_ai.visualizer import (
    export_html_report,
    format_console_highlights,
    save_trace_json,
)


def run_single(seed: int, ascension: int, cfg: AgentConfig) -> RunSummary:
    agent = HybridSpireAgent(config=cfg)
    return agent.play_run(seed=seed, ascension=ascension)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slay the Spire ハイブリッド AI 並列評価")
    parser.add_argument("--runs", type=int, default=16, help="評価ラン数")
    parser.add_argument("--start-seed", type=int, default=100, help="開始シード")
    parser.add_argument("--ascension", type=int, default=0, help="アセンション (0-20)")
    parser.add_argument("--heart", action="store_true", help="心臓（Act 4）狙いを有効化")
    parser.add_argument("--workers", type=int, default=8, help="並列スレッド数")
    parser.add_argument("--det", type=int, default=6, help="通常戦闘の決定化ワールド数")
    parser.add_argument("--lookahead", type=int, default=1, help="通常戦闘の追加先読みターン数")
    parser.add_argument("--report-seed", type=int, default=None, help="詳細 HTML 思考レポートを出力するシード")
    parser.add_argument("--out-dir", type=str, default="runs/phase1", help="レポート出力先")
    args = parser.parse_args()

    cfg = AgentConfig(
        determinizations=args.det,
        boss_determinizations=max(args.det, 10),
        lookahead_turns=args.lookahead,
        boss_lookahead_turns=max(args.lookahead, 2),
        target_heart=args.heart,
        record_trace=False,
    )

    t0 = time.perf_counter()
    summaries: list[RunSummary] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_single, args.start_seed + i, args.ascension, cfg)
            for i in range(args.runs)
        ]
        for fut in as_completed(futs):
            summaries.append(fut.result())

    summaries.sort(key=lambda s: s.seed)
    elapsed = time.perf_counter() - t0

    wins = sum(1 for s in summaries if s.outcome == "VICTORY")
    act2_plus = sum(1 for s in summaries if s.act >= 2 or s.outcome == "VICTORY")
    act3_plus = sum(1 for s in summaries if s.act >= 3 or s.outcome == "VICTORY")
    act4_plus = sum(1 for s in summaries if s.act >= 4)
    floors = [s.floor_num for s in summaries]

    mode_str = f"A{args.ascension:02d}{'H' if args.heart else ''}"
    print(f"\n================ 評価結果 ({mode_str}, {args.runs} runs, {args.workers} threads) ================")
    print(
        f"勝率: {wins}/{args.runs} ({wins / args.runs * 100:.1f}%) | "
        f"Act2到達: {act2_plus}/{args.runs} | Act3到達: {act3_plus}/{args.runs} | Act4到達: {act4_plus}/{args.runs}"
    )
    print(
        f"到達フロア: 平均 {statistics.mean(floors):.1f} / 中央値 {statistics.median(floors):.1f} / "
        f"最大 {max(floors)} | 総時間: {elapsed:.2f}s ({elapsed / args.runs:.2f}s/run)"
    )

    for s in summaries:
        key_str = "".join(k[0].upper() for k, v in s.keys.items() if v) or "-"
        print(
            f"  Seed {s.seed:4d} | {s.outcome:7s} | Act {s.act} F{s.floor_num:02d} | "
            f"HP {s.final_hp:3d}/{s.max_hp:3d} | Deck {s.deck_size:2d} | Relics {s.relic_count:2d} | "
            f"Keys {key_str:3s} | {s.elapsed_sec:5.2f}s"
        )

    # ベストラン（または指定シード）の思考トレースを詳細記録して HTML レポート出力
    report_seed = args.report_seed
    if report_seed is None:
        best_run = max(summaries, key=lambda s: (s.outcome == "VICTORY", s.floor_num, s.final_hp))
        report_seed = best_run.seed

    trace_cfg = AgentConfig(
        determinizations=cfg.determinizations,
        boss_determinizations=cfg.boss_determinizations,
        lookahead_turns=cfg.lookahead_turns,
        boss_lookahead_turns=cfg.boss_lookahead_turns,
        target_heart=args.heart,
        record_trace=True,
    )
    detailed = run_single(report_seed, args.ascension, trace_cfg)
    out_dir = Path(args.out_dir)
    html_path = export_html_report(detailed, out_dir / f"report_{mode_str}_seed{report_seed}.html")
    json_path = save_trace_json(detailed, out_dir / f"trace_{mode_str}_seed{report_seed}.json")

    print("\n" + format_console_highlights(detailed, max_items=6))
    print(f"\nHTML 思考レポート: {html_path.resolve()}")
    print(f"JSON トレース保存: {json_path.resolve()}")


if __name__ == "__main__":
    main()
