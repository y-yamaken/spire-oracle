"""本家 BattleContext と CommunicationMod スナップショット復元の完全一致パリティ検証スクリプト。

複数の A0 / A20H シードで Act 1〜4 をプレイしながら、各戦闘状態の復元パリティ
（プレイヤー/モンスターの statusBits・意図ダメージ・全合法手 1 手実行・ターン終了・リーサル探索）
を一括検証し、復元漏れやズレをカテゴリ別に集計する。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spire_ai.env import SpireEnvironment
from spire_ai.macro import MacroStrategy


def run_parity_audit(
    seeds: list[tuple[int, int]],
    check_search_every: int = 5,
    max_steps_per_run: int = 1200,
) -> dict:
    t0 = time.perf_counter()
    macro = MacroStrategy(target_heart=True)

    total_states_checked = 0
    total_actions_checked = 0
    states_with_issues = 0
    category_counts: Counter[str] = Counter()
    issue_examples: dict[str, list[str]] = defaultdict(list)
    unique_patterns: dict[str, Counter[str]] = defaultdict(Counter)
    max_floor_reached = 0

    for seed, asc in seeds:
        env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=asc)
        step = 0
        battle_checks_in_run = 0
        while not env.is_done and step < max_steps_per_run:
            if env.is_in_battle:
                state = env.get_state()
                max_floor_reached = max(max_floor_reached, int(state.get("floor_num", 0)))
                do_search = (check_search_every > 0 and (battle_checks_in_run % check_search_every == 0))
                rep = env._core.check_snapshot_parity(check_search=do_search)
                total_states_checked += 1
                total_actions_checked += int(rep["actions_checked"])
                battle_checks_in_run += 1

                if not rep["ok"]:
                    states_with_issues += 1
                    floor_num = state.get("floor_num", 0)
                    turn_num = state.get("battle", {}).get("turn", 0)
                    for iss in rep["issues"]:
                        cat = iss["category"]
                        det = iss["detail"]
                        category_counts[cat] += 1
                        # パターン集約（先頭60文字程度で代表キー化）
                        key = det.split(" orig=")[0].split(" -> ")[0][:80]
                        unique_patterns[cat][key] += 1
                        if len(issue_examples[cat]) < 15:
                            issue_examples[cat].append(f"[S{seed}/A{asc}/F{floor_num}/T{turn_num}] {det}")

                # 高速探索で戦闘を進める（奥のフロア・ボスまで到達させるため）
                res = env.search_battle(
                    determinizations=2,
                    lookahead_turns=1,
                    intra_turn_beam=8,
                    inter_turn_beam=2,
                    max_actions_per_turn=10,
                    rng_seed=seed * 1000 + step,
                )
                act_idx = res.best_action_index if res.best_action_index >= 0 else 0
                env.step(act_idx)
            else:
                state = env.get_state()
                max_floor_reached = max(max_floor_reached, int(state.get("floor_num", 0)))
                actions = env.get_legal_actions()
                if not actions:
                    break
                decision = macro.decide(state, actions)
                env.step(decision.chosen_index)
            step += 1

    elapsed = time.perf_counter() - t0
    print("=" * 72)
    print(f"パリティ総点検 結果 (所要時間: {elapsed:.2f}s)")
    print(f"  検証ラン数           : {len(seeds)}")
    print(f"  到達最高フロア       : Floor {max_floor_reached}")
    print(f"  検証した戦闘盤面数   : {total_states_checked}")
    print(f"  検証した合法手実行数 : {total_actions_checked}")
    print(f"  差分検出盤面数       : {states_with_issues}")
    print("=" * 72)

    if not category_counts:
        print("全チェック完全一致！差分 0 件でした。")
    else:
        print("\n[カテゴリ別 差分件数]")
        for cat, cnt in category_counts.most_common():
            print(f"  - {cat:16s}: {cnt} 件")

        print("\n[カテゴリ別 頻出パターン TOP 10]")
        for cat, cnt in category_counts.most_common():
            print(f"\n--- {cat} ({cnt}件) ---")
            for pat, pcnt in unique_patterns[cat].most_common(10):
                print(f"  ({pcnt:4d}回) {pat}")
            print("  [具体例]")
            for ex in issue_examples[cat][:6]:
                print(f"    {ex}")

    return {
        "total_states": total_states_checked,
        "total_actions": total_actions_checked,
        "states_with_issues": states_with_issues,
        "category_counts": dict(category_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=16, help="検証ラン数（半分A0、半分A20）")
    parser.add_argument("--search-every", type=int, default=6, help="何盤面ごとにリーサル探索パリティも検証するか")
    args = parser.parse_args()

    half = max(1, args.runs // 2)
    seeds = [(100 + i, 0) for i in range(half)] + [(200 + i, 20) for i in range(args.runs - half)]
    run_parity_audit(seeds=seeds, check_search_every=args.search_every)


if __name__ == "__main__":
    main()
