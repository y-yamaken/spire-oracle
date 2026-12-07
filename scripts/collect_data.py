"""Phase 1 探索エージェントを並列実行して SpireOracleNet 用の教師データセットを生成する。

多様な難易度（A0〜A20）と適度なマクロ探索ノイズ（ε-greedy）を混ぜることで、
「強いデッキ構築・安全なルート」と「失敗する選択」の差を学習できるデータを作成する。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import random
import time

import numpy as np

from spire_ai.env import SpireEnvironment
from spire_ai.macro import MacroStrategy
from spire_ai.nn.encoder import EncodedState, StateEncoder


def collect_single_run(
    run_id: int,
    seed: int,
    ascension: int,
    target_heart: bool,
    macro_eps: float,
    det: int,
    lookahead: int,
    intra_beam: int,
    inter_beam: int,
) -> tuple[list[EncodedState], list[float], list[float], list[float], list[float], list[int], dict]:
    """1 ランを実行して盤面サンプルと結果ラベル（勝敗・到達フロア・戦闘終了時HP比率）を収集する。"""
    env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=ascension)
    macro = MacroStrategy(target_heart=target_heart)
    encoder = StateEncoder()
    rng = random.Random(seed * 9973 + run_id)

    samples: list[EncodedState] = []
    battle_sample_indices: list[int] = []  # 現在進行中の戦闘で記録したサンプルのインデックス
    target_battle_hp: list[float] = []
    battle_mask: list[float] = []

    was_in_battle = False
    last_battle_turn = -1
    step_counter = 0

    while not env.is_done and step_counter < 6000:
        n_act = env.num_legal_actions()
        if n_act <= 0:
            break

        in_battle = env.is_in_battle

        # 戦闘終了を検知したら、その戦闘中の全サンプルに「戦闘終了時HP比率」を付与
        if was_in_battle and not in_battle:
            end_hp_ratio = max(0.0, min(1.0, env.cur_hp / max(1, env.max_hp)))
            for idx in battle_sample_indices:
                target_battle_hp[idx] = end_hp_ratio
            battle_sample_indices.clear()
            last_battle_turn = -1

        if in_battle:
            # 戦闘中は各ターンの開始時（最大 1 回/ターン）に盤面を記録
            if env.turn != last_battle_turn:
                state = env.get_state()
                samples.append(encoder.encode(state))
                battle_sample_indices.append(len(samples) - 1)
                target_battle_hp.append(0.0)
                battle_mask.append(1.0)
                last_battle_turn = env.turn

            is_boss = env.floor_num in (16, 33, 50, 51, 56)
            search_out = env.search_battle(
                determinizations=det + (2 if is_boss else 0),
                lookahead_turns=lookahead,
                intra_turn_beam=intra_beam,
                inter_turn_beam=inter_beam,
                max_actions_per_turn=12,
                rng_seed=(seed * 1000003 + step_counter * 9176 + 13) & 0xFFFFFFFFFFFFFFFF,
            )
            action_idx = search_out.best_action_index
        else:
            state = env.get_state()
            actions = env.get_legal_actions()
            # 非戦闘の重要な意思決定画面を記録
            if state["screen_state"] in (
                "MAP_SCREEN",
                "REWARDS",
                "BOSS_RELIC_REWARDS",
                "REST_ROOM",
                "SHOP_ROOM",
                "EVENT_SCREEN",
            ):
                samples.append(encoder.encode(state))
                target_battle_hp.append(0.0)
                battle_mask.append(0.0)

            # 一定確率でランダム探索を混ぜて状態空間の多様性を広げる
            if len(actions) > 1 and rng.random() < macro_eps:
                action_idx = rng.randrange(len(actions))
            else:
                action_idx = macro.decide(state, actions).chosen_index

        was_in_battle = in_battle
        env.step(action_idx)
        step_counter += 1

    # 戦闘中に敗北して終わった場合、未確定の戦闘サンプルに 0.0（敗北）を付与
    if battle_sample_indices:
        end_hp_ratio = 0.0 if env.outcome == "LOSS" else max(0.0, min(1.0, env.cur_hp / max(1, env.max_hp)))
        for idx in battle_sample_indices:
            target_battle_hp[idx] = end_hp_ratio

    won = 1.0 if env.outcome == "VICTORY" else 0.0
    floor_norm = 1.0 if env.outcome == "VICTORY" else min(1.0, env.floor_num / 56.0)

    n = len(samples)
    target_win = [won] * n
    target_floor = [floor_norm] * n
    run_ids = [run_id] * n
    meta = {
        "run_id": run_id,
        "seed": seed,
        "ascension": ascension,
        "outcome": env.outcome,
        "floor": env.floor_num,
        "samples": n,
    }
    return samples, target_win, target_floor, target_battle_hp, battle_mask, run_ids, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Spire Oracle ブートストラップ教師データ収集")
    parser.add_argument("--runs", type=int, default=120, help="収集するラン数")
    parser.add_argument("--start-seed", type=int, default=1000, help="開始シード")
    parser.add_argument("--workers", type=int, default=12, help="並列スレッド数")
    parser.add_argument("--macro-eps", type=float, default=0.12, help="マクロ探索ノイズ率")
    parser.add_argument("--det", type=int, default=2, help="収集時の戦闘決定化ワールド数")
    parser.add_argument("--lookahead", type=int, default=1, help="収集時の追加先読みターン数")
    parser.add_argument("--out", type=str, default="runs/datasets/bootstrap_v1.npz", help="出力 .npz パス")
    args = parser.parse_args()

    # 多様なアセンション帯（A0中心＋A5/A10/A15/A20）を混ぜて汎化させる
    asc_schedule = [0, 0, 0, 5, 10, 15, 20]

    t0 = time.perf_counter()
    all_samples: list[EncodedState] = []
    all_win: list[float] = []
    all_floor: list[float] = []
    all_battle_hp: list[float] = []
    all_battle_mask: list[float] = []
    all_run_ids: list[int] = []
    metas: list[dict] = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for i in range(args.runs):
            asc = asc_schedule[i % len(asc_schedule)]
            seed = args.start_seed + i
            target_heart = (asc == 20)
            futs.append(
                ex.submit(
                    collect_single_run,
                    run_id=i,
                    seed=seed,
                    ascension=asc,
                    target_heart=target_heart,
                    macro_eps=args.macro_eps,
                    det=args.det,
                    lookahead=args.lookahead,
                    intra_beam=10,
                    inter_beam=3,
                )
            )

        completed = 0
        for fut in as_completed(futs):
            s, w, f, bhp, bmask, rids, meta = fut.result()
            all_samples.extend(s)
            all_win.extend(w)
            all_floor.extend(f)
            all_battle_hp.extend(bhp)
            all_battle_mask.extend(bmask)
            all_run_ids.extend(rids)
            metas.append(meta)
            completed += 1
            if completed % 20 == 0 or completed == args.runs:
                wins_so_far = sum(1 for m in metas if m["outcome"] == "VICTORY")
                print(
                    f"  進捗: {completed:3d}/{args.runs} runs | 勝利 {wins_so_far} | "
                    f"累計サンプル {len(all_samples):,} | 経過 {time.perf_counter() - t0:.1f}s"
                )

    batch = StateEncoder.collate(all_samples)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        **batch,
        target_win=np.asarray(all_win, dtype=np.float32),
        target_floor=np.asarray(all_floor, dtype=np.float32),
        target_battle_hp=np.asarray(all_battle_hp, dtype=np.float32),
        battle_mask=np.asarray(all_battle_mask, dtype=np.float32),
        run_id=np.asarray(all_run_ids, dtype=np.int32),
    )

    wins_total = sum(1 for m in metas if m["outcome"] == "VICTORY")
    avg_floor = sum(m["floor"] for m in metas) / max(1, len(metas))
    elapsed = time.perf_counter() - t0
    print(
        f"\n=== データ収集完了 ===\n"
        f"保存先: {out_path.resolve()}\n"
        f"ラン数: {args.runs} (勝利 {wins_total}, 平均到達 F{avg_floor:.1f})\n"
        f"総サンプル数: {len(all_samples):,} (うち戦闘サンプル {int(sum(all_battle_mask)):,})\n"
        f"所要時間: {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
