"""Expert Iteration 用の並列自己対戦データ生成エンジン。

最新のベストモデル（SpireOracleNet）× C++ 戦闘探索を使って自己対戦を回し、
マクロ選択では「Top-K ボルツマン温度探索」を行うことで、
質の高い候補同士の比較データを効率よく収集する。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
import random
import time
from typing import Any

from spire_ai.afterstate import build_sim_macro_afterstate
from spire_ai.env import SpireEnvironment
from spire_ai.macro import MacroStrategy
from spire_ai.nn.encoder import EncodedState, StateEncoder
from spire_ai.nn.inference import OracleEvaluator, OraclePrediction


@dataclass(frozen=True)
class SelfPlayConfig:
    """1 世代分の自己対戦データ収集設定。"""

    num_runs: int = 80
    start_seed: int = 10_000
    workers: int = 12
    ascension_schedule: tuple[int, ...] = (0, 0, 5, 10, 15, 20)
    heart_on_a20: bool = True
    nn_macro_weight: float = 0.72
    nn_map_weight: float = 0.20     # マップ選択での NN Afterstate 重み
    nn_battle_bonus: float = 0.0    # 戦闘 Top-K 接戦時の NN 再ランキング係数（0.0 で高速 C++ 先読み専任）
    nn_battle_top_k: int = 4        # 戦闘 NN 再評価の最大候補数
    macro_temperature: float = 8.0  # マクロ・マップの Top-K ボルツマン探索温度（0 で貪欲）
    macro_top_k: int = 3            # マクロ探索対象とする上位候補数
    battle_temperature: float = 0.0  # 戦闘接戦候補の探索温度（0 で C++ 最善手を厳密実行）
    det: int = 3                     # 収集時の戦闘決定化ワールド数
    elite_det: int = 4
    boss_det: int = 5
    lookahead: int = 1
    elite_lookahead: int = 2
    boss_lookahead: int = 2
    intra_beam: int = 16
    inter_beam: int = 3


def _sample_softmax_topk(
    scored_indices: list[tuple[float, int]],
    temperature: float,
    top_k: int,
    rng: random.Random,
) -> int:
    """上位 K 候補から温度付きソフトマックス分布で行動をサンプリングする。"""
    if len(scored_indices) == 1 or temperature <= 1e-6:
        return scored_indices[0][1]

    k = min(top_k, len(scored_indices))
    top_items = scored_indices[:k]
    max_sc = top_items[0][0]
    weights = [math.exp(max(-30.0, (sc - max_sc) / temperature)) for sc, _ in top_items]
    total_w = sum(weights)
    if total_w <= 0.0:
        return top_items[0][1]

    r = rng.random() * total_w
    acc = 0.0
    for w, (_, action_idx) in zip(weights, top_items):
        acc += w
        if r <= acc:
            return action_idx
    return top_items[-1][1]


def _score_macro_with_oracle(
    env: SpireEnvironment,
    state: dict[str, Any],
    macro: MacroStrategy,
    evaluator: OracleEvaluator | None,
    nn_weight: float,
    nn_map_weight: float = 0.0,
) -> list[tuple[float, int]]:
    """非戦闘画面の合法手を (スコア, action_index) の降順リストで返す。"""
    actions = env.get_legal_actions()
    if len(actions) == 1:
        return [(0.0, actions[0].index)]

    heur = macro.decide(state, actions)
    # 報酬の自明回収（ゴールド・レリック・必須鍵・ポーション空き）は即決
    if state.get("screen_state") == "REWARDS" and heur.candidates[0].score >= 240.0:
        return [(heur.candidates[0].score, heur.candidates[0].action_index)]

    is_map = (state.get("screen_state") == "MAP_SCREEN")
    eff_weight = nn_map_weight if is_map else nn_weight
    if evaluator is None or eff_weight <= 0.0:
        return [(c.score, c.action_index) for c in heur.candidates]

    allow_map = is_map and bool(getattr(getattr(evaluator, "encoder", None), "supports_map_features", False))
    after_map: dict[int, dict[str, Any]] = {}
    for a in actions:
        aft = build_sim_macro_afterstate(state, a, allow_map_afterstate=allow_map)
        if aft is not None:
            after_map[a.index] = aft

    if not after_map:
        return [(c.score, c.action_index) for c in heur.candidates]

    heur_map = {c.action_index: c.score for c in heur.candidates}
    h_vals = list(heur_map.values())
    h_min, h_max = min(h_vals), max(h_vals)
    h_span = max(1e-6, h_max - h_min)

    ordered_indices = list(after_map.keys())
    states_to_eval: list[dict[str, Any]] = [state] + [after_map[idx] for idx in ordered_indices]
    preds = evaluator.evaluate_states(states_to_eval)
    base_pred = preds[0]
    pred_by_action = {idx: p for idx, p in zip(ordered_indices, preds[1:])}

    scored: list[tuple[float, int]] = []
    for a in actions:
        p = pred_by_action.get(a.index, base_pred)
        h_norm = ((heur_map[a.index] - h_min) / h_span) * 100.0 if h_span > 1e-5 else 50.0
        total = eff_weight * p.combined_value + (1.0 - eff_weight) * h_norm
        scored.append((total, a.index))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _play_one_self_play_run(
    run_id: int,
    seed: int,
    ascension: int,
    target_heart: bool,
    cfg: SelfPlayConfig,
    evaluator: OracleEvaluator | None,
) -> tuple[list[EncodedState], list[float], list[float], list[float], list[float], list[int], dict[str, Any]]:
    env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=ascension)
    macro = MacroStrategy(target_heart=target_heart)
    enc_ver = int(getattr(getattr(evaluator, "encoder", None), "version", 3))
    encoder = StateEncoder(version=enc_ver)
    rng = random.Random(seed * 7919 + run_id)

    samples: list[EncodedState] = []
    battle_indices: list[int] = []
    target_battle_hp: list[float] = []
    battle_mask: list[float] = []

    was_in_battle = False
    last_battle_turn = -1
    turn_afterstate_samples = 0
    step_counter = 0

    while not env.is_done and step_counter < 6000:
        if env.num_legal_actions() <= 0:
            break

        in_battle = env.is_in_battle
        if was_in_battle and not in_battle:
            end_hp_ratio = max(0.0, min(1.0, env.cur_hp / max(1, env.max_hp)))
            for idx in battle_indices:
                target_battle_hp[idx] = end_hp_ratio
            battle_indices.clear()
            last_battle_turn = -1
            turn_afterstate_samples = 0

        record_post_battle_afterstate = False
        if in_battle:
            b_state = env.get_state()
            if env.turn != last_battle_turn:
                samples.append(encoder.encode(b_state))
                battle_indices.append(len(samples) - 1)
                target_battle_hp.append(0.0)
                battle_mask.append(1.0)
                last_battle_turn = env.turn
                turn_afterstate_samples = 0

            is_boss = bool(b_state["battle"]["is_boss"])
            is_elite = bool(b_state["battle"]["is_elite"])
            cur_det = cfg.boss_det if is_boss else (max(cfg.det, cfg.elite_det) if is_elite else cfg.det)
            cur_look = cfg.boss_lookahead if is_boss else (max(cfg.lookahead, cfg.elite_lookahead) if is_elite else cfg.lookahead)
            search_out = env.search_battle(
                determinizations=cur_det,
                lookahead_turns=cur_look,
                intra_turn_beam=cfg.intra_beam,
                inter_turn_beam=cfg.inter_beam,
                max_actions_per_turn=12,
                rng_seed=(seed * 1000003 + step_counter * 9176 + 17) & 0xFFFFFFFFFFFFFFFF,
            )
            action_idx = search_out.best_action_index
            if len(search_out.candidates) >= 2 and (cfg.nn_battle_bonus > 0.0 or cfg.battle_temperature > 0.0):
                record_post_battle_afterstate = (cfg.nn_battle_bonus > 0.0)
                top_sc = search_out.candidates[0].mean_score
                margin = max(80.0, cfg.nn_battle_bonus * 1.5)
                close_cands = [
                    c for c in search_out.candidates[: cfg.nn_battle_top_k]
                    if (top_sc - c.mean_score) <= margin
                ]
                if len(close_cands) >= 2:
                    scored_battle: list[tuple[float, int]] = []
                    if evaluator is not None and cfg.nn_battle_bonus > 0.0:
                        after_states = []
                        for c in close_cands:
                            sim = env.clone()
                            sim.step(c.action_index)
                            aft_s = sim.get_state()
                            aft_s["outcome"] = sim.outcome
                            after_states.append(aft_s)
                        preds = evaluator.evaluate_states(after_states)
                        for c, p, aft_s in zip(close_cands, preds, after_states):
                            total = c.mean_score + p.battle_value_for_afterstate(aft_s) * cfg.nn_battle_bonus
                            scored_battle.append((total, c.action_index))
                    else:
                        scored_battle = [(c.mean_score, c.action_index) for c in close_cands]
                    scored_battle.sort(key=lambda x: x[0], reverse=True)
                    action_idx = _sample_softmax_topk(
                        scored_battle,
                        temperature=cfg.battle_temperature,
                        top_k=len(scored_battle),
                        rng=rng,
                    )
        else:
            state = env.get_state()
            legal_actions = env.get_legal_actions()
            scored = _score_macro_with_oracle(
                env=env,
                state=state,
                macro=macro,
                evaluator=evaluator,
                nn_weight=cfg.nn_macro_weight,
                nn_map_weight=cfg.nn_map_weight,
            )
            action_idx = _sample_softmax_topk(
                scored,
                temperature=cfg.macro_temperature,
                top_k=cfg.macro_top_k,
                rng=rng,
            )

            screen_name = state.get("screen_state", "")
            if screen_name in (
                "MAP_SCREEN",
                "REWARDS",
                "BOSS_RELIC_REWARDS",
                "CARD_SELECT",
                "REST_ROOM",
                "SHOP_ROOM",
                "EVENT_SCREEN",
            ):
                chosen_act = next((a for a in legal_actions if a.index == action_idx), None)
                allow_map_aft = (screen_name == "MAP_SCREEN") and encoder.supports_map_features
                aft_state = (
                    build_sim_macro_afterstate(state, chosen_act, allow_map_afterstate=allow_map_aft)
                    if chosen_act is not None
                    else None
                )
                if screen_name == "MAP_SCREEN":
                    # MAP_SCREEN の Pre-state は「直前に終えた部屋」を指し、推論時の Map Afterstate（「これから入る次部屋」）と
                    # 部屋種別特徴の意味が逆転するため、必ず選択後の Map Afterstate を記録して推論分布と 100% 一致させる
                    target_state = aft_state if aft_state is not None else state
                    samples.append(encoder.encode(target_state))
                    target_battle_hp.append(0.0)
                    battle_mask.append(0.0)
                else:
                    # マクロ画面では基準状態 (base_pred 用) と、実際に選択した行動の Afterstate の双方を記録する
                    samples.append(encoder.encode(state))
                    target_battle_hp.append(0.0)
                    battle_mask.append(0.0)
                    if aft_state is not None and aft_state is not state:
                        samples.append(encoder.encode(aft_state))
                        target_battle_hp.append(0.0)
                        battle_mask.append(0.0)

        was_in_battle = in_battle
        prev_turn = env.turn if in_battle else -1
        env.step(action_idx)
        step_counter += 1

        # 推論時の戦闘 Afterstate（1手実行後のターン途中盤面）と学習分布を完全一致させるため、
        # 同一ターン内の複数候補選択後盤面も各ターン最大 2 サンプル記録する（ターン遷移時は次ループ先頭で記録される）
        if (
            record_post_battle_afterstate
            and env.is_in_battle
            and env.turn == prev_turn
            and turn_afterstate_samples < 2
        ):
            samples.append(encoder.encode(env.get_state()))
            battle_indices.append(len(samples) - 1)
            target_battle_hp.append(0.0)
            battle_mask.append(1.0)
            turn_afterstate_samples += 1

    if battle_indices:
        end_hp_ratio = 0.0 if env.outcome == "LOSS" else max(0.0, min(1.0, env.cur_hp / max(1, env.max_hp)))
        for idx in battle_indices:
            target_battle_hp[idx] = end_hp_ratio

    won = 1.0 if env.outcome == "VICTORY" else 0.0
    floor_norm = 1.0 if env.outcome == "VICTORY" else min(1.0, env.floor_num / 56.0)
    n = len(samples)

    meta = {
        "run_id": run_id,
        "seed": seed,
        "ascension": ascension,
        "outcome": env.outcome,
        "act": env.act,
        "floor": env.floor_num,
        "samples": n,
    }
    return (
        samples,
        [won] * n,
        [floor_norm] * n,
        target_battle_hp,
        battle_mask,
        [run_id] * n,
        meta,
    )


def run_self_play_batch(
    cfg: SelfPlayConfig,
    evaluator: OracleEvaluator | None = None,
    verbose: bool = True,
) -> tuple[list[EncodedState], list[float], list[float], list[float], list[float], list[int], dict[str, Any]]:
    """指定ラン数の自己対戦を並列実行し、集約データと統計サマリーを返す。"""
    t0 = time.perf_counter()
    all_samples: list[EncodedState] = []
    all_win: list[float] = []
    all_floor: list[float] = []
    all_battle_hp: list[float] = []
    all_battle_mask: list[float] = []
    all_run_ids: list[int] = []
    metas: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = []
        for i in range(cfg.num_runs):
            asc = cfg.ascension_schedule[i % len(cfg.ascension_schedule)]
            seed = cfg.start_seed + i
            target_heart = cfg.heart_on_a20 and (asc == 20)
            futs.append(
                ex.submit(
                    _play_one_self_play_run,
                    run_id=i,
                    seed=seed,
                    ascension=asc,
                    target_heart=target_heart,
                    cfg=cfg,
                    evaluator=evaluator,
                )
            )

        done = 0
        for fut in as_completed(futs):
            s, w, f, bhp, bmask, rids, meta = fut.result()
            all_samples.extend(s)
            all_win.extend(w)
            all_floor.extend(f)
            all_battle_hp.extend(bhp)
            all_battle_mask.extend(bmask)
            all_run_ids.extend(rids)
            metas.append(meta)
            done += 1
            if verbose and (done % max(1, cfg.num_runs // 4) == 0 or done == cfg.num_runs):
                wins_so_far = sum(1 for m in metas if m["outcome"] == "VICTORY")
                print(
                    f"    [Self-Play] {done:3d}/{cfg.num_runs} runs | "
                    f"勝利 {wins_so_far:2d} | サンプル {len(all_samples):,} | {time.perf_counter() - t0:.1f}s"
                )

    wins = sum(1 for m in metas if m["outcome"] == "VICTORY")
    a0_runs = [m for m in metas if m["ascension"] == 0]
    a20_runs = [m for m in metas if m["ascension"] == 20]
    stats = {
        "runs": len(metas),
        "wins": wins,
        "win_rate": wins / max(1, len(metas)),
        "avg_floor": sum(m["floor"] for m in metas) / max(1, len(metas)),
        "a0_win_rate": (
            sum(1 for m in a0_runs if m["outcome"] == "VICTORY") / len(a0_runs)
            if a0_runs
            else 0.0
        ),
        "a20_avg_floor": (
            sum(m["floor"] for m in a20_runs) / len(a20_runs)
            if a20_runs
            else 0.0
        ),
        "samples": len(all_samples),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return all_samples, all_win, all_floor, all_battle_hp, all_battle_mask, all_run_ids, stats
