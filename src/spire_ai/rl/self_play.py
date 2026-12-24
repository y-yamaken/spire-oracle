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
from spire_ai.nn.inference import OracleEvaluator, OraclePrediction, blend_macro_scores


@dataclass(frozen=True)
class SelfPlayConfig:
    """1 世代分の自己対戦データ収集設定。"""

    num_runs: int = 80
    start_seed: int = 10_000
    workers: int = 12
    ascension_schedule: tuple[int, ...] = (0, 0, 5, 10, 15, 20)
    heart_on_a20: bool = True
    nn_macro_weight: float = 0.55
    nn_map_weight: float = 0.22     # マップ選択での NN Afterstate 重み
    nn_battle_bonus: float = 0.0    # 戦闘 Top-K 接戦時の NN 再ランキング係数（0.0 で高速 C++ 先読み専任）
    nn_battle_top_k: int = 4        # 戦闘 NN 再評価の最大候補数
    nn_blend_tau: float = 3.5       # NN Afterstate 差分のソフトスパン正規化基準幅
    heur_blend_tau: float = 25.0    # ヒューリスティック差分のソフトスパン正規化基準幅
    macro_temperature: float = 8.0  # マクロ・マップの Top-K ボルツマン探索温度（0 で貪欲）
    macro_top_k: int = 3            # マクロ探索対象とする上位候補数
    battle_temperature: float = 0.0  # 戦闘接戦候補の探索温度（0 で C++ 最善手を厳密実行）
    rollout_floors: int = 2         # 接戦マクロ・マップ分岐での先読みロールアウト階層数（0 で無効）
    rollout_top_k: int = 2          # ロールアウト比較する上位候補数
    max_rollouts_per_run: int = 10  # 1 ランあたりの最大ロールアウト発動回数
    rollout_margin: float = 22.0    # 1位・2位がこのスコア差以内の接戦分岐のみロールアウト発動
    td_lambda: float = 1.0          # フロア境界 TD(λ) 係数（1.0 で不偏モンテカルロ実測リターン）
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
    nn_blend_tau: float = 3.5,
    heur_blend_tau: float = 25.0,
) -> list[tuple[float, int]]:
    """非戦闘画面の合法手を (スコア, action_index) の降順リストで返す。"""
    actions = env.get_legal_actions()
    if len(actions) == 1:
        return [(0.0, actions[0].index)]

    heur = macro.decide(state, actions)
    screen = state.get("screen_state", "")
    top_h = heur.candidates[0]
    # 報酬・最終焚き火赤鍵・カード選択確定の必須ルール制約は即決保護
    if (
        (screen == "REWARDS" and top_h.score >= 240.0)
        or (screen == "REST_ROOM" and top_h.score >= 400.0)
        or (screen == "CARD_SELECT" and top_h.score >= 290.0)
    ):
        return [(top_h.score, top_h.action_index)]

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
    ordered_indices = list(after_map.keys())
    states_to_eval: list[dict[str, Any]] = [state] + [after_map[idx] for idx in ordered_indices]
    preds = evaluator.evaluate_states(states_to_eval)
    base_pred = preds[0]
    pred_by_action = {idx: p for idx, p in zip(ordered_indices, preds[1:])}

    nn_vals = [pred_by_action.get(a.index, base_pred).combined_value for a in actions]
    h_vals = [heur_map[a.index] for a in actions]
    totals = blend_macro_scores(
        nn_values=nn_vals,
        heur_values=h_vals,
        w_nn=eff_weight,
        nn_tau=nn_blend_tau,
        heur_tau=heur_blend_tau,
        base_win_prob=base_pred.win_prob,
        w_direct=(eff_weight if is_map else max(eff_weight, 0.80)),
    )

    scored = [(tot, a.index) for tot, a in zip(totals, actions)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _rerank_with_short_rollout(
    env: SpireEnvironment,
    scored: list[tuple[float, int]],
    macro: MacroStrategy,
    evaluator: OracleEvaluator,
    cfg: SelfPlayConfig,
    base_seed: int,
) -> list[tuple[float, int]]:
    """接戦のマクロ・マップ分岐において、上位候補を数フロア先まで高速C++ロールアウトして方策改善する。"""
    k = min(cfg.rollout_top_k, len(scored))
    if k < 2 or (scored[0][0] - scored[1][0]) > cfg.rollout_margin:
        return scored

    start_fl = env.floor_num
    target_fl = start_fl + cfg.rollout_floors
    start_hp_ratio = env.cur_hp / max(1, env.max_hp)

    top_cands = scored[:k]
    sims: list[SpireEnvironment] = []
    need_eval_indices: list[int] = []
    eval_states: list[dict[str, Any]] = []
    rollout_vals = [0.0] * k

    for idx_c, (_, action_idx) in enumerate(top_cands):
        sim = env.clone()
        sim.step(action_idx)
        r_steps = 0
        while not sim.is_done and r_steps < 140:
            if not sim.is_in_battle and sim.floor_num >= target_fl:
                break
            if sim.num_legal_actions() <= 0:
                break
            if sim.is_in_battle:
                # 共通乱数 (Common Random Numbers) で候補間の確率分散を揃えて高速先読み
                r_out = sim.search_battle(
                    determinizations=1,
                    lookahead_turns=1,
                    intra_turn_beam=8,
                    inter_turn_beam=2,
                    max_actions_per_turn=10,
                    rng_seed=(base_seed + sim.floor_num * 131071 + r_steps * 8191) & 0xFFFFFFFFFFFFFFFF,
                )
                next_act = r_out.best_action_index
            else:
                s_acts = sim.get_legal_actions()
                if len(s_acts) == 1:
                    next_act = s_acts[0].index
                else:
                    next_act = macro.decide(sim.get_state(), s_acts).chosen_index
            sim.step(next_act)
            r_steps += 1

        sims.append(sim)
        if sim.is_done:
            if sim.outcome == "VICTORY":
                rollout_vals[idx_c] = 100.0
            else:
                rollout_vals[idx_c] = (sim.floor_num / 56.0) * 18.0
        else:
            need_eval_indices.append(idx_c)
            eval_states.append(sim.get_state())

    if eval_states:
        preds = evaluator.evaluate_states(eval_states)
        for idx_c, p in zip(need_eval_indices, preds):
            sim = sims[idx_c]
            end_hp_ratio = sim.cur_hp / max(1, sim.max_hp)
            hp_delta_bonus = (end_hp_ratio - start_hp_ratio) * 12.0
            rollout_vals[idx_c] = p.combined_value + hp_delta_bonus

    r_min, r_max = min(rollout_vals), max(rollout_vals)
    r_denom = max(r_max - r_min, max(1e-5, cfg.nn_blend_tau))

    reranked_top: list[tuple[float, int]] = []
    for (orig_sc, act_idx), rv in zip(top_cands, rollout_vals):
        r_norm = ((rv - r_min) / r_denom) * 100.0
        combined = 0.45 * orig_sc + 0.55 * r_norm
        reranked_top.append((combined, act_idx))

    reranked_top.sort(key=lambda x: x[0], reverse=True)
    # 下位候補が逆転しないようスコア順序を整合させて連結
    min_top_sc = min(sc for sc, _ in reranked_top)
    rest = [(min(sc, min_top_sc - 1.0 - idx_r * 0.1), a_idx) for idx_r, (sc, a_idx) in enumerate(scored[k:])]
    return reranked_top + rest


def _compute_td_lambda_targets(
    samples: list[EncodedState],
    won: float,
    floor_norm: float,
    evaluator: OracleEvaluator | None,
    td_lambda: float,
) -> tuple[list[float], list[float]]:
    """フロア遷移境界に沿った後方 TD(λ) ブートストラップ価値ターゲットを算出する。

    勝利ラン (won == 1.0) は貴重な成功アンカーとして減衰なしの 1.0 を保持し、
    途中敗北ランに対してのみ、序盤・中盤で良い構築状態を作れていた区間の価値を次フロア予測値で救済する。
    """
    n = len(samples)
    if n == 0:
        return [], []
    if won >= 0.5 or evaluator is None or td_lambda >= 0.999:
        return [won] * n, [floor_norm] * n

    sample_floors = [int(round(float(s.global_feats[5]) * 56.0)) for s in samples]
    # 昇順のフロア区間ごとに代表サンプル（そのフロアでの最終観測状態）を1つ抽出
    floor_keys: list[int] = []
    rep_indices: list[int] = []
    last_idx_by_floor: dict[int, int] = {}
    for idx, fl in enumerate(sample_floors):
        if fl not in last_idx_by_floor:
            floor_keys.append(fl)
        last_idx_by_floor[fl] = idx
    floor_keys = sorted(last_idx_by_floor.keys())
    if len(floor_keys) <= 2:
        return [won] * n, [floor_norm] * n

    rep_indices = [last_idx_by_floor[fl] for fl in floor_keys]
    preds = evaluator.evaluate_encoded([samples[i] for i in rep_indices])

    k_len = len(floor_keys)
    g_win = [0.0] * k_len
    g_fl = [floor_norm] * k_len
    # 最終到達フロア (k_len - 1) は実際に敗北した地点なので終端実測値を固定
    g_win[k_len - 1] = 0.0
    g_fl[k_len - 1] = floor_norm

    lam = max(0.0, min(1.0, td_lambda))
    for k in range(k_len - 2, -1, -1):
        p_next = preds[k + 1]
        v_win_next = max(0.0, min(0.45, p_next.win_prob))
        v_fl_next = max(0.0, min(1.0, p_next.expected_floor / 56.0))
        # ReplayBuffer の勝利判定 (target_win >= 0.5) を絶対に汚染しないよう 0.45 で上限キャップ
        g_win[k] = min(0.45, (1.0 - lam) * v_win_next + lam * g_win[k + 1])
        cur_fl_norm = min(1.0, max(0.0, floor_keys[k] / 56.0))
        g_fl[k] = min(1.0, max(cur_fl_norm, (1.0 - lam) * v_fl_next + lam * g_fl[k + 1]))

    win_by_fl = {fl: gw for fl, gw in zip(floor_keys, g_win)}
    fl_by_fl = {fl: gf for fl, gf in zip(floor_keys, g_fl)}
    out_win = [float(win_by_fl[fl]) for fl in sample_floors]
    out_fl = [float(fl_by_fl[fl]) for fl in sample_floors]
    return out_win, out_fl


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
    rollouts_used = 0
    last_rollout_key: tuple[int, str] | None = None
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
                nn_blend_tau=cfg.nn_blend_tau,
                heur_blend_tau=cfg.heur_blend_tau,
            )
            screen_name = state.get("screen_state", "")
            roll_key = (env.floor_num, screen_name)
            if (
                evaluator is not None
                and cfg.rollout_floors > 0
                and rollouts_used < cfg.max_rollouts_per_run
                and len(scored) >= 2
                and roll_key != last_rollout_key
                and screen_name in (
                    "BOSS_RELIC_REWARDS",
                    "REWARDS",
                    "REST_ROOM",
                    "SHOP_ROOM",
                    "CARD_SELECT",
                    "EVENT_SCREEN",
                    "MAP_SCREEN",
                )
            ):
                if (scored[0][0] - scored[1][0]) <= cfg.rollout_margin:
                    scored = _rerank_with_short_rollout(
                        env=env,
                        scored=scored,
                        macro=macro,
                        evaluator=evaluator,
                        cfg=cfg,
                        base_seed=(seed * 999983 + step_counter * 65537) & 0xFFFFFFFFFFFFFFFF,
                    )
                    rollouts_used += 1
                    last_rollout_key = roll_key

            action_idx = _sample_softmax_topk(
                scored,
                temperature=cfg.macro_temperature,
                top_k=cfg.macro_top_k,
                rng=rng,
            )
            # 自明な報酬回収ボタン連打 (Take Gold/Potion/Relic, Open Card Reward) や Enter Shop / Confirm による
            # 同一デッキ状態の過剰重複記録を防ぎ、純粋な意思決定ポイントのみを記録する
            chosen_act = next((a for a in legal_actions if a.index == action_idx), None)
            chosen_lbl = chosen_act.label if chosen_act is not None else ""
            is_trivial_ui_step = (
                len(legal_actions) <= 1
                or (
                    screen_name == "REWARDS"
                    and (
                        chosen_lbl.startswith("Take Gold")
                        or chosen_lbl.startswith("Take Potion:")
                        or chosen_lbl.startswith("Open Card Reward")
                        or (chosen_lbl.startswith("Take Relic:") and len(legal_actions) <= 2)
                    )
                )
                or (screen_name == "SHOP_ROOM" and chosen_lbl.startswith("Enter Shop"))
                or (screen_name == "CARD_SELECT" and chosen_lbl.startswith("Confirm"))
            )
            if not is_trivial_ui_step and screen_name in (
                "MAP_SCREEN",
                "REWARDS",
                "BOSS_RELIC_REWARDS",
                "CARD_SELECT",
                "REST_ROOM",
                "SHOP_ROOM",
                "EVENT_SCREEN",
            ):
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
    target_win_list, target_floor_list = _compute_td_lambda_targets(
        samples=samples,
        won=won,
        floor_norm=floor_norm,
        evaluator=evaluator,
        td_lambda=cfg.td_lambda,
    )

    meta = {
        "run_id": run_id,
        "seed": seed,
        "ascension": ascension,
        "outcome": env.outcome,
        "act": env.act,
        "floor": env.floor_num,
        "samples": n,
        "rollouts_used": rollouts_used,
    }
    return (
        samples,
        target_win_list,
        target_floor_list,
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
