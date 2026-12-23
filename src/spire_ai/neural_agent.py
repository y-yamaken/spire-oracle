"""Spire Oracle: 学習済み Transformer NN × C++ 戦闘探索のハイブリッドエージェント。

非戦闘マクロでは各合法手の 1 手先状態（Afterstate）を SpireOracleNet でバッチ評価し、
「予測勝率差分 ΔWin%」「予測到達フロア差分 ΔFloor」を直接根拠として意思決定・可視化する。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from spire_ai.afterstate import build_sim_macro_afterstate
from spire_ai.agent import AgentConfig, DecisionRecord, HybridSpireAgent, RunSummary
from spire_ai.env import CombatSearchOutput, SpireEnvironment
from spire_ai.nn.inference import OracleEvaluator, OraclePrediction, blend_macro_scores


@dataclass(frozen=True)
class OracleHybridConfig(AgentConfig):
    """NN ハイブリッドエージェントの追加設定（マクロ・マップ NN Afterstate 統合）。"""

    nn_macro_weight: float = 0.58   # ソフトスパン正規化時のマクロ判断 NN Afterstate 重み (0.0..1.0)
    nn_direct_macro_weight: float = 0.80  # 非飽和領域 (α=4p(1-p)≈1) での直接価値ブレンド重み
    nn_map_weight: float = 0.22     # マップルート選択における NN Afterstate 重み (0.0..1.0)
    nn_battle_bonus: float = 0.0    # 戦闘接戦 Top-K 候補の NN Afterstate 盤面評価ブレンド係数
    nn_battle_top_k: int = 4        # 戦闘で NN 再評価を行う上位候補数
    nn_blend_tau: float = 3.5       # NN Afterstate 差分のソフトスパン正規化基準幅
    heur_blend_tau: float = 25.0    # ヒューリスティック差分のソフトスパン正規化基準幅
    variance_adaptive_blend: bool = True  # ベルヌーイ分散 α=4p(1-p) によるシグモイド飽和自動補正ブレンド
    use_logit_value: bool = False   # 対数オッズ価値スケーリング（オプション）
    legacy_minmax_blend: bool = False  # 旧式の非対称 Min-Max ブレンド互換フラグ（アブレーション検証用）


class OracleHybridAgent(HybridSpireAgent):
    """SpireOracleNet（Afterstate 価値予測）× C++ Determinized Combat Search ハイブリッド AI。"""

    def __init__(
        self,
        evaluator: OracleEvaluator,
        config: OracleHybridConfig | None = None,
    ) -> None:
        self.oracle_config = config or OracleHybridConfig()
        super().__init__(config=self.oracle_config)
        self.evaluator = evaluator

    def choose_action(
        self,
        env: SpireEnvironment,
        step_seed: int,
    ) -> tuple[int, DecisionRecord | None]:
        t0 = time.perf_counter()

        if env.is_in_battle:
            return self._choose_battle_action(env, step_seed, t0)
        return self._choose_macro_action(env, t0)

    def _choose_battle_action(
        self,
        env: SpireEnvironment,
        step_seed: int,
        t0: float,
    ) -> tuple[int, DecisionRecord | None]:
        state = env.get_state()
        is_boss = bool(state["battle"]["is_boss"])
        is_elite = bool(state["battle"]["is_elite"])
        e_det = (
            self.oracle_config.elite_determinizations
            if self.oracle_config.elite_determinizations is not None
            else max(self.oracle_config.determinizations, min(self.oracle_config.boss_determinizations, 8))
        )
        e_look = (
            self.oracle_config.elite_lookahead_turns
            if self.oracle_config.elite_lookahead_turns is not None
            else max(self.oracle_config.lookahead_turns, min(self.oracle_config.boss_lookahead_turns, 2))
        )
        det = self.oracle_config.boss_determinizations if is_boss else (e_det if is_elite else self.oracle_config.determinizations)
        look = self.oracle_config.boss_lookahead_turns if is_boss else (e_look if is_elite else self.oracle_config.lookahead_turns)

        search_out: CombatSearchOutput = env.search_battle(
            determinizations=det,
            lookahead_turns=look,
            intra_turn_beam=self.oracle_config.intra_turn_beam,
            inter_turn_beam=self.oracle_config.inter_turn_beam,
            max_actions_per_turn=self.oracle_config.max_actions_per_turn,
            rng_seed=step_seed,
        )

        # 接戦の上位 K 候補の 1 手後盤面（Afterstate）を NN で一括評価（Neural Reranking）
        nn_preds: dict[int, tuple[OraclePrediction, dict[str, Any]]] = {}
        if len(search_out.candidates) >= 2 and self.oracle_config.nn_battle_bonus > 0.0:
            top_sc = search_out.candidates[0].mean_score
            margin = max(80.0, self.oracle_config.nn_battle_bonus * 1.5)
            cand_slice = [
                c for c in search_out.candidates[: self.oracle_config.nn_battle_top_k]
                if (top_sc - c.mean_score) <= margin
            ]
            if len(cand_slice) >= 2:
                after_states: list[dict[str, Any]] = []
                for c in cand_slice:
                    sim = env.clone()
                    sim.step(c.action_index)
                    aft_s = sim.get_state()
                    aft_s["outcome"] = sim.outcome
                    after_states.append(aft_s)
                preds = self.evaluator.evaluate_states(after_states)
                for c, p, aft_s in zip(cand_slice, preds, after_states):
                    nn_preds[c.action_index] = (p, aft_s)

        ranked = []
        for c in search_out.candidates:
            item = nn_preds.get(c.action_index)
            p: OraclePrediction | None = None
            nn_val = 0.0
            if item is not None:
                p, aft_s = item
                nn_val = p.battle_value_for_afterstate(aft_s) * self.oracle_config.nn_battle_bonus
            ranked.append((c.mean_score + nn_val, c, p))

        ranked.sort(key=lambda item: item[0], reverse=True)
        best_total, best_c, best_p = ranked[0]
        chosen_idx = best_c.action_index
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not self.oracle_config.record_trace:
            return chosen_idx, None

        nn_note = (
            f" | NN勝率 {best_p.win_prob*100:.1f}% / 予測終了HP {best_p.battle_hp_ratio*100:.0f}%"
            if best_p is not None
            else ""
        )
        reason = (
            f"期待残HP {best_c.expected_hp:.1f} / 期待被ダメ {best_c.expected_damage:.1f} / "
            f"先読み勝率 {best_c.win_rate * 100:.0f}%{nn_note}"
        )

        top_cands = [
            {
                "action_index": c.action_index,
                "label": c.label,
                "score": round(total_sc, 2),
                "expected_hp": round(c.expected_hp, 2),
                "expected_damage": round(c.expected_damage, 2),
                "win_rate": round(c.win_rate, 3),
                "lethal_rate": round(c.lethal_rate, 3),
                "pv": list(c.sample_pv),
            }
            for total_sc, c, _ in ranked[: self.oracle_config.trace_top_k]
        ]

        battle_info = state["battle"] if state is not None else {}
        battle_summary = {
            "energy": battle_info.get("energy", 0),
            "block": battle_info.get("block", 0),
            "incoming_damage": battle_info.get("total_incoming_damage", 0),
            "hand": [c["name"] + ("+" if c["upgraded"] else "") for c in battle_info.get("hand", [])],
            "monsters": [
                {
                    "name": m["name"],
                    "hp": m["cur_hp"],
                    "max_hp": m["max_hp"],
                    "intent_damage": m["intent_damage"],
                    "intent_hits": m["intent_hits"],
                }
                for m in battle_info.get("monsters", [])
                if m["alive"]
            ],
        }

        rec = DecisionRecord(
            step=env.steps,
            act=env.act,
            floor_num=env.floor_num,
            cur_hp=env.cur_hp,
            max_hp=env.max_hp,
            gold=env.gold,
            phase="BATTLE",
            turn=env.turn,
            chosen_index=chosen_idx,
            chosen_label=best_c.label,
            reason=reason,
            elapsed_ms=round(elapsed_ms, 2),
            nodes_expanded=search_out.nodes_expanded,
            candidates=top_cands,
            battle_summary=battle_summary,
        )
        return chosen_idx, rec

    def _choose_macro_action(
        self,
        env: SpireEnvironment,
        t0: float,
    ) -> tuple[int, DecisionRecord | None]:
        state = env.get_state()
        actions = env.get_legal_actions()

        if len(actions) == 1:
            a = actions[0]
            if not self.oracle_config.record_trace:
                return a.index, None
            rec = DecisionRecord(
                step=env.steps,
                act=env.act,
                floor_num=env.floor_num,
                cur_hp=env.cur_hp,
                max_hp=env.max_hp,
                gold=env.gold,
                phase=env.screen_state,
                turn=0,
                chosen_index=a.index,
                chosen_label=a.label,
                reason="唯一の合法手",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                candidates=[{"action_index": a.index, "label": a.label, "score": 0.0, "reason": "唯一の合法手"}],
            )
            return a.index, rec

        # ベースライン（ヒューリスティック）の評価を取得
        heur_decision = self.macro.decide(state, actions)
        heur_map = {c.action_index: c for c in heur_decision.candidates}

        # 自明な必須アクション（ゴールド・レリック・必須3鍵回収・CARD_SELECT確定）はゲームルール制約として即決保護
        screen = state.get("screen_state", "")
        top_h = heur_decision.candidates[0]
        if (
            (screen == "REWARDS" and top_h.score >= 240.0)
            or (screen == "REST_ROOM" and top_h.score >= 400.0)
            or (screen == "CARD_SELECT" and top_h.score >= 290.0)
        ):
            chosen_idx = top_h.action_index
            if not self.oracle_config.record_trace:
                return chosen_idx, None
            rec = DecisionRecord(
                step=env.steps,
                act=env.act,
                floor_num=env.floor_num,
                cur_hp=env.cur_hp,
                max_hp=env.max_hp,
                gold=env.gold,
                phase=screen,
                turn=0,
                chosen_index=chosen_idx,
                chosen_label=top_h.label,
                reason=top_h.reason,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                candidates=[
                    {
                        "action_index": c.action_index,
                        "label": c.label,
                        "score": round(c.score, 2),
                        "reason": c.reason,
                    }
                    for c in heur_decision.candidates[: self.oracle_config.trace_top_k]
                ],
            )
            return chosen_idx, rec

        # ヒューリスティックのみモード、または NN 非対象画面の早期リターン準備
        is_map_screen = (screen == "MAP_SCREEN")
        w_nn = self.oracle_config.nn_map_weight if is_map_screen else self.oracle_config.nn_macro_weight
        allow_map = is_map_screen and (w_nn > 0.0) and bool(
            getattr(getattr(self.evaluator, "encoder", None), "supports_map_features", False)
        )
        after_map: dict[int, dict[str, Any]] = {}
        if w_nn > 0.0:
            for a in actions:
                aft = build_sim_macro_afterstate(state, a, allow_map_afterstate=allow_map)
                if aft is not None:
                    after_map[a.index] = aft

        if w_nn <= 0.0 or not after_map:
            best_h = heur_decision.candidates[0]
            if not self.oracle_config.record_trace:
                return best_h.action_index, None
            rec = DecisionRecord(
                step=env.steps,
                act=env.act,
                floor_num=env.floor_num,
                cur_hp=env.cur_hp,
                max_hp=env.max_hp,
                gold=env.gold,
                phase=screen,
                turn=0,
                chosen_index=best_h.action_index,
                chosen_label=best_h.label,
                reason=best_h.reason,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                candidates=[
                    {
                        "action_index": c.action_index,
                        "label": c.label,
                        "score": round(c.score, 2),
                        "reason": c.reason,
                    }
                    for c in heur_decision.candidates[: self.oracle_config.trace_top_k]
                ],
            )
            return best_h.action_index, rec

        # 現在状態 + 決定論的 Afterstate（乱数リークなし）を一括バッチ推論
        ordered_indices = list(after_map.keys())
        states_to_eval: list[dict[str, Any]] = [state] + [after_map[idx] for idx in ordered_indices]
        preds = self.evaluator.evaluate_states(states_to_eval)
        base_pred = preds[0]
        pred_by_action = {idx: p for idx, p in zip(ordered_indices, preds[1:])}

        # 対数オッズ価値スケーリング（または従来値）で NN Afterstate 価値とヒューリスティックをブレンド
        h_scores = [heur_map[a.index].score for a in actions]
        nn_vals = [
            (
                pred_by_action.get(a.index, base_pred).logit_combined_value
                if self.oracle_config.use_logit_value
                else pred_by_action.get(a.index, base_pred).combined_value
            )
            for a in actions
        ]
        if self.oracle_config.legacy_minmax_blend:
            h_min, h_max = min(h_scores), max(h_scores)
            h_span = max(self.oracle_config.heur_blend_tau, h_max - h_min)
            totals = []
            for nv, hs in zip(nn_vals, h_scores):
                # Act 3 必須炎エリート経路や選択済みトグル禁止など 180点以上のハード制約差は減衰させず維持
                hard_pen = -200.0 if (h_max - hs) >= 180.0 else 0.0
                h_norm = (((hs - h_min) / h_span) * 100.0 if (h_max - h_min) > 1e-5 else 50.0)
                totals.append(w_nn * nv + (1.0 - w_nn) * h_norm + hard_pen)
        else:
            w_dir = w_nn if is_map_screen else self.oracle_config.nn_direct_macro_weight
            totals = blend_macro_scores(
                nn_values=nn_vals,
                heur_values=h_scores,
                w_nn=w_nn,
                nn_tau=self.oracle_config.nn_blend_tau,
                heur_tau=self.oracle_config.heur_blend_tau,
                base_win_prob=(base_pred.win_prob if self.oracle_config.variance_adaptive_blend else None),
                w_direct=w_dir,
            )

        blended: list[tuple[float, int, str, str]] = []
        for a, total in zip(actions, totals):
            pred = pred_by_action.get(a.index, base_pred)
            hc = heur_map[a.index]
            delta_win = (pred.win_prob - base_pred.win_prob) * 100.0
            delta_fl = pred.expected_floor - base_pred.expected_floor
            reason = (
                f"NN勝率 {pred.win_prob*100:.1f}% ({delta_win:+.1f}%) / "
                f"予測到達 {pred.expected_floor:.1f}F ({delta_fl:+.1f}F) | {hc.reason}"
            )
            blended.append((total, a.index, a.label, reason))

        blended.sort(key=lambda x: x[0], reverse=True)
        best_score, chosen_idx, chosen_label, chosen_reason = blended[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not self.oracle_config.record_trace:
            return chosen_idx, None

        rec = DecisionRecord(
            step=env.steps,
            act=env.act,
            floor_num=env.floor_num,
            cur_hp=env.cur_hp,
            max_hp=env.max_hp,
            gold=env.gold,
            phase=screen,
            turn=0,
            chosen_index=chosen_idx,
            chosen_label=chosen_label,
            reason=chosen_reason,
            elapsed_ms=round(elapsed_ms, 2),
            candidates=[
                {
                    "action_index": aidx,
                    "label": lbl,
                    "score": round(sc, 2),
                    "reason": rsn,
                }
                for sc, aidx, lbl, rsn in blended[: self.oracle_config.trace_top_k]
            ],
        )
        return chosen_idx, rec
