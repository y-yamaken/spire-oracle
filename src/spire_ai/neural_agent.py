"""Spire Oracle: 学習済み Transformer NN × C++ 戦闘探索のハイブリッドエージェント。

非戦闘マクロでは各合法手の 1 手先状態（Afterstate）を SpireOracleNet でバッチ評価し、
「予測勝率差分 ΔWin%」「予測到達フロア差分 ΔFloor」を直接根拠として意思決定・可視化する。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from spire_ai.agent import AgentConfig, DecisionRecord, HybridSpireAgent, RunSummary
from spire_ai.env import CombatSearchOutput, SpireEnvironment
from spire_ai.nn.inference import OracleEvaluator, OraclePrediction


@dataclass(frozen=True)
class OracleHybridConfig(AgentConfig):
    """NN ハイブリッドエージェントの追加設定。"""

    nn_macro_weight: float = 0.65   # マクロ判断における NN Afterstate 価値の重み (0.0..1.0)
    nn_battle_bonus: float = 25.0   # 戦闘 Top-K 候補の NN 盤面評価ブレンド係数
    nn_battle_top_k: int = 3        # 戦闘で NN 再評価を行う上位候補数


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
        state = env.get_state() if self.oracle_config.record_trace else None
        is_boss = (
            bool(state["battle"]["is_boss"])
            if state is not None
            else (env.floor_num in (16, 33, 50, 51, 56))
        )
        det = self.oracle_config.boss_determinizations if is_boss else self.oracle_config.determinizations
        look = self.oracle_config.boss_lookahead_turns if is_boss else self.oracle_config.lookahead_turns

        search_out: CombatSearchOutput = env.search_battle(
            determinizations=det,
            lookahead_turns=look,
            intra_turn_beam=self.oracle_config.intra_turn_beam,
            inter_turn_beam=self.oracle_config.inter_turn_beam,
            max_actions_per_turn=self.oracle_config.max_actions_per_turn,
            rng_seed=step_seed,
        )

        # 上位 K 候補の 1 手後盤面を NN で一括評価（Neural Reranking）
        top_k = min(self.oracle_config.nn_battle_top_k, len(search_out.candidates))
        nn_preds: dict[int, OraclePrediction] = {}
        if top_k > 1 and self.oracle_config.nn_battle_bonus > 0.0:
            after_states: list[dict[str, Any]] = []
            cand_slice = search_out.candidates[:top_k]
            for c in cand_slice:
                sim = env.clone()
                sim.step(c.action_index)
                after_states.append(sim.get_state())
            preds = self.evaluator.evaluate_states(after_states)
            for c, p in zip(cand_slice, preds):
                nn_preds[c.action_index] = p

        ranked = []
        for c in search_out.candidates:
            p = nn_preds.get(c.action_index)
            nn_val = 0.0
            if p is not None:
                nn_val = (p.battle_hp_ratio * 0.6 + p.win_prob * 0.4) * self.oracle_config.nn_battle_bonus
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

        # 自明な回収アクション（ゴールド・レリック・必須鍵・ポーション空き回収）がある報酬画面は即決
        screen = state.get("screen_state", "")
        if screen == "REWARDS":
            top_h = heur_decision.candidates[0]
            if top_h.score >= 240.0:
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

        # 現在状態 + 全合法手の Afterstate（1手後状態）を一括バッチ推論
        states_to_eval: list[dict[str, Any]] = [state]
        terminal_overrides: list[OraclePrediction | None] = [None]
        for a in actions:
            sim = env.clone()
            sim.step(a.index)
            if sim.is_done:
                if sim.outcome == "VICTORY":
                    terminal_overrides.append(OraclePrediction(1.0, 56.0, 1.0))
                else:
                    terminal_overrides.append(OraclePrediction(0.0, float(sim.floor_num), 0.0))
                states_to_eval.append(state)  # ダミー（上書きされる）
            else:
                terminal_overrides.append(None)
                states_to_eval.append(sim.get_state())

        preds = self.evaluator.evaluate_states(states_to_eval)
        base_pred = preds[0]

        # ヒューリスティックを 0..100 に正規化して NN の combined_value (0..100) とブレンド
        h_scores = [heur_map[a.index].score for a in actions]
        h_min, h_max = min(h_scores), max(h_scores)
        h_span = max(1e-6, h_max - h_min)

        w_nn = self.oracle_config.nn_macro_weight
        blended: list[tuple[float, int, str, str]] = []

        for idx_i, a in enumerate(actions):
            pred = terminal_overrides[idx_i + 1] or preds[idx_i + 1]
            hc = heur_map[a.index]
            h_norm = ((hc.score - h_min) / h_span) * 100.0 if h_span > 1e-5 else 50.0

            nn_val = pred.combined_value
            # 絶対差だけでなく現在状態からの改善幅 ΔV を強調
            delta_win = (pred.win_prob - base_pred.win_prob) * 100.0
            delta_fl = pred.expected_floor - base_pred.expected_floor

            # 候補間比較用に NN 価値をスケーリング（0..100 空間）
            total = w_nn * nn_val + (1.0 - w_nn) * h_norm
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
