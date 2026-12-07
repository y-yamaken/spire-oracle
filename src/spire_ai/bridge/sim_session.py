"""C++ シミュレーター直結のリアルタイム参謀デモセッション（LIVE SIM モード）。

Steam 版 Slay the Spire を起動していなくても、ブラウザ上の参謀 UI で
Spire Oracle（C++ Determinized Combat Search × SpireOracleNet）の推奨手・
期待残 HP・NN 勝率差分 ΔV・読み筋 PV をリアルタイムに体験・操作できる。
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import threading
from typing import Any

from spire_ai.agent import AgentConfig, DecisionRecord, HybridSpireAgent
from spire_ai.bridge.comm_advisor import AdviceCandidate, OracleAdvice
from spire_ai.env import SpireEnvironment
from spire_ai.neural_agent import OracleHybridAgent, OracleHybridConfig
from spire_ai.nn.inference import OracleEvaluator


class LiveSimSession:
    """Web 参謀 UI と連動して 1 手ずつ対話操作・自動進行できるシミュレーターセッション。"""

    def __init__(
        self,
        checkpoint_path: str | Path | None = "checkpoints/oracle_best.pt",
        seed: int = 800,
        ascension: int = 20,
        target_heart: bool = True,
        det: int = 6,
        lookahead: int = 1,
    ) -> None:
        self._lock = threading.Lock()
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.evaluator: OracleEvaluator | None = None
        if self.checkpoint_path and self.checkpoint_path.exists():
            self.evaluator = OracleEvaluator.from_checkpoint(self.checkpoint_path, device="cpu")

        self.seed = seed
        self.ascension = ascension
        self.target_heart = target_heart
        self.det = det
        self.lookahead = lookahead
        self.step_counter = 0

        self.env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=ascension)
        self.agent = self._build_agent()
        self._cached_advice: OracleAdvice | None = None
        self._history_log: list[dict[str, Any]] = []

    def _build_agent(self) -> HybridSpireAgent:
        if self.evaluator is not None:
            cfg = OracleHybridConfig(
                determinizations=self.det,
                boss_determinizations=max(self.det, 10),
                lookahead_turns=self.lookahead,
                boss_lookahead_turns=max(self.lookahead, 2),
                target_heart=self.target_heart,
                nn_macro_weight=0.65,
                record_trace=True,
                trace_top_k=6,
            )
            return OracleHybridAgent(evaluator=self.evaluator, config=cfg)

        cfg = AgentConfig(
            determinizations=self.det,
            boss_determinizations=max(self.det, 10),
            lookahead_turns=self.lookahead,
            boss_lookahead_turns=max(self.lookahead, 2),
            target_heart=self.target_heart,
            record_trace=True,
            trace_top_k=6,
        )
        return HybridSpireAgent(config=cfg)

    def reset(self, seed: int, ascension: int, target_heart: bool) -> dict[str, Any]:
        with self._lock:
            self.seed = seed
            self.ascension = ascension
            self.target_heart = target_heart
            self.step_counter = 0
            self._history_log.clear()
            self.env.reset(character="IRONCLAD", seed=seed, ascension=ascension)
            self.agent = self._build_agent()
            self._cached_advice = None
            return self._compute_payload_locked()

    def get_current_payload(self) -> dict[str, Any]:
        with self._lock:
            return self._compute_payload_locked()

    def step_action(self, action_index: int | None = None) -> dict[str, Any]:
        """指定行動（省略時は AI の最善推奨手）を 1 手実行して最新託宣を返す。"""
        with self._lock:
            if self.env.is_done:
                return self._compute_payload_locked()

            if self._cached_advice is None:
                self._compute_payload_locked()

            chosen = action_index
            if chosen is None:
                chosen = self._cached_advice.best_action_index if self._cached_advice else 0

            if chosen is not None and 0 <= chosen < self.env.num_legal_actions():
                # 履歴に直前の選択を記録
                label = ""
                if self._cached_advice:
                    for c in self._cached_advice.candidates:
                        if c.action_index == chosen:
                            label = c.label
                            break
                self._history_log.append(
                    {
                        "step": self.env.steps,
                        "floor": self.env.floor_num,
                        "phase": "BATTLE" if self.env.is_in_battle else self.env.screen_state,
                        "label": label or f"Action #{chosen}",
                    }
                )
                self.env.step(chosen)
                self.step_counter += 1
                self._cached_advice = None

            return self._compute_payload_locked()

    def step_multiple(self, count: int = 5) -> dict[str, Any]:
        """AI 推奨手で最大 count ステップ連続進行する（早送り観戦用）。"""
        payload = self.get_current_payload()
        for _ in range(max(1, min(count, 40))):
            if self.env.is_done:
                break
            payload = self.step_action(None)
        return payload

    def _compute_payload_locked(self) -> dict[str, Any]:
        state = self.env.get_state()
        if self._cached_advice is not None:
            return {
                "advice": asdict(self._cached_advice),
                "history": self._history_log[-15:],
                "meta": {
                    "seed": self.seed,
                    "ascension": self.ascension,
                    "target_heart": self.target_heart,
                    "has_nn": self.evaluator is not None,
                    "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
                },
            }

        pred = self.evaluator.evaluate_state(state) if self.evaluator is not None else None

        if self.env.is_done or self.env.num_legal_actions() <= 0:
            advice = OracleAdvice(
                mode="LIVE_SIM",
                in_game=True,
                in_battle=False,
                screen_state=self.env.outcome,
                act=self.env.act,
                floor_num=self.env.floor_num,
                cur_hp=self.env.cur_hp,
                max_hp=self.env.max_hp,
                gold=self.env.gold,
                ascension=self.env.ascension,
                keys=dict(state["keys"]),
                deck_size=len(state["deck"]),
                relic_count=len(state["relics"]),
                win_prob=1.0 if self.env.outcome == "VICTORY" else 0.0,
                expected_floor=float(self.env.floor_num),
                battle_hp_ratio=self.env.cur_hp / max(1, self.env.max_hp),
                best_command=None,
                best_action_index=None,
                headline=f"ラン終了: {self.env.outcome} (Act {self.env.act} Floor {self.env.floor_num})",
                candidates=[],
                state=state,
            )
            self._cached_advice = advice
            return self._compute_payload_locked()

        step_seed = (self.seed * 1000003 + self.step_counter * 9176 + 13) & 0xFFFFFFFFFFFFFFFF
        best_idx, rec = self.agent.choose_action(self.env, step_seed=step_seed)
        cands = self._record_to_candidates(rec)
        headline = f"推奨: {rec.chosen_label} — {rec.reason}" if rec else "推奨手を算出しました"

        advice = OracleAdvice(
            mode="LIVE_SIM",
            in_game=True,
            in_battle=self.env.is_in_battle,
            screen_state="BATTLE" if self.env.is_in_battle else self.env.screen_state,
            act=self.env.act,
            floor_num=self.env.floor_num,
            cur_hp=self.env.cur_hp,
            max_hp=self.env.max_hp,
            gold=self.env.gold,
            ascension=self.env.ascension,
            keys=dict(state["keys"]),
            deck_size=len(state["deck"]),
            relic_count=len(state["relics"]),
            win_prob=pred.win_prob if pred else None,
            expected_floor=pred.expected_floor if pred else None,
            battle_hp_ratio=pred.battle_hp_ratio if pred else None,
            best_command=f"STEP {best_idx}",
            best_action_index=best_idx,
            headline=headline,
            candidates=cands,
            state=state,
        )
        self._cached_advice = advice
        return self._compute_payload_locked()

    @staticmethod
    def _record_to_candidates(rec: DecisionRecord | None) -> list[AdviceCandidate]:
        if rec is None:
            return []
        out: list[AdviceCandidate] = []
        for rank, c in enumerate(rec.candidates, start=1):
            if rec.phase == "BATTLE":
                rsn = (
                    f"期待残HP {c.get('expected_hp', 0):.1f} / 期待被ダメ {c.get('expected_damage', 0):.1f} / "
                    f"先読み勝率 {c.get('win_rate', 0)*100:.0f}% / リーサル {c.get('lethal_rate', 0)*100:.0f}%"
                )
                out.append(
                    AdviceCandidate(
                        rank=rank,
                        action_index=int(c["action_index"]),
                        command=f"STEP {c['action_index']}",
                        label=str(c["label"]),
                        score=float(c["score"]),
                        reason=rsn,
                        expected_hp=float(c.get("expected_hp", 0.0)),
                        win_rate=float(c.get("win_rate", 0.0)),
                        pv=[str(x) for x in c.get("pv", [])],
                    )
                )
            else:
                out.append(
                    AdviceCandidate(
                        rank=rank,
                        action_index=int(c["action_index"]),
                        command=f"STEP {c['action_index']}",
                        label=str(c["label"]),
                        score=float(c["score"]),
                        reason=str(c.get("reason", "")),
                    )
                )
        return out
