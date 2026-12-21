"""ミクロ（C++ 戦闘探索）× マクロ戦略を統合したハイブリッドエージェント。

すべての意思決定で「思考トレース（候補手ランキング・期待残HP・読み筋・選択理由）」を
記録でき、Phase 1 の可視化・ベンチマークおよび Phase 2 の学習データ収集にそのまま使える。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from spire_ai.env import CombatSearchOutput, SpireEnvironment
from spire_ai.macro import MacroDecision, MacroStrategy


@dataclass(frozen=True)
class AgentConfig:
    """ハイブリッドエージェントの探索・戦略設定。"""

    determinizations: int = 8
    elite_determinizations: int | None = None
    boss_determinizations: int = 12
    lookahead_turns: int = 1
    elite_lookahead_turns: int | None = None
    boss_lookahead_turns: int = 2
    intra_turn_beam: int = 16
    inter_turn_beam: int = 4
    max_actions_per_turn: int = 14
    target_heart: bool = False
    record_trace: bool = False
    trace_top_k: int = 5


@dataclass
class DecisionRecord:
    """1 手分の思考記録（コンソール実況・JSON/HTML リプレイ可視化用）。"""

    step: int
    act: int
    floor_num: int
    cur_hp: int
    max_hp: int
    gold: int
    phase: str  # "BATTLE" or screen_state
    turn: int
    chosen_index: int
    chosen_label: str
    reason: str
    elapsed_ms: float
    nodes_expanded: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)
    battle_summary: dict[str, Any] | None = None


@dataclass
class RunSummary:
    """1 ランの完了サマリー。"""

    seed: int
    ascension: int
    target_heart: bool
    outcome: str
    act: int
    floor_num: int
    final_hp: int
    max_hp: int
    deck_size: int
    relic_count: int
    keys: dict[str, bool]
    total_steps: int
    elapsed_sec: float
    trace: list[DecisionRecord] = field(default_factory=list)


class HybridSpireAgent:
    """C++ 不完全情報戦闘探索 × 根拠付きマクロ戦略のハイブリッド AI。"""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.macro = MacroStrategy(target_heart=self.config.target_heart)

    def choose_action(
        self,
        env: SpireEnvironment,
        step_seed: int,
    ) -> tuple[int, DecisionRecord | None]:
        """現在の環境状態に対して最善の行動インデックスと（任意で）思考記録を返す。"""
        t0 = time.perf_counter()

        if env.is_in_battle:
            state = env.get_state()
            is_boss = bool(state["battle"]["is_boss"])
            is_elite = bool(state["battle"]["is_elite"])

            e_det = (
                self.config.elite_determinizations
                if self.config.elite_determinizations is not None
                else max(self.config.determinizations, min(self.config.boss_determinizations, 8))
            )
            e_look = (
                self.config.elite_lookahead_turns
                if self.config.elite_lookahead_turns is not None
                else max(self.config.lookahead_turns, min(self.config.boss_lookahead_turns, 2))
            )
            det = self.config.boss_determinizations if is_boss else (e_det if is_elite else self.config.determinizations)
            look = self.config.boss_lookahead_turns if is_boss else (e_look if is_elite else self.config.lookahead_turns)

            search_out: CombatSearchOutput = env.search_battle(
                determinizations=det,
                lookahead_turns=look,
                intra_turn_beam=self.config.intra_turn_beam,
                inter_turn_beam=self.config.inter_turn_beam,
                max_actions_per_turn=self.config.max_actions_per_turn,
                rng_seed=step_seed,
            )
            chosen_idx = search_out.best_action_index
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if not self.config.record_trace:
                return chosen_idx, None

            best = search_out.candidates[0]
            second = search_out.candidates[1] if len(search_out.candidates) > 1 else None
            delta_str = (
                f" (次善比 +{best.mean_score - second.mean_score:.1f})"
                if second is not None
                else ""
            )
            reason = (
                f"期待残HP {best.expected_hp:.1f} / 期待被ダメ {best.expected_damage:.1f} / "
                f"勝率 {best.win_rate * 100:.0f}% / リーサル {best.lethal_rate * 100:.0f}%{delta_str}"
            )

            top_cands = [
                {
                    "action_index": c.action_index,
                    "label": c.label,
                    "score": round(c.mean_score, 2),
                    "expected_hp": round(c.expected_hp, 2),
                    "expected_damage": round(c.expected_damage, 2),
                    "win_rate": round(c.win_rate, 3),
                    "lethal_rate": round(c.lethal_rate, 3),
                    "pv": list(c.sample_pv),
                }
                for c in search_out.candidates[: self.config.trace_top_k]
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
                chosen_label=best.label,
                reason=reason,
                elapsed_ms=round(elapsed_ms, 2),
                nodes_expanded=search_out.nodes_expanded,
                candidates=top_cands,
                battle_summary=battle_summary,
            )
            return chosen_idx, rec

        # 非戦闘（マクロ選択）
        state = env.get_state()
        actions = env.get_legal_actions()
        decision: MacroDecision = self.macro.decide(state, actions)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not self.config.record_trace:
            return decision.chosen_index, None

        top_cands = [
            {
                "action_index": c.action_index,
                "label": c.label,
                "score": round(c.score, 2),
                "reason": c.reason,
            }
            for c in decision.candidates[: self.config.trace_top_k]
        ]

        rec = DecisionRecord(
            step=env.steps,
            act=env.act,
            floor_num=env.floor_num,
            cur_hp=env.cur_hp,
            max_hp=env.max_hp,
            gold=env.gold,
            phase=env.screen_state,
            turn=0,
            chosen_index=decision.chosen_index,
            chosen_label=decision.chosen_label,
            reason=decision.reason,
            elapsed_ms=round(elapsed_ms, 2),
            nodes_expanded=0,
            candidates=top_cands,
            battle_summary=None,
        )
        return decision.chosen_index, rec

    def play_run(
        self,
        seed: int = 1,
        ascension: int = 0,
        character: str = "IRONCLAD",
        max_steps: int = 8000,
    ) -> RunSummary:
        """1 ランを最後までプレイし、サマリー（および任意で全思考トレース）を返す。"""
        env = SpireEnvironment(character=character, seed=seed, ascension=ascension)
        trace: list[DecisionRecord] = []
        t0 = time.perf_counter()

        step_counter = 0
        while not env.is_done and step_counter < max_steps:
            if env.num_legal_actions() <= 0:
                break
            step_seed = (seed * 1000003 + step_counter * 9176 + 13) & 0xFFFFFFFFFFFFFFFF
            action_idx, rec = self.choose_action(env, step_seed=step_seed)
            if rec is not None:
                trace.append(rec)
            env.step(action_idx)
            step_counter += 1

        elapsed = time.perf_counter() - t0
        final_state = env.get_state()
        return RunSummary(
            seed=seed,
            ascension=ascension,
            target_heart=self.config.target_heart,
            outcome=env.outcome,
            act=env.act,
            floor_num=env.floor_num,
            final_hp=env.cur_hp,
            max_hp=env.max_hp,
            deck_size=len(final_state["deck"]),
            relic_count=len(final_state["relics"]),
            keys=dict(final_state["keys"]),
            total_steps=env.steps,
            elapsed_sec=round(elapsed, 3),
            trace=trace,
        )
