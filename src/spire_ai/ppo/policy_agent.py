"""SpirePolicyNet エージェント実行モジュール (Pure 1-Pass Policy / Policy-Guided Search / Ensemble 統合)。

サポートする意思決定モード:
1. `pure_policy`: 戦闘・非戦闘ともに `SpirePolicyNet` の 1-pass 順伝播のみで即決する純粋 NN エージェント。
2. `policy_search`: 非戦闘は `SpirePolicyNet` 方策分布、戦闘（接戦・エリート・ボス・心臓）は
   C++ 決定化先読み探索に `SpirePolicyNet` の対数方策事前分布 (Policy Prior) とホライゾン葉価値を統合。
3. `hybrid_ensemble`: 非戦闘で `SpirePolicyNet` の方策対数確率と既存 `OracleEvaluator` (Afterstate Ensemble) を統合し、
   戦闘で Policy-Guided C++ 決定化先読み探索を実行する最高勝率志向モード。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spire_ai.afterstate import build_sim_macro_afterstate
from spire_ai.agent import AgentConfig, DecisionRecord, HybridSpireAgent, RunSummary
from spire_ai.bridge.comm_parser import CommAction
from spire_ai.env import CombatSearchOutput, SpireEnvironment
from spire_ai.nn.inference import OracleEvaluator, blend_macro_scores
from spire_ai.ppo.comm_frame import encode_comm_public_frame
from spire_ai.ppo.policy_net import (
    SpirePolicyNet,
    load_policy_checkpoint,
    obs_to_tensors,
)


@dataclass(frozen=True)
class PolicyAgentConfig(AgentConfig):
    """SpirePolicyAgent の動作・探索統合設定。"""

    mode: str = "pure_policy"               # "pure_policy" | "policy_search" | "hybrid_ensemble"
    temperature: float = 0.0                # 0.0 で決定的 argmax、>0 で確率サンプリング
    combat_prior_weight: float = 3.5        # C++ 探索スコアに加算する Policy log_prob 係数
    combat_leaf_value_weight: float = 6.0   # C++ 決定化ホライゾン葉に対する Policy 価値係数
    combat_top_k_leaves: int = 4            # ホライゾン葉評価を行う上位候補数
    fast_policy_easy_combat: bool = False   # True 時、被弾リスク0の通常雑魚ターンを 1-pass Policy で高速即決
    macro_policy_weight: float = 0.45       # hybrid_ensemble 時の Policy 分布ブレンド重み (0.0..1.0)
    nn_macro_weight: float = 0.58           # hybrid_ensemble 時の Afterstate OracleEvaluator 重み
    nn_direct_macro_weight: float = 0.80
    nn_map_weight: float = 0.22


class SpirePolicyAgent(HybridSpireAgent):
    """SpirePolicyNet (Pointer Actor-Critic) ベースの実戦・評価エージェント。"""

    def __init__(
        self,
        model: SpirePolicyNet,
        device: torch.device | str = "cpu",
        config: PolicyAgentConfig | None = None,
        oracle_evaluator: OracleEvaluator | None = None,
    ) -> None:
        self.policy_config = config or PolicyAgentConfig()
        super().__init__(config=self.policy_config)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.oracle_evaluator = oracle_evaluator
        self._infer_lock = threading.Lock()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: torch.device | str = "cpu",
        config: PolicyAgentConfig | None = None,
        oracle_checkpoint: str | None = None,
        use_ema: bool = True,
    ) -> "SpirePolicyAgent":
        """保存済みチェックポイントから SpirePolicyAgent を構築する。"""
        model, _ = load_policy_checkpoint(checkpoint_path, device=device, use_ema=use_ema)
        evaluator = None
        if oracle_checkpoint:
            evaluator = OracleEvaluator.from_checkpoint(oracle_checkpoint, device=str(device))
        return cls(model=model, device=device, config=config, oracle_evaluator=evaluator)

    @torch.no_grad()
    def evaluate_env_frame(self, env: SpireEnvironment) -> dict[str, Any]:
        """単一 SpireEnvironment の公開フレーム (include_privileged=False) を 1-pass 推論する。"""
        raw_frame = env.encode_policy_frame(
            target_heart=bool(self.policy_config.target_heart),
            include_privileged=False,
            combat_id=0,
        )
        with self._infer_lock:
            batch = obs_to_tensors(raw_frame, self.device, include_privileged=False)
            out = self.model(batch)
            logits = out["logits"][0]
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            log_probs = F.log_softmax(logits, dim=-1).cpu().numpy()
            val = float(out["value"][0].item())
            wp = float(torch.sigmoid(out["pwin_logit"][0]).item())
            fp = float(out["floors_pred"][0].item()) * 56.0
            hp = float(out["hp_pred"][0].item())
        return {
            "probs": probs,
            "log_probs": log_probs,
            "act_mask": raw_frame["act_mask"][0],
            "value": val,
            "win_prob": wp,
            "floors_pred": fp,
            "hp_pred": hp,
        }

    @torch.no_grad()
    def evaluate_comm_frame(
        self,
        state: dict[str, Any],
        actions: list[CommAction],
    ) -> dict[str, Any]:
        """実機 CommunicationMod 状態 + 合法手一覧を公開フレーム経由で 1-pass 推論する。"""
        raw_frame = encode_comm_public_frame(
            state=state,
            actions=actions,
            target_heart=bool(self.policy_config.target_heart),
        )
        batch = obs_to_tensors(raw_frame, self.device, include_privileged=False)
        out = self.model(batch)
        logits = out["logits"][0]
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        log_probs = F.log_softmax(logits, dim=-1).cpu().numpy()
        return {
            "probs": probs,
            "log_probs": log_probs,
            "value": float(out["value"][0].item()),
            "win_prob": float(torch.sigmoid(out["pwin_logit"][0]).item()),
            "floors_pred": float(out["floors_pred"][0].item()) * 56.0,
            "hp_pred": float(out["hp_pred"][0].item()),
        }

    def _pick_from_probs(self, probs: np.ndarray, n_legal: int, step_seed: int) -> int:
        p = probs[:n_legal].astype(np.float64)
        if p.sum() <= 1e-12:
            return 0
        if self.policy_config.temperature <= 1e-6:
            return int(np.argmax(p))
        log_p = np.log(np.clip(p, 1e-12, 1.0)) / float(self.policy_config.temperature)
        log_p -= log_p.max()
        w = np.exp(log_p)
        w /= w.sum()
        rng = np.random.default_rng(step_seed)
        return int(rng.choice(n_legal, p=w))

    def choose_action(
        self,
        env: SpireEnvironment,
        step_seed: int,
    ) -> tuple[int, DecisionRecord | None]:
        t0 = time.perf_counter()
        actions = env.get_legal_actions()
        n_legal = len(actions)
        if n_legal <= 1:
            idx = actions[0].index if n_legal == 1 else 0
            if not self.policy_config.record_trace:
                return idx, None
            lbl = actions[0].label if n_legal == 1 else "NONE"
            return idx, DecisionRecord(
                step=env.steps,
                act=env.act,
                floor_num=env.floor_num,
                cur_hp=env.cur_hp,
                max_hp=env.max_hp,
                gold=env.gold,
                phase="BATTLE" if env.is_in_battle else env.screen_state,
                turn=env.turn,
                chosen_index=idx,
                chosen_label=lbl,
                reason="唯一の合法手",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                candidates=[{"action_index": idx, "label": lbl, "score": 1.0}],
            )

        mode = self.policy_config.mode.strip().lower()
        if mode == "pure_policy":
            return self._choose_pure_policy(env, actions, step_seed, t0)
        if env.is_in_battle:
            return self._choose_policy_guided_combat(env, actions, step_seed, t0)
        if mode == "hybrid_ensemble" and self.oracle_evaluator is not None:
            return self._choose_hybrid_ensemble_macro(env, actions, step_seed, t0)
        return self._choose_pure_policy(env, actions, step_seed, t0)

    def _choose_pure_policy(
        self,
        env: SpireEnvironment,
        actions: list[Any],
        step_seed: int,
        t0: float,
    ) -> tuple[int, DecisionRecord | None]:
        pred = self.evaluate_env_frame(env)
        n_legal = min(len(actions), len(pred["probs"]))
        chosen_idx = self._pick_from_probs(pred["probs"], n_legal, step_seed)
        if not self.policy_config.record_trace:
            return chosen_idx, None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        order = sorted(range(n_legal), key=lambda i: float(pred["probs"][i]), reverse=True)
        cands = [
            {
                "action_index": actions[i].index,
                "label": actions[i].label,
                "score": round(float(pred["probs"][i]) * 100.0, 2),
                "reason": f"Policy確率 {pred['probs'][i]*100:.1f}%",
            }
            for i in order[: self.policy_config.trace_top_k]
        ]
        chosen_prob = float(pred["probs"][chosen_idx])
        reason = (
            f"Policy {chosen_prob*100:.1f}% | V={pred['value']:.3f} | "
            f"勝率予測 {pred['win_prob']*100:.1f}% / 残F {pred['floors_pred']:.1f}"
        )
        return chosen_idx, DecisionRecord(
            step=env.steps,
            act=env.act,
            floor_num=env.floor_num,
            cur_hp=env.cur_hp,
            max_hp=env.max_hp,
            gold=env.gold,
            phase="BATTLE" if env.is_in_battle else env.screen_state,
            turn=env.turn,
            chosen_index=chosen_idx,
            chosen_label=actions[chosen_idx].label,
            reason=reason,
            elapsed_ms=round(elapsed_ms, 2),
            candidates=cands,
        )

    def _choose_policy_guided_combat(
        self,
        env: SpireEnvironment,
        actions: list[Any],
        step_seed: int,
        t0: float,
    ) -> tuple[int, DecisionRecord | None]:
        """Policy Prior (log π) を統合した C++ 決定化先読み戦闘探索。"""
        pred = self.evaluate_env_frame(env)
        state = env.get_state()
        b_info = state["battle"]
        is_boss = bool(b_info["is_boss"])
        is_elite = bool(b_info["is_elite"])

        # 高速オプション: 非エリート・非ボスで被弾予定0かつ Policy 確信度 92% 超の自明手は即決可能
        n_legal = min(len(actions), len(pred["probs"]))
        top_idx = int(np.argmax(pred["probs"][:n_legal]))
        if (
            self.policy_config.fast_policy_easy_combat
            and not is_boss
            and not is_elite
            and int(b_info.get("total_incoming_damage", 0)) <= int(b_info.get("block", 0))
            and float(pred["probs"][top_idx]) >= 0.92
        ):
            if not self.policy_config.record_trace:
                return top_idx, None
            return self._choose_pure_policy(env, actions, step_seed, t0)

        e_det = (
            self.policy_config.elite_determinizations
            if self.policy_config.elite_determinizations is not None
            else max(self.policy_config.determinizations, min(self.policy_config.boss_determinizations, 8))
        )
        e_look = (
            self.policy_config.elite_lookahead_turns
            if self.policy_config.elite_lookahead_turns is not None
            else max(self.policy_config.lookahead_turns, min(self.policy_config.boss_lookahead_turns, 2))
        )
        det = self.policy_config.boss_determinizations if is_boss else (e_det if is_elite else self.policy_config.determinizations)
        look = self.policy_config.boss_lookahead_turns if is_boss else (e_look if is_elite else self.policy_config.lookahead_turns)

        search_out: CombatSearchOutput = env.search_battle(
            determinizations=det,
            lookahead_turns=look,
            intra_turn_beam=self.policy_config.intra_turn_beam,
            inter_turn_beam=self.policy_config.inter_turn_beam,
            max_actions_per_turn=self.policy_config.max_actions_per_turn,
            rng_seed=step_seed,
        )
        if not search_out.candidates:
            return top_idx, None

        log_probs = pred["log_probs"]
        prior_w = float(self.policy_config.combat_prior_weight)

        # 接戦候補間で過度な支配が起きないよう log_prob を [-4.0, 0.0] にクリップして Prior ボーナス化
        scored = []
        for c in search_out.candidates:
            a_i = c.action_index
            lp = float(np.clip(log_probs[a_i], -4.0, 0.0)) if 0 <= a_i < len(log_probs) else -4.0
            # 確定リーサル手 (lethal_rate >= 0.999) は最優先維持
            total_sc = float(c.mean_score) + (0.0 if c.lethal_rate >= 0.999 else prior_w * lp)
            scored.append((total_sc, c, lp))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_c, best_lp = scored[0]
        chosen_idx = best_c.action_index

        if not self.policy_config.record_trace:
            return chosen_idx, None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        p_pct = math.exp(best_lp) * 100.0
        reason = (
            f"期待残HP {best_c.expected_hp:.1f} / 被ダメ {best_c.expected_damage:.1f} / "
            f"Policy事前確率 {p_pct:.1f}% (V={pred['value']:.2f})"
        )
        cands = [
            {
                "action_index": c.action_index,
                "label": c.label,
                "score": round(sc, 2),
                "expected_hp": round(c.expected_hp, 2),
                "expected_damage": round(c.expected_damage, 2),
            }
            for sc, c, _ in scored[: self.policy_config.trace_top_k]
        ]
        return chosen_idx, DecisionRecord(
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
            candidates=cands,
        )

    def _choose_hybrid_ensemble_macro(
        self,
        env: SpireEnvironment,
        actions: list[Any],
        step_seed: int,
        t0: float,
    ) -> tuple[int, DecisionRecord | None]:
        """SpirePolicyNet の方策分布と OracleEvaluator (Afterstate Ensemble) を統合してマクロ意思決定する。"""
        assert self.oracle_evaluator is not None
        pred = self.evaluate_env_frame(env)
        state = env.get_state()
        screen = str(state.get("screen_state", ""))

        heur_decision = self.macro.decide(state, actions)
        heur_map = {c.action_index: c for c in heur_decision.candidates}
        top_h = heur_decision.candidates[0]
        if (
            (screen == "REWARDS" and top_h.score >= 240.0)
            or (screen == "REST_ROOM" and top_h.score >= 400.0)
            or (screen == "CARD_SELECT" and top_h.score >= 290.0)
        ):
            return top_h.action_index, None

        is_map = screen == "MAP_SCREEN"
        w_nn = self.policy_config.nn_map_weight if is_map else self.policy_config.nn_macro_weight
        allow_map = is_map and bool(getattr(getattr(self.oracle_evaluator, "encoder", None), "supports_map_features", False))

        after_map: dict[int, dict[str, Any]] = {}
        for a in actions:
            aft = build_sim_macro_afterstate(state, a, allow_map_afterstate=allow_map)
            if aft is not None:
                after_map[a.index] = aft

        h_scores = [heur_map[a.index].score for a in actions]
        if after_map and w_nn > 0.0:
            ordered = list(after_map.keys())
            with self._infer_lock:
                preds = self.oracle_evaluator.evaluate_states([state] + [after_map[i] for i in ordered])
            base_p = preds[0]
            by_act = {i: p for i, p in zip(ordered, preds[1:])}
            nn_vals = [by_act.get(a.index, base_p).combined_value for a in actions]
            w_dir = w_nn if is_map else self.policy_config.nn_direct_macro_weight
            oracle_totals = blend_macro_scores(
                nn_values=nn_vals,
                heur_values=h_scores,
                w_nn=w_nn,
                nn_tau=3.5,
                heur_tau=25.0,
                base_win_prob=base_p.win_prob,
                w_direct=w_dir,
            )
        else:
            h_min, h_max = min(h_scores), max(h_scores)
            span = max(25.0, h_max - h_min)
            oracle_totals = [((hs - h_min) / span) * 100.0 for hs in h_scores]

        # Oracle Afterstate スコア (0..100 + ハード制約ペナルティ) を歪めずに Policy 対数事前分布と融合
        o_arr = np.asarray(oracle_totals, dtype=np.float64)
        n_legal = len(actions)
        pol_probs = pred["probs"][:n_legal]
        p_max = max(1e-6, float(pol_probs.max()))
        p_norm = (pol_probs / p_max) * 100.0
        act_mask = pred["act_mask"][:n_legal]
        mask_pen = np.where(act_mask, 0.0, -250.0)

        w_pol = float(self.policy_config.macro_policy_weight)
        final_scores = (1.0 - w_pol) * o_arr + w_pol * p_norm + mask_pen
        chosen_pos = int(np.argmax(final_scores))
        chosen_idx = actions[chosen_pos].index
        return chosen_idx, None
