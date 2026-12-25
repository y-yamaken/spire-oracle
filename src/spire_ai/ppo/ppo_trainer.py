"""Phase 0 Kickstart / ExIt 模倣蒸留 + Phase 1 End-to-End PPO + 非対称山札順 Critic 学習器。

特徴:
1. Phase 0 (Kickstart / DAgger + ExIt Search + Deep Ensemble Imitation):
   - 戦闘中スロットは C++ 並列決定化先読み探索のボルツマン分布 (`compute_combat_exit_teacher`)、
     非戦闘スロットは最強アンサンブル (`OracleEvaluator` + `Afterstate`) のソフト分布を教師とする。
   - DAgger 確率アニーリング (`teacher_exec_prob: 0.85 -> 0.15`) により、Act 4 心臓到達軌跡と
     生徒自身の訪問状態分布の両方をカバーしつつ、非対称 Critic と HL-Gauss 価値頭も同時立ち上げする。
2. Phase 1 (End-to-End PPO + Asymmetric Critic + Decaying Kickstart KL Anchor + KL Brake):
   - Clipped PPO Surrogate (`clip_eps=0.2`), Macro/Micro 分離 GAE, 画面別エントロピーボーナス,
     51-bin HL-Gauss 分布価値損失, 非対称 3 成分 Critic Huber 損失, 3 補助予測損失を統合学習する。
   - `target_kl=0.03` 超過時のミニバッチ・エポック早期打ち切りと `ModelEMA(decay=0.998)` で崩壊を防ぐ。
   - ローカル GPU 実行時は `GpuLoadGuard(duty_cycle=0.55)` を遵守する。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spire_ai.afterstate import build_sim_macro_afterstate
from spire_ai.env import LegalAction
from spire_ai.macro import MacroStrategy
from spire_ai.nn.gpu_guard import GpuLoadGuard
from spire_ai.nn.inference import OracleEvaluator, blend_macro_scores
from spire_ai.ppo.policy_net import (
    MAX_ACTIONS,
    ModelEMA,
    SpirePolicyNet,
    hl_gauss_loss,
)
from spire_ai.ppo.rollout import RolloutBatch, collect_rollout


class HybridTeacherDistiller:
    """BatchSpireEnv の各スロットに対し、戦闘 ExIt 探索教師 + 非戦闘アンサンブル教師分布を一括生成する。"""

    def __init__(
        self,
        oracle_evaluator: OracleEvaluator | None = None,
        combat_det: int = 3,
        elite_det: int = 4,
        boss_det: int = 5,
        intra_beam: int = 20,
        inter_beam: int = 4,
        combat_temperature: float = 3.5,
        macro_temperature: float = 4.0,
        nn_macro_weight: float = 0.58,
        nn_direct_macro_weight: float = 0.80,
        nn_map_weight: float = 0.22,
        combat_only: bool = False,
        rng_seed: int = 77777,
    ) -> None:
        self.oracle_evaluator = oracle_evaluator
        self.combat_only = combat_only
        self.combat_det = combat_det
        self.elite_det = elite_det
        self.boss_det = boss_det
        self.intra_beam = intra_beam
        self.inter_beam = inter_beam
        self.combat_temperature = combat_temperature
        self.macro_temperature = macro_temperature
        self.nn_macro_weight = nn_macro_weight
        self.nn_direct_macro_weight = nn_direct_macro_weight
        self.nn_map_weight = nn_map_weight
        self.rng_seed = rng_seed
        self._call_count = 0
        self._macro_heart = MacroStrategy(target_heart=True)
        self._macro_std = MacroStrategy(target_heart=False)

    def __call__(
        self,
        benv: Any,
        obs: dict[str, Any],
        step_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._call_count += 1
        num_envs = int(benv.num_envs)

        # 1. 戦闘スロットは C++ スレッド並列で一括 ExIt 探索
        combat_out = benv.compute_combat_exit_teacher(
            det=self.combat_det,
            elite_det=self.elite_det,
            boss_det=self.boss_det,
            intra_beam=self.intra_beam,
            inter_beam=self.inter_beam,
            temperature=float(self.combat_temperature),
            rng_seed=int(self.rng_seed + self._call_count * 131 + step_idx),
        )
        probs = np.array(combat_out["teacher_probs"], dtype=np.float32, copy=True)
        has_teacher = np.array(combat_out["has_teacher"], dtype=bool, copy=True)

        # C++ 側でマスクされた非合法手があれば再正規化
        act_mask = obs["act_mask"]
        probs *= act_mask.astype(np.float32)
        for e in range(num_envs):
            if has_teacher[e]:
                s = float(probs[e].sum())
                if s > 1e-6:
                    probs[e] /= s
                else:
                    has_teacher[e] = False

        if self.combat_only:
            return probs, has_teacher

        # 2. 非戦闘スロットのマクロ教師分布を一括バッチ評価で生成
        in_combat = obs["in_combat"]
        macro_jobs: list[tuple[int, dict[str, Any], list[LegalAction], list[float], dict[int, int], bool]] = []
        batched_states: list[dict[str, Any]] = []

        supports_map = bool(
            self.oracle_evaluator is not None
            and getattr(getattr(self.oracle_evaluator, "encoder", None), "supports_map_features", False)
        )

        for e in range(num_envs):
            if bool(in_combat[e]):
                continue
            legal_mask = act_mask[e]
            if int(legal_mask.sum()) <= 1:
                continue

            raw_env = benv.clone_env(e)
            state = raw_env.get_state_dict()
            raw_acts = raw_env.get_legal_actions()
            n_act = min(MAX_ACTIONS, len(raw_acts))
            if n_act <= 1:
                continue

            actions = [
                LegalAction(
                    index=int(a.index),
                    bits=int(a.bits),
                    is_battle=bool(a.is_battle),
                    kind=str(a.kind),
                    label=str(a.label),
                )
                for a in raw_acts[:n_act]
            ]
            t_heart = bool(benv.slot_target_heart(e))
            strat = self._macro_heart if t_heart else self._macro_std
            heur_dec = strat.decide(state, actions)
            heur_map = {c.action_index: c.score for c in heur_dec.candidates}
            h_scores = [float(heur_map.get(a.index, 0.0)) for a in actions]

            screen = str(state.get("screen_state", ""))
            is_map = screen == "MAP_SCREEN"
            pos_map: dict[int, int] = {}

            if self.oracle_evaluator is not None:
                base_pos = len(batched_states)
                batched_states.append(state)
                pos_map[-1] = base_pos
                allow_map = is_map and supports_map
                for a in actions:
                    aft = build_sim_macro_afterstate(state, a, allow_map_afterstate=allow_map)
                    if aft is not None:
                        pos_map[a.index] = len(batched_states)
                        batched_states.append(aft)

            macro_jobs.append((e, state, actions, h_scores, pos_map, is_map))

        all_preds = (
            self.oracle_evaluator.evaluate_states(batched_states)
            if (self.oracle_evaluator is not None and batched_states)
            else []
        )

        for e, state, actions, h_scores, pos_map, is_map in macro_jobs:
            n_act = len(actions)
            if all_preds and -1 in pos_map and len(pos_map) > 1:
                base_p = all_preds[pos_map[-1]]
                nn_vals = [
                    all_preds[pos_map[a.index]].combined_value if a.index in pos_map else base_p.combined_value
                    for a in actions
                ]
                w_nn = self.nn_map_weight if is_map else self.nn_macro_weight
                w_dir = w_nn if is_map else self.nn_direct_macro_weight
                totals = blend_macro_scores(
                    nn_values=nn_vals,
                    heur_values=h_scores,
                    w_nn=w_nn,
                    nn_tau=3.5,
                    heur_tau=25.0,
                    base_win_prob=base_p.win_prob,
                    w_direct=w_dir,
                )
            else:
                totals = h_scores

            sc = np.asarray(totals, dtype=np.float64)
            legal = act_mask[e, :n_act]
            if not legal.any():
                continue
            sc = np.where(legal, sc, -1e9)
            tau = max(1.0, float(self.macro_temperature))
            z = np.clip((sc - float(sc[legal].max())) / tau, -40.0, 0.0)
            w = np.where(legal, np.exp(z), 0.0)
            s_w = float(w.sum())
            if s_w > 1e-9:
                probs[e].fill(0.0)
                probs[e, :n_act] = (w / s_w).astype(np.float32)
                has_teacher[e] = True

        return probs, has_teacher


@dataclass
class PPOTrainConfig:
    """Kickstart 蒸留 + PPO 学習のハイパーパラメータ設定。"""

    lr: float = 3e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.5
    minibatch_size: int = 512
    kickstart_epochs: int = 3
    ppo_epochs: int = 4
    clip_eps: float = 0.20
    target_kl: float = 0.030
    value_coef: float = 0.50
    critic_coef: float = 0.50
    aux_win_coef: float = 0.25
    aux_floors_coef: float = 0.10
    aux_hp_coef: float = 0.10
    ent_coef_macro: float = 0.020
    ent_coef_combat: float = 0.003
    ema_decay: float = 0.998
    gamma_macro: float = 0.9995
    lam_macro: float = 0.95
    gamma_micro: float = 0.997
    lam_micro: float = 0.95
    use_amp: bool = True
    duty_cycle: float = 0.55
    enable_gpu_guard: bool = True


class PPOTrainer:
    """SpirePolicyNet + AsymmetricCriticTower の Kickstart & PPO 統合トレーナー。"""

    def __init__(
        self,
        model: SpirePolicyNet,
        device: torch.device | str,
        config: PPOTrainConfig | None = None,
    ) -> None:
        self.cfg = config or PPOTrainConfig()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.ema = ModelEMA(self.model, decay=self.cfg.ema_decay)
        self.kickstart_ref: SpirePolicyNet | None = None

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=(0.9, 0.999),
        )

        self.is_cuda = self.device.type == "cuda"
        self.amp_enabled = bool(self.cfg.use_amp and self.is_cuda)
        if self.amp_enabled and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
            self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        else:
            self.amp_dtype = torch.float16
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.gpu_guard = GpuLoadGuard(
            duty_cycle=self.cfg.duty_cycle,
            enabled=bool(self.cfg.enable_gpu_guard and self.is_cuda),
        )
        self.global_env_steps = 0
        self._kickstart_replay: list[dict[str, np.ndarray]] = []
        self._kickstart_max_chunks = 8

    def set_learning_rate(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)

    def freeze_kickstart_reference(self) -> None:
        """Phase 0 終了時点の EMA モデルを Kickstart KL アンカー参照方策として凍結保存する。"""
        self._kickstart_replay.clear()
        self.kickstart_ref = copy.deepcopy(self.ema.shadow).to(self.device).eval()
        for p in self.kickstart_ref.parameters():
            p.requires_grad_(False)

    def _compute_value_and_aux_losses(
        self,
        out: dict[str, torch.Tensor],
        mb: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """非対称 3 成分 Critic + 51-bin HL-Gauss 公開価値 + 3 補助予測損失を共通計算する。"""
        m_cfg = self.model.config
        val_loss = hl_gauss_loss(
            logits=out["value_logits"],
            targets=mb["returns"],
            vmin=m_cfg.value_vmin,
            vmax=m_cfg.value_vmax,
            num_bins=m_cfg.value_bins,
            sigma=m_cfg.value_sigma,
        )
        critic_loss = F.smooth_l1_loss(out["critic_v_comp"], mb["ret_comp"], beta=0.25)

        total = self.cfg.value_coef * val_loss + self.cfg.critic_coef * critic_loss

        win_mask = mb["aux_win_mask"]
        if win_mask.any():
            aux_win = F.binary_cross_entropy_with_logits(
                out["pwin_logit"][win_mask],
                mb["aux_win_target"][win_mask],
            )
            total = total + self.cfg.aux_win_coef * aux_win
            aux_win_v = float(aux_win.detach().item())
        else:
            aux_win_v = 0.0

        fl_mask = mb["aux_floors_mask"]
        if fl_mask.any():
            aux_fl = F.smooth_l1_loss(
                out["floors_pred"][fl_mask],
                mb["aux_floors_target"][fl_mask],
                beta=0.10,
            )
            total = total + self.cfg.aux_floors_coef * aux_fl
            aux_fl_v = float(aux_fl.detach().item())
        else:
            aux_fl_v = 0.0

        hp_mask = mb["aux_hp_mask"]
        if hp_mask.any():
            aux_hp = F.smooth_l1_loss(
                out["hp_pred"][hp_mask],
                mb["aux_hp_target"][hp_mask],
                beta=0.10,
            )
            total = total + self.cfg.aux_hp_coef * aux_hp
            aux_hp_v = float(aux_hp.detach().item())
        else:
            aux_hp_v = 0.0

        stats = {
            "val_loss": float(val_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "aux_win": aux_win_v,
            "aux_floors": aux_fl_v,
            "aux_hp": aux_hp_v,
        }
        return total, stats

    def _optimizer_step(self, loss: torch.Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = float(nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm).item())
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm).item())
            self.optimizer.step()
        self.ema.update(self.model)
        return grad_norm

    def _rollout_to_flat_numpy(self, rollout: RolloutBatch) -> dict[str, np.ndarray]:
        """Kickstart リプレイリングバッファ用に 1 ロールアウトを [T*N, ...] NumPy 辞書へ平坦化する。"""
        total = rollout.num_steps * rollout.num_envs
        flat: dict[str, np.ndarray] = {}
        for k, arr in rollout.obs_arrays.items():
            flat[k] = arr.reshape((total,) + arr.shape[2:]).copy()
        for k in (
            "returns",
            "ret_comp",
            "aux_win_target",
            "aux_win_mask",
            "aux_floors_target",
            "aux_floors_mask",
            "aux_hp_target",
            "aux_hp_mask",
        ):
            arr = getattr(rollout, k)
            flat[k] = arr.reshape((total,) + arr.shape[2:]).copy()
        assert rollout.teacher_probs is not None and rollout.has_teacher is not None
        flat["teacher_probs"] = rollout.teacher_probs.reshape((total, MAX_ACTIONS)).copy()
        flat["has_teacher"] = rollout.has_teacher.reshape((total,)).copy()
        return flat

    def update_kickstart(
        self,
        rollout: RolloutBatch,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        """Phase 0: ExIt 戦闘探索教師 & マクロアンサンブル教師からの模倣蒸留 + Critic/Value 事前学習。"""
        gen = rng or np.random.default_rng()
        new_samples = rollout.num_steps * rollout.num_envs
        self.global_env_steps += new_samples

        self._kickstart_replay.append(self._rollout_to_flat_numpy(rollout))
        if len(self._kickstart_replay) > self._kickstart_max_chunks:
            self._kickstart_replay.pop(0)

        merged: dict[str, np.ndarray] = {
            k: np.concatenate([ch[k] for ch in self._kickstart_replay], axis=0)
            for k in self._kickstart_replay[0]
        }
        pool_size = int(merged["returns"].shape[0])
        mb_size = min(pool_size, self.cfg.minibatch_size)
        # 蓄積プールから毎イテレーション最大 kickstart_epochs * 24 ミニバッチを高速サンプリング更新
        max_mbs_per_epoch = min(24, max(1, (pool_size + mb_size - 1) // mb_size))

        dtype_map: dict[str, torch.dtype] = {
            "cond": torch.long,
            "global_feats": torch.float32,
            "boss_id": torch.long,
            "card_ids": torch.long,
            "card_zones": torch.long,
            "card_feats": torch.float32,
            "card_mask": torch.bool,
            "relic_ids": torch.long,
            "relic_feats": torch.float32,
            "relic_mask": torch.bool,
            "potion_ids": torch.long,
            "potion_feats": torch.float32,
            "potion_mask": torch.bool,
            "monster_ids": torch.long,
            "monster_feats": torch.float32,
            "monster_mask": torch.bool,
            "option_feats": torch.float32,
            "option_mask": torch.bool,
            "act_verbs": torch.long,
            "act_src_tok": torch.long,
            "act_dst_tok": torch.long,
            "act_feats": torch.float32,
            "act_mask": torch.bool,
            "priv_draw_order": torch.long,
            "returns": torch.float32,
            "ret_comp": torch.float32,
            "aux_win_target": torch.float32,
            "aux_win_mask": torch.bool,
            "aux_floors_target": torch.float32,
            "aux_floors_mask": torch.bool,
            "aux_hp_target": torch.float32,
            "aux_hp_mask": torch.bool,
            "teacher_probs": torch.float32,
            "has_teacher": torch.bool,
        }

        self.model.train()
        agg: dict[str, list[float]] = {
            "kd_loss": [],
            "teacher_acc": [],
            "val_loss": [],
            "critic_loss": [],
            "aux_win": [],
            "grad_norm": [],
        }

        for _ in range(self.cfg.kickstart_epochs):
            perm = gen.permutation(pool_size)
            for b_i in range(max_mbs_per_epoch):
                start = b_i * mb_size
                idx = perm[start : start + mb_size]
                if len(idx) < 8:
                    continue
                self.gpu_guard.begin_step()
                mb = {
                    k: torch.as_tensor(arr[idx], dtype=dtype_map[k], device=self.device)
                    for k, arr in merged.items()
                }

                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                    out = self.model.forward_with_critic(mb)
                    log_probs = F.log_softmax(out["logits"], dim=-1)
                    safe_log_probs = torch.where(mb["act_mask"], log_probs, torch.zeros_like(log_probs))

                    has_t = mb["has_teacher"]
                    if has_t.any():
                        t_probs = mb["teacher_probs"][has_t]
                        s_logp = safe_log_probs[has_t]
                        kd_loss = -(t_probs * s_logp).sum(dim=-1).mean()
                        t_top = t_probs.argmax(dim=-1)
                        s_top = out["logits"][has_t].argmax(dim=-1)
                        t_acc = float((t_top == s_top).float().mean().item())
                    else:
                        kd_loss = out["logits"].sum() * 0.0
                        t_acc = 0.0

                    v_aux_loss, v_stats = self._compute_value_and_aux_losses(out, mb)
                    loss = kd_loss + v_aux_loss

                gnorm = self._optimizer_step(loss)
                self.gpu_guard.end_step()

                agg["kd_loss"].append(float(kd_loss.detach().item()))
                agg["teacher_acc"].append(t_acc)
                agg["val_loss"].append(v_stats["val_loss"])
                agg["critic_loss"].append(v_stats["critic_loss"])
                agg["aux_win"].append(v_stats["aux_win"])
                agg["grad_norm"].append(gnorm)

        return {k: (float(np.mean(v)) if v else 0.0) for k, v in agg.items()}

    def update_ppo(
        self,
        rollout: RolloutBatch,
        kl_anchor_coef: float = 0.0,
        combat_kd_coef: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        """Phase 1: Clipped PPO + 非対称 Critic + HL-Gauss Value + 画面別 Entropy + KL ブレーキ更新。"""
        gen = rng or np.random.default_rng()
        total_samples = rollout.num_steps * rollout.num_envs
        self.global_env_steps += total_samples
        mb_size = min(total_samples, self.cfg.minibatch_size)

        self.model.train()
        agg: dict[str, list[float]] = {
            "policy_loss": [],
            "val_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_frac": [],
            "kl_ref": [],
            "aux_win": [],
            "grad_norm": [],
        }
        epochs_ran = 0

        for _ in range(self.cfg.ppo_epochs):
            perm = gen.permutation(total_samples)
            epoch_kls: list[float] = []

            for start in range(0, total_samples, mb_size):
                idx = perm[start : start + mb_size]
                if len(idx) < 8:
                    continue
                self.gpu_guard.begin_step()
                mb = rollout.flatten_to_tensors(self.device, indices=idx)

                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                    out = self.model.forward_with_critic(mb)
                    act_mask = mb["act_mask"]
                    log_probs = F.log_softmax(out["logits"], dim=-1)
                    safe_log_probs = torch.where(act_mask, log_probs, torch.zeros_like(log_probs))
                    probs = torch.exp(log_probs) * act_mask.to(log_probs.dtype)

                    chosen_logp = log_probs.gather(1, mb["actions"].unsqueeze(1)).squeeze(1)
                    log_ratio = (chosen_logp - mb["old_logp"]).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        clip_frac = float(((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item())

                    adv = mb["advantages"]
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # 画面別エントロピーボーナス (戦略画面 > 戦闘画面)
                    entropy_per = -(probs * safe_log_probs).sum(dim=-1)
                    ent_w = torch.where(
                        mb["in_combat"],
                        torch.full_like(entropy_per, self.cfg.ent_coef_combat),
                        torch.full_like(entropy_per, self.cfg.ent_coef_macro),
                    )
                    entropy_bonus = (ent_w * entropy_per).mean()

                    # Kickstart 参照方策からの減衰 KL アンカー
                    if self.kickstart_ref is not None and kl_anchor_coef > 1e-6:
                        with torch.no_grad():
                            ref_out = self.kickstart_ref(mb)
                            ref_logp = F.log_softmax(ref_out["logits"], dim=-1)
                            safe_ref_logp = torch.where(act_mask, ref_logp, torch.zeros_like(ref_logp))
                            ref_probs = torch.exp(ref_logp) * act_mask.to(ref_logp.dtype)
                        kl_ref = (ref_probs * (safe_ref_logp - safe_log_probs)).sum(dim=-1).clamp_min(0.0).mean()
                    else:
                        kl_ref = policy_loss * 0.0

                    v_aux_loss, v_stats = self._compute_value_and_aux_losses(out, mb)
                    combat_kd = policy_loss * 0.0
                    if combat_kd_coef > 1e-6 and "has_teacher" in mb and "teacher_probs" in mb:
                        c_mask = mb["has_teacher"] & mb["in_combat"]
                        if c_mask.any():
                            combat_kd = -(mb["teacher_probs"][c_mask] * safe_log_probs[c_mask]).sum(dim=-1).mean()
                    loss = (
                        policy_loss
                        - entropy_bonus
                        + float(kl_anchor_coef) * kl_ref
                        + float(combat_kd_coef) * combat_kd
                        + v_aux_loss
                    )

                gnorm = self._optimizer_step(loss)
                self.gpu_guard.end_step()

                epoch_kls.append(approx_kl)
                agg["policy_loss"].append(float(policy_loss.detach().item()))
                agg["val_loss"].append(v_stats["val_loss"])
                agg["critic_loss"].append(v_stats["critic_loss"])
                agg["entropy"].append(float(entropy_per.detach().mean().item()))
                agg["approx_kl"].append(approx_kl)
                agg["clip_frac"].append(clip_frac)
                agg["kl_ref"].append(float(kl_ref.detach().item()))
                agg["aux_win"].append(v_stats["aux_win"])
                agg["grad_norm"].append(gnorm)

            epochs_ran += 1
            if epoch_kls and float(np.mean(epoch_kls)) > self.cfg.target_kl * 1.5:
                break

        res = {k: (float(np.mean(v)) if v else 0.0) for k, v in agg.items()}
        res["epochs_ran"] = float(epochs_ran)
        return res
