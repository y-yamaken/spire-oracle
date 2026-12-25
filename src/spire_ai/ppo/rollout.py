"""BatchSpireEnv ロールアウト収集と Macro/Micro 分離 GAE (3成分報酬対応) 計算モジュール。

SpireNet の核心である Macro/Micro 分離 GAE を実装する:
- Micro (戦闘中 `combat_id >= 0`): 同一戦闘内でステップ GAE を伝播し、戦闘終了直後の状態価値へブートストラップする。
- Macro (非戦闘 `combat_id < 0`): Semi-MDP として次の非戦闘意思決定までの戦闘・階層報酬の割引和を受け取り、
  途中の戦闘ステップ数によって λ が減衰・希釈されることなくマクロ意思決定間で直接 GAE を伝播する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spire_ai.ppo.policy_net import (
    ACT_FEAT_DIM,
    CARD_FEAT_DIM,
    COND_DIM,
    GLOBAL_FEAT_DIM,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_MONSTERS,
    MAX_OPTIONS,
    MAX_POTIONS,
    MAX_RELICS,
    MONSTER_FEAT_DIM,
    OPTION_FEAT_DIM,
    POTION_FEAT_DIM,
    PRIV_DRAW_K,
    RELIC_FEAT_DIM,
    SpirePolicyNet,
    obs_to_tensors,
)


@dataclass
class RolloutBatch:
    """T ステップ × N 環境分のオンポリシー軌跡と GAE / 補助教師ターゲット群。"""

    num_steps: int
    num_envs: int
    obs_arrays: dict[str, np.ndarray]        # 各キー先頭次元 [T, N, ...]
    actions: np.ndarray                      # [T, N] int64
    old_logp: np.ndarray                     # [T, N] float32
    rewards_comp: np.ndarray                 # [T, N, 3] float32
    dones: np.ndarray                        # [T, N] bool
    in_combat: np.ndarray                    # [T, N] bool
    combat_id: np.ndarray                    # [T, N] int32
    v_comp: np.ndarray                       # [T, N, 3] float32 (非対称 Critic 予測)
    adv_comp: np.ndarray                     # [T, N, 3] float32
    ret_comp: np.ndarray                     # [T, N, 3] float32
    advantages: np.ndarray                   # [T, N] float32 (ドメイン別正規化済み)
    returns: np.ndarray                      # [T, N] float32 (3成分合計リターン)
    aux_win_target: np.ndarray               # [T, N] float32
    aux_win_mask: np.ndarray                 # [T, N] bool
    aux_floors_target: np.ndarray            # [T, N] float32
    aux_floors_mask: np.ndarray              # [T, N] bool
    aux_hp_target: np.ndarray                # [T, N] float32
    aux_hp_mask: np.ndarray                  # [T, N] bool
    teacher_probs: np.ndarray | None = None  # [T, N, 64] float32 (Kickstart / ExIt 時)
    has_teacher: np.ndarray | None = None    # [T, N] bool
    completed_episodes: int = 0
    completed_wins: int = 0
    completed_a20_episodes: int = 0
    completed_a20_wins: int = 0
    mean_ep_floor: float = 0.0
    mean_a20_floor: float = 0.0

    def flatten_to_tensors(
        self,
        device: torch.device | str,
        indices: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """フラット化した [T*N, ...] から指定ミニバッチ indices を GPU Tensor 辞書として取り出す。"""
        total = self.num_steps * self.num_envs
        dev = torch.device(device)

        def _sel(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            flat = arr.reshape((total,) + arr.shape[2:])
            sub = flat if indices is None else flat[indices]
            return torch.as_tensor(sub, dtype=dtype, device=dev)

        batch: dict[str, torch.Tensor] = {
            "cond": _sel(self.obs_arrays["cond"], torch.long),
            "global_feats": _sel(self.obs_arrays["global_feats"], torch.float32),
            "boss_id": _sel(self.obs_arrays["boss_id"], torch.long),
            "card_ids": _sel(self.obs_arrays["card_ids"], torch.long),
            "card_zones": _sel(self.obs_arrays["card_zones"], torch.long),
            "card_feats": _sel(self.obs_arrays["card_feats"], torch.float32),
            "card_mask": _sel(self.obs_arrays["card_mask"], torch.bool),
            "relic_ids": _sel(self.obs_arrays["relic_ids"], torch.long),
            "relic_feats": _sel(self.obs_arrays["relic_feats"], torch.float32),
            "relic_mask": _sel(self.obs_arrays["relic_mask"], torch.bool),
            "potion_ids": _sel(self.obs_arrays["potion_ids"], torch.long),
            "potion_feats": _sel(self.obs_arrays["potion_feats"], torch.float32),
            "potion_mask": _sel(self.obs_arrays["potion_mask"], torch.bool),
            "monster_ids": _sel(self.obs_arrays["monster_ids"], torch.long),
            "monster_feats": _sel(self.obs_arrays["monster_feats"], torch.float32),
            "monster_mask": _sel(self.obs_arrays["monster_mask"], torch.bool),
            "option_feats": _sel(self.obs_arrays["option_feats"], torch.float32),
            "option_mask": _sel(self.obs_arrays["option_mask"], torch.bool),
            "act_verbs": _sel(self.obs_arrays["act_verbs"], torch.long),
            "act_src_tok": _sel(self.obs_arrays["act_src_tok"], torch.long),
            "act_dst_tok": _sel(self.obs_arrays["act_dst_tok"], torch.long),
            "act_feats": _sel(self.obs_arrays["act_feats"], torch.float32),
            "act_mask": _sel(self.obs_arrays["act_mask"], torch.bool),
            "priv_draw_order": _sel(self.obs_arrays["priv_draw_order"], torch.long),
            "actions": _sel(self.actions, torch.long),
            "old_logp": _sel(self.old_logp, torch.float32),
            "in_combat": _sel(self.in_combat, torch.bool),
            "advantages": _sel(self.advantages, torch.float32),
            "returns": _sel(self.returns, torch.float32),
            "ret_comp": _sel(self.ret_comp, torch.float32),
            "v_comp": _sel(self.v_comp, torch.float32),
            "aux_win_target": _sel(self.aux_win_target, torch.float32),
            "aux_win_mask": _sel(self.aux_win_mask, torch.bool),
            "aux_floors_target": _sel(self.aux_floors_target, torch.float32),
            "aux_floors_mask": _sel(self.aux_floors_mask, torch.bool),
            "aux_hp_target": _sel(self.aux_hp_target, torch.float32),
            "aux_hp_mask": _sel(self.aux_hp_mask, torch.bool),
        }
        if self.teacher_probs is not None and self.has_teacher is not None:
            batch["teacher_probs"] = _sel(self.teacher_probs, torch.float32)
            batch["has_teacher"] = _sel(self.has_teacher, torch.bool)
        return batch


def compute_macro_micro_gae(
    rewards_comp: np.ndarray,       # [T, N, 3]
    v_comp: np.ndarray,             # [T, N, 3]
    bootstrap_v_comp: np.ndarray,   # [N, 3]
    dones: np.ndarray,              # [T, N] bool
    in_combat: np.ndarray,          # [T, N] bool
    combat_id: np.ndarray,          # [T, N] int32
    bootstrap_in_combat: np.ndarray,  # [N] bool
    bootstrap_combat_id: np.ndarray,  # [N] int32
    gamma_macro: float = 0.9995,
    lam_macro: float = 0.95,
    gamma_micro: float = 0.997,
    lam_micro: float = 0.95,
    normalize_by_domain: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Macro/Micro 分離 3 成分 GAE を厳密計算する。

    Returns:
        adv_comp: [T, N, 3]
        ret_comp: [T, N, 3]
        advantages_norm: [T, N] (Macro/Micro ドメイン別標準化済みスカラー Advantage)
        returns_total: [T, N] (3成分合計スカラー Return)
    """
    num_steps, num_envs, _ = rewards_comp.shape
    adv_comp = np.zeros_like(rewards_comp, dtype=np.float32)

    for e in range(num_envs):
        # Micro (同一戦闘内) 用の逆方向トラッカ
        micro_gae = np.zeros(3, dtype=np.float32)
        next_is_combat = bool(bootstrap_in_combat[e])
        next_cid = int(bootstrap_combat_id[e])
        next_step_v = bootstrap_v_comp[e].astype(np.float32).copy()

        # Macro (非戦闘 Semi-MDP) 用の逆方向トラッカ
        next_macro_v = bootstrap_v_comp[e].astype(np.float32).copy()
        next_macro_gae = np.zeros(3, dtype=np.float32)
        inter_rew = np.zeros(3, dtype=np.float32)
        inter_discount = 1.0

        for t in range(num_steps - 1, -1, -1):
            r = rewards_comp[t, e]
            v = v_comp[t, e]
            done = bool(dones[t, e])
            is_c = bool(in_combat[t, e])
            cid = int(combat_id[t, e])

            if done:
                # エピソード終端: Micro / Macro ともに次状態価値 = 0
                delta = r - v
                adv_comp[t, e] = delta

                # これより前 (t-1 以前) は完全に別エピソードになるが、t-1 側の done=True で必ずリセットされる
                micro_gae.fill(0.0)
                next_is_combat = is_c
                next_cid = cid
                next_step_v = v.copy()

                if is_c:
                    # 戦闘中に死亡・勝利した場合、直前のマクロ行動から見た Semi-MDP 終端報酬を保持
                    inter_rew = r.copy()
                    inter_discount = 0.0
                    next_macro_v.fill(0.0)
                    next_macro_gae.fill(0.0)
                else:
                    inter_rew.fill(0.0)
                    inter_discount = 1.0
                    next_macro_v = v.copy()
                    next_macro_gae = delta.copy()
                continue

            if is_c:
                # 1. Micro GAE: 同一戦闘内のみ λ を伝播し、戦闘終了境界では次状態価値へ λ=0 ブートストラップ
                if next_is_combat and next_cid == cid:
                    delta_c = r + gamma_micro * next_step_v - v
                    micro_gae = delta_c + (gamma_micro * lam_micro) * micro_gae
                else:
                    delta_c = r + gamma_micro * next_step_v - v
                    micro_gae = delta_c
                adv_comp[t, e] = micro_gae

                # 2. 直前の非戦闘マクロ状態へ渡すための Semi-MDP 途中報酬を割引累積
                inter_rew = r + gamma_macro * inter_rew
                inter_discount *= gamma_macro
            else:
                # Macro Semi-MDP GAE: 途中の戦闘報酬 inter_rew を合算し、次のマクロ状態へ 1 ホップ λ 伝播！
                r_smdp = r + gamma_macro * inter_rew
                g_smdp = gamma_macro * inter_discount
                delta_m = r_smdp + g_smdp * next_macro_v - v
                macro_gae = delta_m + (g_smdp * lam_macro) * next_macro_gae
                adv_comp[t, e] = macro_gae

                # 次の逆方向マクロ親のためにマクロアンカーを更新し、戦闘累積器をクリア
                next_macro_v = v.copy()
                next_macro_gae = macro_gae.copy()
                inter_rew.fill(0.0)
                inter_discount = 1.0
                micro_gae.fill(0.0)

            next_is_combat = is_c
            next_cid = cid
            next_step_v = v.copy()

    ret_comp = adv_comp + v_comp
    adv_scalar = adv_comp.sum(axis=-1).astype(np.float32)
    ret_scalar = ret_comp.sum(axis=-1).astype(np.float32)

    adv_norm = adv_scalar.copy()
    if normalize_by_domain:
        for mask in (in_combat, ~in_combat):
            cnt = int(mask.sum())
            if cnt >= 8:
                vals = adv_norm[mask]
                mean = float(vals.mean())
                std = float(vals.std())
                adv_norm[mask] = (vals - mean) / max(1e-6, std)
            elif cnt > 0:
                adv_norm[mask] = adv_norm[mask] - float(adv_norm[mask].mean())
    else:
        adv_norm = (adv_norm - float(adv_norm.mean())) / max(1e-6, float(adv_norm.std()))

    return adv_comp, ret_comp, adv_norm, ret_scalar


def allocate_obs_storage(num_steps: int, num_envs: int) -> dict[str, np.ndarray]:
    """ゼロコピー代入用の事前確保済み観測バッファ束を生成する。"""
    t, n = num_steps, num_envs
    return {
        "cond": np.zeros((t, n, COND_DIM), dtype=np.int64),
        "global_feats": np.zeros((t, n, GLOBAL_FEAT_DIM), dtype=np.float32),
        "boss_id": np.zeros((t, n), dtype=np.int64),
        "card_ids": np.zeros((t, n, MAX_CARDS), dtype=np.int64),
        "card_zones": np.zeros((t, n, MAX_CARDS), dtype=np.int64),
        "card_feats": np.zeros((t, n, MAX_CARDS, CARD_FEAT_DIM), dtype=np.float32),
        "card_mask": np.zeros((t, n, MAX_CARDS), dtype=bool),
        "relic_ids": np.zeros((t, n, MAX_RELICS), dtype=np.int64),
        "relic_feats": np.zeros((t, n, MAX_RELICS, RELIC_FEAT_DIM), dtype=np.float32),
        "relic_mask": np.zeros((t, n, MAX_RELICS), dtype=bool),
        "potion_ids": np.zeros((t, n, MAX_POTIONS), dtype=np.int64),
        "potion_feats": np.zeros((t, n, MAX_POTIONS, POTION_FEAT_DIM), dtype=np.float32),
        "potion_mask": np.zeros((t, n, MAX_POTIONS), dtype=bool),
        "monster_ids": np.zeros((t, n, MAX_MONSTERS), dtype=np.int64),
        "monster_feats": np.zeros((t, n, MAX_MONSTERS, MONSTER_FEAT_DIM), dtype=np.float32),
        "monster_mask": np.zeros((t, n, MAX_MONSTERS), dtype=bool),
        "option_feats": np.zeros((t, n, MAX_OPTIONS, OPTION_FEAT_DIM), dtype=np.float32),
        "option_mask": np.zeros((t, n, MAX_OPTIONS), dtype=bool),
        "act_verbs": np.zeros((t, n, MAX_ACTIONS), dtype=np.int64),
        "act_src_tok": np.full((t, n, MAX_ACTIONS), -1, dtype=np.int64),
        "act_dst_tok": np.full((t, n, MAX_ACTIONS), -1, dtype=np.int64),
        "act_feats": np.zeros((t, n, MAX_ACTIONS, ACT_FEAT_DIM), dtype=np.float32),
        "act_mask": np.zeros((t, n, MAX_ACTIONS), dtype=bool),
        "priv_draw_order": np.full((t, n, PRIV_DRAW_K), -1, dtype=np.int64),
    }


@torch.no_grad()
def collect_rollout(
    benv: Any,
    model: SpirePolicyNet,
    device: torch.device | str,
    num_steps: int = 128,
    curr_obs: dict[str, Any] | None = None,
    teacher_fn: Any | None = None,
    teacher_exec_prob: float = 0.0,
    combat_only_teacher_exec: bool = False,
    gamma_macro: float = 0.9995,
    lam_macro: float = 0.95,
    gamma_micro: float = 0.997,
    lam_micro: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """BatchSpireEnv を num_steps 回して軌跡・補助ターゲット・Macro/Micro GAE を構築する。"""
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    gen = rng or np.random.default_rng()

    obs = curr_obs if curr_obs is not None else benv.observe(include_privileged=True)
    num_envs = int(benv.num_envs)

    obs_buf = allocate_obs_storage(num_steps, num_envs)
    actions = np.zeros((num_steps, num_envs), dtype=np.int64)
    old_logp = np.zeros((num_steps, num_envs), dtype=np.float32)
    rewards_comp = np.zeros((num_steps, num_envs, 3), dtype=np.float32)
    dones = np.zeros((num_steps, num_envs), dtype=bool)
    in_combat = np.zeros((num_steps, num_envs), dtype=bool)
    combat_id = np.full((num_steps, num_envs), -1, dtype=np.int32)
    v_comp = np.zeros((num_steps, num_envs, 3), dtype=np.float32)
    step_floors = np.zeros((num_steps, num_envs), dtype=np.float32)

    use_teacher = teacher_fn is not None
    teacher_probs = np.zeros((num_steps, num_envs, MAX_ACTIONS), dtype=np.float32) if use_teacher else None
    has_teacher = np.zeros((num_steps, num_envs), dtype=bool) if use_teacher else None

    aux_win_target = np.zeros((num_steps, num_envs), dtype=np.float32)
    aux_win_mask = np.zeros((num_steps, num_envs), dtype=bool)
    aux_floors_target = np.zeros((num_steps, num_envs), dtype=np.float32)
    aux_floors_mask = np.zeros((num_steps, num_envs), dtype=bool)
    aux_hp_target = np.zeros((num_steps, num_envs), dtype=np.float32)
    aux_hp_mask = np.zeros((num_steps, num_envs), dtype=bool)

    # エピソード単位・戦闘単位のバックパッチ用インデックスリスト
    open_ep_steps: list[list[int]] = [[] for _ in range(num_envs)]
    open_combat_steps: list[dict[int, list[int]]] = [{} for _ in range(num_envs)]

    ep_floors: list[int] = []
    a20_floors: list[int] = []
    ep_count = 0
    win_count = 0
    a20_count = 0
    a20_wins = 0

    for t in range(num_steps):
        for k in obs_buf:
            obs_buf[k][t] = obs[k]
        in_combat[t] = obs["in_combat"]
        combat_id[t] = obs["combat_id"]
        # global_feats[5] = floorNum / 56.0
        step_floors[t] = np.round(obs["global_feats"][:, 5] * 56.0)

        for e in range(num_envs):
            open_ep_steps[e].append(t)
            if in_combat[t, e] and combat_id[t, e] >= 0:
                cid = int(combat_id[t, e])
                open_combat_steps[e].setdefault(cid, []).append(t)

        batch_t = obs_to_tensors(obs, dev, include_privileged=True)
        out = model.forward_with_critic(batch_t)
        logits_t = out["logits"]  # [N, 64]
        log_probs_t = F.log_softmax(logits_t, dim=-1)
        probs_t = torch.exp(log_probs_t)

        sampled_t = torch.multinomial(probs_t, num_samples=1).squeeze(-1)  # [N]
        act_np = sampled_t.cpu().numpy().astype(np.int64)

        if use_teacher and teacher_probs is not None and has_teacher is not None:
            t_probs_np, t_has_np = teacher_fn(benv, obs, step_idx=t)
            teacher_probs[t] = t_probs_np
            has_teacher[t] = t_has_np
            if teacher_exec_prob > 0.0:
                coins = gen.random(num_envs)
                anchor_envs = num_envs // 2
                for e in range(num_envs):
                    if not t_has_np[e]:
                        continue
                    if combat_only_teacher_exec and not bool(in_combat[t, e]):
                        continue
                    # 前半スロットは高確率アンカーとして深い階層(Act3-Act4心臓)へ到達させ、後半スロットで DAgger 回復を学ぶ
                    eff_prob = max(teacher_exec_prob, 0.92) if (teacher_exec_prob >= 0.25 and e < anchor_envs) else teacher_exec_prob
                    if coins[e] < eff_prob:
                        p_row = t_probs_np[e]
                        if float(p_row.max()) > 1e-6:
                            act_np[e] = int(np.argmax(p_row))

        chosen_t = torch.as_tensor(act_np, dtype=torch.long, device=dev)
        chosen_logp = log_probs_t.gather(1, chosen_t.unsqueeze(1)).squeeze(1)

        actions[t] = act_np
        old_logp[t] = chosen_logp.cpu().numpy()
        v_comp[t] = out["critic_v_comp"].cpu().numpy()

        step_res = benv.step(act_np.tolist(), include_privileged=True)
        rewards_comp[t] = step_res["reward_components"]
        dones[t] = step_res["done"]

        # 戦闘決着イベントから aux_hp_target をバックパッチ
        ce_ids = step_res["combat_end_ids"]
        ce_hp = step_res["combat_end_hp"]
        for k_ev in range(ce_ids.shape[0]):
            e_id = int(ce_ids[k_ev, 0])
            c_id = int(ce_ids[k_ev, 1])
            hp_r = float(ce_hp[k_ev])
            c_steps = open_combat_steps[e_id].pop(c_id, None)
            if c_steps:
                for st_i in c_steps:
                    aux_hp_target[st_i, e_id] = hp_r
                    aux_hp_mask[st_i, e_id] = True

        # エピソード終端イベントから aux_win / aux_floors をバックパッチ
        ep_won_arr = step_res["ep_won"]
        ep_fl_arr = step_res["ep_floor"]
        ep_asc_arr = step_res["ep_asc"]
        for e in range(num_envs):
            if dones[t, e]:
                won_val = float(ep_won_arr[e])
                fin_fl = int(ep_fl_arr[e])
                asc_val = int(ep_asc_arr[e])

                ep_count += 1
                if won_val >= 0.5:
                    win_count += 1
                ep_floors.append(fin_fl)
                if asc_val >= 20:
                    a20_count += 1
                    if won_val >= 0.5:
                        a20_wins += 1
                    a20_floors.append(fin_fl)

                for st_i in open_ep_steps[e]:
                    aux_win_target[st_i, e] = won_val
                    aux_win_mask[st_i, e] = True
                    rem = max(0.0, float(fin_fl) - float(step_floors[st_i, e])) / 56.0
                    aux_floors_target[st_i, e] = rem
                    aux_floors_mask[st_i, e] = True

                open_ep_steps[e].clear()
                open_combat_steps[e].clear()

        obs = step_res["obs"]

    # 最終次状態のブートストラップ 3 成分価値を計算
    boot_batch = obs_to_tensors(obs, dev, include_privileged=True)
    boot_out = model.forward_with_critic(boot_batch)
    boot_v_comp = boot_out["critic_v_comp"].cpu().numpy()

    adv_comp, ret_comp, adv_norm, ret_scalar = compute_macro_micro_gae(
        rewards_comp=rewards_comp,
        v_comp=v_comp,
        bootstrap_v_comp=boot_v_comp,
        dones=dones,
        in_combat=in_combat,
        combat_id=combat_id,
        bootstrap_in_combat=obs["in_combat"],
        bootstrap_combat_id=obs["combat_id"],
        gamma_macro=gamma_macro,
        lam_macro=lam_macro,
        gamma_micro=gamma_micro,
        lam_micro=lam_micro,
        normalize_by_domain=True,
    )

    if was_training:
        model.train()

    batch = RolloutBatch(
        num_steps=num_steps,
        num_envs=num_envs,
        obs_arrays=obs_buf,
        actions=actions,
        old_logp=old_logp,
        rewards_comp=rewards_comp,
        dones=dones,
        in_combat=in_combat,
        combat_id=combat_id,
        v_comp=v_comp,
        adv_comp=adv_comp,
        ret_comp=ret_comp,
        advantages=adv_norm,
        returns=ret_scalar,
        aux_win_target=aux_win_target,
        aux_win_mask=aux_win_mask,
        aux_floors_target=aux_floors_target,
        aux_floors_mask=aux_floors_mask,
        aux_hp_target=aux_hp_target,
        aux_hp_mask=aux_hp_mask,
        teacher_probs=teacher_probs,
        has_teacher=has_teacher,
        completed_episodes=ep_count,
        completed_wins=win_count,
        completed_a20_episodes=a20_count,
        completed_a20_wins=a20_wins,
        mean_ep_floor=float(np.mean(ep_floors)) if ep_floors else 0.0,
        mean_a20_floor=float(np.mean(a20_floors)) if a20_floors else 0.0,
    )
    return batch, obs
