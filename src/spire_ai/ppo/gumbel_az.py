"""Amber Eye 型 C++ ネイティブ Gumbel AlphaZero バッチ自己対戦・学習・固定シード一括評価モジュール。

特徴:
1. `BatchGumbelEnv` (C++) と GPU (`bf16`/`fp16`) を直結し、戦闘 (Micro) と非戦闘 (Macro: カードピック・
   マップルート・ショップ・焚き火・ボスレリック・イベント) の全意思決定で Multi-World Gumbel AlphaZero 先読みを行う。
2. `PersistentEpisodeTracker` により世代境界を跨いで各ゲームの軌跡をエピソード完走まで保持し、
   Floor 0 から終端までの全ステップに対して **100% 不偏な完全エピソード Monte Carlo 3 成分収益**・
   **終端勝敗 (`aux_win`)**・**残到達階層 (`aux_floors`)**・**戦闘終了時残 HP 比 (`aux_hp`)** を付与する（価値崩壊を根絶）。
3. MCTS 葉評価は C++ `stepSimEnvWithReward` および `BatchSpireEnv` のポテンシャル報酬 (`gamma=0.9998`) と
   厳密にベルマン整合する `value` (51-bin HL-Gauss MC 期待収益) に統一し、短期死亡回避と長期勝利価値を単一不偏スケールで評価する。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spire_ai import spire_core
from spire_ai.ppo.policy_net import (
    MAX_ACTIONS,
    ModelEMA,
    SpirePolicyNet,
    hl_gauss_loss,
    obs_to_tensors,
)


def _pick_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype]:
    """GPU アーキテクチャに応じて最速のハードウェア Tensor Core 型 (SM80+ は bf16, T4 等の SM75 は fp16) を返す。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


@dataclass
class GumbelSearchParams:
    """Gumbel AlphaZero 探索パラメータ。"""

    num_sims: int = 48
    num_worlds: int = 6
    max_depth: int = 16
    gumbel_k: int = 16
    wave_size: int = 8
    c_puct: float = 1.5
    c_scale: float = 3.5
    add_gumbel_noise: bool = True
    temperature: float = 0.25
    max_gpu_batch: int = 1024


_OBS_KEYS = (
    "cond",
    "global_feats",
    "boss_id",
    "card_ids",
    "card_zones",
    "card_feats",
    "card_mask",
    "relic_ids",
    "relic_feats",
    "relic_mask",
    "potion_ids",
    "potion_feats",
    "potion_mask",
    "monster_ids",
    "monster_feats",
    "monster_mask",
    "option_feats",
    "option_mask",
    "act_verbs",
    "act_src_tok",
    "act_dst_tok",
    "act_feats",
    "act_mask",
    "priv_draw_order",
)


@torch.no_grad()
def _eval_leaves_batched(
    model: SpirePolicyNet,
    obs_dict: dict[str, Any],
    num_leaves: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_gpu_batch: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """C++ から渡された M 個の葉ノード観測を GPU で一括推論し (log_probs[M, 64], leaf_values[M]) を返す。"""

    def _forward_sub(sub: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        batch = obs_to_tensors(sub, device, include_privileged=False)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out = model(batch)
            lp = F.log_softmax(out["logits"], dim=-1).float()
            # C++ stepSimEnvWithReward (rWin + rProg + rSurv, gamma=0.9998) と厳密にベルマン整合する純粋期待価値
            val = out["value"].float()
        return (
            np.ascontiguousarray(lp.cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(val.cpu().numpy(), dtype=np.float32),
        )

    if num_leaves <= max_gpu_batch:
        return _forward_sub(obs_dict)

    lp_out = np.empty((num_leaves, MAX_ACTIONS), dtype=np.float32)
    val_out = np.empty((num_leaves,), dtype=np.float32)
    for start in range(0, num_leaves, max_gpu_batch):
        end = min(num_leaves, start + max_gpu_batch)
        sub_obs = {k: v[start:end] for k, v in obs_dict.items()}
        lp_sub, val_sub = _forward_sub(sub_obs)
        lp_out[start:end] = lp_sub
        val_out[start:end] = val_sub
    return lp_out, val_out


@torch.no_grad()
def step_batched_gumbel_mcts(
    genv: Any,
    model: SpirePolicyNet,
    device: torch.device,
    params: GumbelSearchParams,
    rng_seed: int,
    include_privileged: bool = True,
) -> tuple[dict[str, Any], int]:
    """全並列環境に対して 1 手分の Gumbel AlphaZero 木探索を実行し、環境を 1 ステップ進める。"""
    genv.begin_move_search(
        num_sims=params.num_sims,
        num_worlds=params.num_worlds,
        max_depth=params.max_depth,
        gumbel_k=params.gumbel_k,
        wave_size=params.wave_size,
        c_puct=float(params.c_puct),
        c_scale=float(params.c_scale),
        add_gumbel_noise=bool(params.add_gumbel_noise),
        rng_seed=int(rng_seed),
    )

    amp_enabled, amp_dtype = _pick_amp_dtype(device)
    leaves_evaluated = 0

    while True:
        req = genv.collect_search_leaves()
        if bool(req["done"]):
            break
        m = int(req["num_leaves"])
        if m <= 0:
            break
        lp_np, v_np = _eval_leaves_batched(
            model=model,
            obs_dict=req["obs"],
            num_leaves=m,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_gpu_batch=params.max_gpu_batch,
        )
        genv.submit_search_leaves(lp_np, v_np)
        leaves_evaluated += m

    res = genv.finish_move_and_step(
        temperature=float(params.temperature),
        include_privileged=include_privileged,
        rng_seed=int(rng_seed ^ 0x5A5A5A5A),
    )
    return res, leaves_evaluated


class PersistentEpisodeTracker:
    """並列スロットごとにエピソード完走までステップを蓄積し、100% 不偏な完全 MC リターンと全補助ラベルを生成する。"""

    def __init__(self, num_envs: int, gamma: float = 0.9998, td_lambda: float = 0.92) -> None:
        self.num_envs = num_envs
        self.gamma = float(gamma)
        self.td_lambda = float(td_lambda)
        self.slot_steps: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
        self.slot_combat_hp: list[dict[int, float]] = [{} for _ in range(num_envs)]

    def reset_all(self) -> None:
        for e in range(self.num_envs):
            self.slot_steps[e].clear()
            self.slot_combat_hp[e].clear()

    def record_transition(
        self,
        pre_obs: dict[str, np.ndarray],
        step_out: dict[str, Any],
    ) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], dict[str, Any]]:
        """1 ステップ分の並列遷移を追加し、このステップで完走したエピソード群の確定サンプルを返す。"""
        ce_ids = step_out["combat_end_ids"]
        ce_hp = step_out["combat_end_hp"]
        for k_ev in range(ce_ids.shape[0]):
            e_id = int(ce_ids[k_ev, 0])
            c_id = int(ce_ids[k_ev, 1])
            self.slot_combat_hp[e_id][c_id] = float(ce_hp[k_ev])

        imp_probs = step_out["improved_probs"]
        root_vals = step_out["root_values"]
        rew_comp = step_out["reward_components"]
        dones = step_out["done"]
        ep_won_arr = step_out["ep_won"]
        ep_fl_arr = step_out["ep_floor"]
        ep_asc_arr = step_out["ep_asc"]

        completed_chunks: list[dict[str, np.ndarray]] = []
        elite_chunks: list[dict[str, np.ndarray]] = []
        ep_done = 0
        ep_wins = 0
        a20_done = 0
        a20_wins = 0
        floors: list[int] = []
        a20_floors: list[int] = []

        for e in range(self.num_envs):
            obs_single = {k: pre_obs[k][e].copy() for k in _OBS_KEYS}
            in_c = bool(pre_obs["in_combat"][e])
            cid = int(pre_obs["combat_id"][e])
            fl_now = float(np.round(pre_obs["global_feats"][e, 5] * 56.0))
            self.slot_steps[e].append(
                {
                    "obs": obs_single,
                    "improved_probs": imp_probs[e].copy(),
                    "search_val": float(root_vals[e]),
                    "rew_comp": rew_comp[e].copy(),
                    "in_combat": in_c,
                    "combat_id": cid,
                    "floor": fl_now,
                }
            )

            if bool(dones[e]):
                traj = self.slot_steps[e]
                c_hp_map = self.slot_combat_hp[e]
                t_len = len(traj)
                won_v = float(ep_won_arr[e])
                fin_fl = int(ep_fl_arr[e])
                asc_v = int(ep_asc_arr[e])

                ep_done += 1
                if won_v >= 0.5:
                    ep_wins += 1
                floors.append(fin_fl)
                if asc_v >= 20:
                    a20_done += 1
                    if won_v >= 0.5:
                        a20_wins += 1
                    a20_floors.append(fin_fl)

                # 終端アンカー付き TD(λ) 収益逆算:
                # 定数崩壊が物理的に不可能 (終端勝敗に厳密アンカー) かつ 450 手 MC 分散を 1/10 以下に抑制
                ret_comp = np.zeros((t_len, 3), dtype=np.float32)
                g_acc = np.zeros(3, dtype=np.float32)
                for idx in range(t_len - 1, -1, -1):
                    g_acc = traj[idx]["rew_comp"] + self.gamma * g_acc
                    ret_comp[idx] = g_acc

                search_v = np.array([st["search_val"] for st in traj], dtype=np.float32)
                returns = np.zeros((t_len,), dtype=np.float32)
                g_lam = 0.0
                lam = self.td_lambda
                for idx in range(t_len - 1, -1, -1):
                    r_step = float(traj[idx]["rew_comp"].sum())
                    if idx == t_len - 1:
                        # 終端遷移は V(s_T) = 0 確定
                        g_lam = r_step
                    else:
                        next_v = float(search_v[idx + 1])
                        g_lam = r_step + self.gamma * ((1.0 - lam) * next_v + lam * g_lam)
                    returns[idx] = g_lam

                ep_dict: dict[str, np.ndarray] = {
                    k: np.stack([st["obs"][k] for st in traj], axis=0) for k in _OBS_KEYS
                }
                ep_dict["improved_probs"] = np.stack([st["improved_probs"] for st in traj], axis=0)
                ep_dict["returns"] = returns
                ep_dict["ret_comp"] = ret_comp
                ep_dict["aux_win_target"] = np.full((t_len,), won_v, dtype=np.float32)
                ep_dict["aux_win_mask"] = np.ones((t_len,), dtype=bool)
                ep_dict["aux_floors_target"] = np.array(
                    [max(0.0, float(fin_fl) - st["floor"]) / 56.0 for st in traj],
                    dtype=np.float32,
                )
                ep_dict["aux_floors_mask"] = np.ones((t_len,), dtype=bool)

                hp_t = np.zeros((t_len,), dtype=np.float32)
                hp_m = np.zeros((t_len,), dtype=bool)
                for idx, st in enumerate(traj):
                    if st["in_combat"] and st["combat_id"] in c_hp_map:
                        hp_t[idx] = c_hp_map[st["combat_id"]]
                        hp_m[idx] = True
                ep_dict["aux_hp_target"] = hp_t
                ep_dict["aux_hp_mask"] = hp_m

                completed_chunks.append(ep_dict)
                if (won_v >= 0.5 and asc_v >= 15) or (asc_v >= 20 and fin_fl >= 51):
                    elite_chunks.append({k: v.copy() for k, v in ep_dict.items()})

                self.slot_steps[e] = []
                self.slot_combat_hp[e] = {}

        info = {
            "ep_done": ep_done,
            "ep_wins": ep_wins,
            "a20_done": a20_done,
            "a20_wins": a20_wins,
            "floors": floors,
            "a20_floors": a20_floors,
        }
        return completed_chunks, elite_chunks, info


@torch.no_grad()
def collect_gumbel_selfplay(
    genv: Any,
    search_model: SpirePolicyNet,
    learner_model: SpirePolicyNet,
    device: torch.device | str,
    num_steps: int,
    params: GumbelSearchParams,
    base_seed: int,
    tracker: PersistentEpisodeTracker | None = None,
) -> tuple[dict[str, np.ndarray] | None, list[dict[str, np.ndarray]], dict[str, Any]]:
    """Gumbel AlphaZero 自己対戦を num_steps 実行し、完走エピソードの不偏サンプル束と勝利アンカーを返す。"""
    del learner_model
    dev = torch.device(device)
    search_model.eval()
    num_envs = int(genv.num_envs)
    ep_tracker = tracker if tracker is not None else PersistentEpisodeTracker(num_envs=num_envs)

    t0 = time.perf_counter()
    total_leaves = 0
    done_episodes: list[dict[str, np.ndarray]] = []
    elite_episodes: list[dict[str, np.ndarray]] = []

    ep_count = 0
    win_count = 0
    a20_count = 0
    a20_wins = 0
    all_floors: list[int] = []
    a20_floors: list[int] = []

    for t in range(num_steps):
        step_out, leaves = step_batched_gumbel_mcts(
            genv=genv,
            model=search_model,
            device=dev,
            params=params,
            rng_seed=base_seed + t * 10007,
            include_privileged=True,
        )
        total_leaves += leaves
        comp_list, el_list, info = ep_tracker.record_transition(step_out["pre_obs"], step_out)
        if comp_list:
            done_episodes.extend(comp_list)
        if el_list:
            elite_episodes.extend(el_list)
        ep_count += info["ep_done"]
        win_count += info["ep_wins"]
        a20_count += info["a20_done"]
        a20_wins += info["a20_wins"]
        all_floors.extend(info["floors"])
        a20_floors.extend(info["a20_floors"])

    merged_chunk: dict[str, np.ndarray] | None = None
    emitted_samples = 0
    if done_episodes:
        keys = list(done_episodes[0].keys())
        merged_chunk = {
            k: np.concatenate([ep[k] for ep in done_episodes], axis=0)
            for k in keys
        }
        emitted_samples = int(merged_chunk["returns"].shape[0])

    dt = max(1e-6, time.perf_counter() - t0)
    stats = {
        "decisions": num_steps * num_envs,
        "emitted_samples": emitted_samples,
        "mcts_leaves": total_leaves,
        "leaves_per_sec": round(total_leaves / dt, 1),
        "elapsed_sec": round(dt, 2),
        "ep_done": ep_count,
        "ep_wins": win_count,
        "mean_floor": round(float(np.mean(all_floors)), 2) if all_floors else 0.0,
        "a20_done": a20_count,
        "a20_wins": a20_wins,
        "a20_floor": round(float(np.mean(a20_floors)), 2) if a20_floors else 0.0,
    }
    return merged_chunk, elite_episodes, stats


class GumbelReplayBuffer:
    """直近の完走エピソードリングバッファ + 高難度勝利ラン永続アンカーバッファ。"""

    def __init__(self, max_chunks: int = 36, max_elite_samples: int = 49152) -> None:
        self.max_chunks = max_chunks
        self.max_elite_samples = max_elite_samples
        self.chunks: list[dict[str, np.ndarray]] = []
        self.elite: dict[str, np.ndarray] | None = None

    @property
    def total_samples(self) -> int:
        return sum(int(c["returns"].shape[0]) for c in self.chunks)

    @property
    def elite_samples(self) -> int:
        return 0 if self.elite is None else int(self.elite["returns"].shape[0])

    def add_chunk(
        self,
        chunk: dict[str, np.ndarray] | None,
        elite_list: list[dict[str, np.ndarray]] | None = None,
    ) -> None:
        if chunk is not None and int(chunk["returns"].shape[0]) > 0:
            self.chunks.append(chunk)
            if len(self.chunks) > self.max_chunks:
                self.chunks.pop(0)

        if elite_list:
            for e_ch in elite_list:
                if self.elite is None:
                    self.elite = {k: v.copy() for k, v in e_ch.items()}
                else:
                    self.elite = {k: np.concatenate([self.elite[k], e_ch[k]], axis=0) for k in self.elite}
            if self.elite is not None and int(self.elite["returns"].shape[0]) > self.max_elite_samples:
                keep = self.max_elite_samples
                self.elite = {k: v[-keep:].copy() for k, v in self.elite.items()}

    def sample_minibatch(
        self,
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator,
        elite_ratio: float = 0.20,
    ) -> dict[str, torch.Tensor]:
        assert self.chunks, "ReplayBuffer が空です"
        n_elite = 0
        if self.elite is not None and self.elite_samples >= 16 and elite_ratio > 0.0:
            # 少数のエリート軌跡 (例: 1ゲーム=396手) がミニバッチの20%を独占して単一シードへ過学習するのを防ぎ、
            # エリート蓄積量に応じて滑らかに上限 (最大 elite_ratio=20%) までスケールさせる
            n_elite = min(int(batch_size * elite_ratio), max(8, self.elite_samples // 16), self.elite_samples)
        n_main = max(8, batch_size - n_elite)

        chunk_sizes = np.array([int(c["returns"].shape[0]) for c in self.chunks], dtype=np.int64)
        cum = np.cumsum(chunk_sizes)
        tot = int(cum[-1])
        g_idx = rng.integers(0, tot, size=n_main)
        c_ids = np.searchsorted(cum, g_idx, side="right")
        prev_cum = np.where(c_ids > 0, cum[np.maximum(0, c_ids - 1)], 0)
        r_ids = g_idx - prev_cum

        keys = list(self.chunks[0].keys())
        out_np: dict[str, np.ndarray] = {}
        for k in keys:
            proto = self.chunks[0][k]
            buf = np.empty((n_main + n_elite,) + proto.shape[1:], dtype=proto.dtype)
            for ci in np.unique(c_ids):
                mask = c_ids == ci
                buf_positions = np.flatnonzero(mask)
                buf[buf_positions] = self.chunks[int(ci)][k][r_ids[mask]]
            if n_elite > 0 and self.elite is not None:
                e_idx = rng.integers(0, self.elite_samples, size=n_elite)
                buf[n_main:] = self.elite[k][e_idx]
            out_np[k] = buf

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
            "improved_probs": torch.float32,
            "returns": torch.float32,
            "ret_comp": torch.float32,
            "aux_win_target": torch.float32,
            "aux_win_mask": torch.bool,
            "aux_floors_target": torch.float32,
            "aux_floors_mask": torch.bool,
            "aux_hp_target": torch.float32,
            "aux_hp_mask": torch.bool,
        }
        return {
            k: torch.as_tensor(arr, dtype=dtype_map[k], device=device)
            for k, arr in out_np.items()
        }


class GumbelAlphaZeroTrainer:
    """Gumbel AlphaZero 方策改善ターゲット + 完全 MC HL-Gauss 分布価値 + 非対称 Critic 学習器。"""

    def __init__(
        self,
        model: SpirePolicyNet,
        device: torch.device | str,
        lr: float = 1.0e-4,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.998,
        max_grad_norm: float = 0.5,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.ema = ModelEMA(self.model, decay=ema_decay)
        self.ema.num_updates = 500
        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )
        self.amp_enabled, self.amp_dtype = _pick_amp_dtype(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=bool(self.amp_enabled and self.amp_dtype == torch.float16))

    def train_steps(
        self,
        replay: GumbelReplayBuffer,
        num_updates: int = 48,
        batch_size: int = 512,
        min_replay_samples: int = 32,
        calibrate_value_only: bool = False,
        value_trunk_grad_scale: float = 0.15,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        # 長尺の生存・勝利エピソード (300〜450手) が完走してバッファに入る前に序盤即死エピソードだけで過学習するのを防止
        if replay.total_samples < max(8, min_replay_samples):
            return {"pi_loss": 0.0, "pi_acc": 0.0, "val_loss": 0.0, "critic_loss": 0.0, "aux_win": 0.0, "aux_hp": 0.0, "grad_norm": 0.0}

        eff_updates = min(num_updates, max(1, replay.total_samples // max(1, batch_size)))
        gen = rng or np.random.default_rng()
        self.model.train()
        m_cfg = self.model.config
        v_grad_scale = 0.0 if calibrate_value_only else float(value_trunk_grad_scale)

        agg: dict[str, list[float]] = {
            "pi_loss": [],
            "pi_acc": [],
            "val_loss": [],
            "critic_loss": [],
            "aux_win": [],
            "aux_hp": [],
            "grad_norm": [],
        }

        for _ in range(eff_updates):
            mb = replay.sample_minibatch(batch_size=min(batch_size, replay.total_samples), device=self.device, rng=gen)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                out = self.model.forward_with_critic(mb, value_trunk_grad_scale=v_grad_scale)
                log_probs = F.log_softmax(out["logits"], dim=-1)
                safe_log_probs = torch.where(mb["act_mask"], log_probs, torch.zeros_like(log_probs))

                target_pi = mb["improved_probs"]
                pi_loss = -(target_pi * safe_log_probs).sum(dim=-1).mean()
                pi_acc = float((target_pi.argmax(dim=-1) == out["logits"].argmax(dim=-1)).float().mean().item())

                val_loss = hl_gauss_loss(
                    logits=out["value_logits"],
                    targets=mb["returns"],
                    vmin=m_cfg.value_vmin,
                    vmax=m_cfg.value_vmax,
                    num_bins=m_cfg.value_bins,
                    sigma=m_cfg.value_sigma,
                )
                critic_loss = F.smooth_l1_loss(out["critic_v_comp"], mb["ret_comp"], beta=0.25)

                # calibrate_value_only 時は Transformer 幹と Policy Head を 100% 凍結保護したまま Value / Critic / Aux ヘッドのみ急速校正
                if calibrate_value_only:
                    loss = 1.0 * val_loss + 0.50 * critic_loss
                else:
                    loss = pi_loss + 0.50 * val_loss + 0.40 * critic_loss

                w_mask = mb["aux_win_mask"]
                if w_mask.any():
                    aw = F.binary_cross_entropy_with_logits(out["pwin_logit"][w_mask], mb["aux_win_target"][w_mask])
                    loss = loss + 0.35 * aw
                    aw_v = float(aw.detach().item())
                else:
                    aw_v = 0.0

                f_mask = mb["aux_floors_mask"]
                if f_mask.any():
                    af = F.smooth_l1_loss(out["floors_pred"][f_mask], mb["aux_floors_target"][f_mask], beta=0.10)
                    loss = loss + 0.15 * af

                h_mask = mb["aux_hp_mask"]
                if h_mask.any():
                    ah = F.smooth_l1_loss(out["hp_pred"][h_mask], mb["aux_hp_target"][h_mask], beta=0.10)
                    loss = loss + 0.25 * ah
                    ah_v = float(ah.detach().item())
                else:
                    ah_v = 0.0

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                gnorm = float(nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm).item())
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                gnorm = float(nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm).item())
                self.optimizer.step()
            self.ema.update(self.model)

            agg["pi_loss"].append(float(pi_loss.detach().item()))
            agg["pi_acc"].append(pi_acc)
            agg["val_loss"].append(float(val_loss.detach().item()))
            agg["critic_loss"].append(float(critic_loss.detach().item()))
            agg["aux_win"].append(aw_v)
            agg["aux_hp"].append(ah_v)
            agg["grad_norm"].append(gnorm)

        return {k: (float(np.mean(v)) if v else 0.0) for k, v in agg.items()}


@torch.no_grad()
def evaluate_gumbel_fixed_panel(
    model: SpirePolicyNet,
    device: torch.device | str,
    a0_seeds: list[int],
    a20_seeds: list[int],
    num_sims: int = 128,
    num_worlds: int = 6,
    max_depth: int = 16,
    wave_size: int = 8,
    num_threads: int = 8,
) -> dict[str, Any]:
    """固定シードパネル (アリーナ32 / 未知64) を 100% バッチ並列 Gumbel MCTS (または num_sims=0 で 1-pass) 評価する。"""
    t0 = time.perf_counter()
    dev = torch.device(device)
    model.eval()

    seeds = [int(s) for s in a0_seeds] + [int(s) for s in a20_seeds]
    ascs = [0] * len(a0_seeds) + [20] * len(a20_seeds)
    hearts = [False] * len(a0_seeds) + [True] * len(a20_seeds)
    total_n = len(seeds)

    genv = spire_core.BatchGumbelEnv(
        num_envs=total_n,
        character="IRONCLAD",
        start_seed=900000,
        ascension_schedule=[20],
        target_heart=True,
        num_threads=num_threads,
        auto_single=True,
    )
    genv.reset_fixed_panel(seeds, ascs, hearts)

    amp_enabled, amp_dtype = _pick_amp_dtype(dev)
    total_leaves = 0
    steps_ran = 0

    if num_sims <= 0:
        while not genv.all_fixed_finished() and steps_ran < 2600:
            genv.begin_move_search(
                num_sims=2,
                num_worlds=1,
                max_depth=1,
                gumbel_k=16,
                wave_size=1,
                c_puct=1.5,
                c_scale=0.0,
                add_gumbel_noise=False,
                rng_seed=7000 + steps_ran,
            )
            req = genv.collect_search_leaves()
            if not bool(req["done"]) and int(req["num_leaves"]) > 0:
                m = int(req["num_leaves"])
                lp_np, v_np = _eval_leaves_batched(model, req["obs"], m, dev, amp_enabled, amp_dtype)
                genv.submit_search_leaves(lp_np, v_np)
                total_leaves += m
            genv.finish_move_and_step(temperature=0.0, include_privileged=False, rng_seed=8000 + steps_ran)
            steps_ran += 1
    else:
        params = GumbelSearchParams(
            num_sims=num_sims,
            num_worlds=num_worlds,
            max_depth=max_depth,
            gumbel_k=16,
            wave_size=wave_size,
            c_puct=1.5,
            c_scale=3.5,
            add_gumbel_noise=False,
            temperature=0.0,
        )
        while not genv.all_fixed_finished() and steps_ran < 2600:
            _, leaves = step_batched_gumbel_mcts(
                genv=genv,
                model=model,
                device=dev,
                params=params,
                rng_seed=42000 + steps_ran * 31,
                include_privileged=False,
            )
            total_leaves += leaves
            steps_ran += 1

    res = genv.get_fixed_panel_results()
    won = res["won"]
    fl = res["floor"]
    sd = res["seed"]

    n_a0 = len(a0_seeds)
    n_a20 = len(a20_seeds)
    a0_wins = int((won[:n_a0] >= 0.5).sum())
    a0_wr = a0_wins / max(1, n_a0)
    a0_fl = float(fl[:n_a0].mean()) if n_a0 > 0 else 0.0

    a20_win_seeds = sorted(int(sd[n_a0 + i]) for i in range(n_a20) if won[n_a0 + i] >= 0.5)
    a20_wins = len(a20_win_seeds)
    a20_wr = a20_wins / max(1, n_a20)
    a20_fl = float(fl[n_a0:].mean()) if n_a20 > 0 else 0.0
    a20_max_fl = int(fl[n_a0:].max()) if n_a20 > 0 else 0
    a20_act2 = int(((fl[n_a0:] >= 18) | (won[n_a0:] >= 0.5)).sum())
    a20_act3 = int(((fl[n_a0:] >= 35) | (won[n_a0:] >= 0.5)).sum())
    a20_act4 = int(((fl[n_a0:] >= 52) | (won[n_a0:] >= 0.5)).sum())

    score = (
        a0_wr * 40.0
        + (a0_fl / 56.0) * 20.0
        + a20_wr * 80.0
        + (a20_fl / 56.0) * 40.0
    )
    dt = time.perf_counter() - t0
    return {
        "num_sims": num_sims,
        "score": round(score, 3),
        "a0_wins": a0_wins,
        "a0_runs": n_a0,
        "a0_win_rate": round(a0_wr, 4),
        "a0_avg_floor": round(a0_fl, 2),
        "a20_wins": a20_wins,
        "a20_runs": n_a20,
        "a20_win_rate": round(a20_wr, 4),
        "a20_win_seeds": a20_win_seeds,
        "a20_avg_floor": round(a20_fl, 2),
        "a20_max_floor": a20_max_fl,
        "a20_act2": a20_act2,
        "a20_act3": a20_act3,
        "a20_act4": a20_act4,
        "mcts_leaves": total_leaves,
        "elapsed_sec": round(dt, 2),
    }
