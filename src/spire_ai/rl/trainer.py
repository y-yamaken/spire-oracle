"""リプレイバッファからの正則化強化・Early Stopping 付き学習器。

Phase 2 で確認した小データ時の過学習を抑えるため、以下を組み込んでいる：
- ラン単位の Train/Val 分割（データリーク防止）
- Label Smoothing（勝敗ラベルの過信抑制）
- 強めの Dropout / Weight Decay / 低学習率 Cosine Schedule
- Early Stopping（Val Loss が改善しなくなったら終了して GPU 稼働を節約）
- GpuLoadGuard（RTX 5090 での張り付き・発熱防止、クラウド GPU では無効化可）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from spire_ai.nn.gpu_guard import GpuLoadGuard
from spire_ai.nn.inference import _load_models_and_meta_from_spec, save_checkpoint
from spire_ai.nn.model import OracleModelConfig, SpireOracleNet


BASE_INPUT_KEYS = (
    "global_feats",
    "card_ids",
    "card_zones",
    "card_feats",
    "card_mask",
    "relic_ids",
    "relic_feats",
    "relic_mask",
    "monster_ids",
    "monster_feats",
    "monster_mask",
)
V3_INPUT_KEYS = (
    "boss_id",
    "potion_ids",
    "potion_feats",
    "potion_mask",
)
INPUT_KEYS = BASE_INPUT_KEYS
TARGET_KEYS = ("target_win", "target_floor", "target_battle_hp", "battle_mask")


def _active_input_keys(arrays_or_tensors: dict[str, Any]) -> tuple[str, ...]:
    if all(k in arrays_or_tensors for k in V3_INPUT_KEYS):
        return BASE_INPUT_KEYS + V3_INPUT_KEYS
    return BASE_INPUT_KEYS


@dataclass(frozen=True)
class TrainConfig:
    """学習ハイパーパラメータと安全制御設定。"""

    epochs: int = 20
    batch_size: int = 512
    lr: float = 5e-4
    weight_decay: float = 1.5e-2
    dropout: float = 0.20
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    token_mask_prob: float = 0.10
    max_samples_per_run_per_epoch: int = 28
    battle_aux_weight: float = 0.65
    label_smoothing: float = 0.03
    ranking_weight: float = 0.40
    distill_weight: float = 0.0
    advantage_weighting: bool = False
    patience: int = 5
    val_ratio: float = 0.15
    duty_cycle: float = 0.55
    use_gpu_guard: bool = True
    device: str = "auto"
    seed: int = 42


def _build_epoch_sample_indices(
    run_ids: np.ndarray,
    global_feats: np.ndarray,
    battle_mask: np.ndarray,
    max_per_run: int,
    battle_aux_weight: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """ラン単位の重複暗記と REWARDS/BATTLE 偏重を防ぐため、各ランから画面逆頻度重み付きでサブサンプリングする。"""
    n = len(run_ids)
    if max_per_run <= 0 or n <= max_per_run:
        perm = rng.permutation(n)
        return perm

    screen_ids = np.clip(np.round(global_feats[:, 8] * 12.0).astype(np.int32), 0, 11)
    counts = np.bincount(screen_ids, minlength=12).astype(np.float64)
    inv_freq = 1.0 / np.sqrt(np.maximum(counts, 40.0))
    sample_w = inv_freq[screen_ids]
    is_battle = battle_mask > 0.5
    sample_w = np.where(is_battle, sample_w * max(0.05, battle_aux_weight), sample_w)

    # ラン ID ごとにソートして高速グループ分割し、Gumbel-Top-K トリックで一括重み付き非復元抽出
    order = np.argsort(run_ids, kind="mergesort")
    sorted_rids = run_ids[order]
    split_pts = np.nonzero(sorted_rids[1:] != sorted_rids[:-1])[0] + 1
    groups = np.split(order, split_pts)

    u = np.clip(rng.random(n), 1e-9, 1.0 - 1e-9)
    # Efraimidis-Spirakis 重み付き非復元サンプリングキー: u^(1/w) <=> log(u) / w
    keys = np.log(u) / np.maximum(sample_w, 1e-8)

    picked: list[np.ndarray] = []
    for grp in groups:
        if len(grp) <= max_per_run:
            picked.append(grp)
        else:
            gk = keys[grp]
            top_local = np.argpartition(gk, -max_per_run)[-max_per_run:]
            picked.append(grp[top_local])

    merged_idx = np.concatenate(picked, axis=0)
    rng.shuffle(merged_idx)
    return merged_idx


def _apply_token_mask_dropout(
    inputs: dict[str, torch.Tensor],
    prob: float,
) -> dict[str, torch.Tensor]:
    """訓練時にカード・レリックトークンの一部をランダムマスクし、個別ランのデッキ指紋丸暗記を防ぐ。"""
    if prob <= 0.0:
        return inputs
    out = dict(inputs)
    if "card_mask" in out:
        cm = out["card_mask"]
        keep = torch.rand_like(cm, dtype=torch.float32) >= prob
        out["card_mask"] = cm & keep
    if "relic_mask" in out:
        rm = out["relic_mask"]
        keep_r = torch.rand_like(rm, dtype=torch.float32) >= (prob * 0.75)
        out["relic_mask"] = rm & keep_r
    return out


class _TensorDictDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray) -> None:
        in_keys = _active_input_keys(arrays)
        self.data = {
            k: torch.from_numpy(np.ascontiguousarray(arrays[k][indices]))
            for k in in_keys + TARGET_KEYS
        }
        self.length = len(indices)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.data.items()}


def _compute_conditional_ranking_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    max_pairs_n: int = 256,
) -> tuple[torch.Tensor, int, int]:
    """同一アセンション・近傍現在フロア・同フェーズのサンプル間で、実測生存・勝利優劣の順位を直接学習する。

    Afterstate 推論時に実際に用いる統合価値 (0.65 * win_prob + 0.35 * floor_progress) に対し、
    「同じ進行度・難易度において、この先より遠くまで到達・勝利した状態の方を高く評価せよ」という
    条件付きマージンランキング損失とペア正答数を返す。
    """
    g = batch["global_feats"]
    n = min(int(g.size(0)), max_pairs_n)
    if n < 4:
        return out["win_prob"].new_zeros(()), 0, 0

    cur_fl = g[:n, 5]     # 現在フロア / 56.0
    asc = g[:n, 6]        # アセンション / 20.0
    in_b = g[:n, 7]       # 戦闘フラグ (0 or 1)
    is_b_mask = (in_b > 0.5)

    # 非戦闘サンプル間はマクロ統合価値 (0.65*win + 0.35*floor)、
    # 戦闘ターン境界サンプル間はホライゾン葉統合価値 (0.45*battle_hp + 0.35*win + 0.20*floor) の優劣順位を学習する
    macro_true = batch["target_win"][:n] * 0.65 + batch["target_floor"][:n] * 0.35
    macro_pred = out["win_prob"][:n] * 0.65 + out["floor_progress"][:n] * 0.35
    combat_true = (
        batch["target_battle_hp"][:n] * 0.45
        + batch["target_win"][:n] * 0.35
        + batch["target_floor"][:n] * 0.20
    )
    combat_pred = (
        out["battle_hp_ratio"][:n] * 0.45
        + out["win_prob"][:n] * 0.35
        + out["floor_progress"][:n] * 0.20
    )
    true_score = torch.where(is_b_mask, combat_true, macro_true)
    pred_score = torch.where(is_b_mask, combat_pred, macro_pred)

    same_cond = (
        ((asc.unsqueeze(1) - asc.unsqueeze(0)).abs() < 0.03)
        & ((cur_fl.unsqueeze(1) - cur_fl.unsqueeze(0)).abs() <= (5.0 / 56.0))
        & ((in_b.unsqueeze(1) - in_b.unsqueeze(0)).abs() < 0.5)
    )
    diff_true = true_score.unsqueeze(1) - true_score.unsqueeze(0)
    # 明確な優劣（勝利差、または同条件で最終到達階が約 9〜10F 以上開いたペア）のみ抽出
    valid = same_cond & (diff_true >= 0.055)
    pair_count = int(valid.sum().item())
    if pair_count == 0:
        return out["win_prob"].new_zeros(()), 0, 0

    diff_pred = pred_score.unsqueeze(1) - pred_score.unsqueeze(0)
    margins = (diff_true * 0.35).clamp(min=0.02, max=0.14)
    losses = F.relu(margins - diff_pred)[valid]
    correct = int((diff_pred[valid] > 0.0).sum().item())
    return losses.mean(), correct, pair_count


def _compute_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    label_smoothing: float = 0.0,
    ranking_weight: float = 0.0,
    advantage_weighting: bool = False,
) -> torch.Tensor:
    raw_win = batch["target_win"]
    target_win = raw_win
    if label_smoothing > 0.0:
        target_win = raw_win * (1.0 - 2.0 * label_smoothing) + label_smoothing

    if advantage_weighting:
        # 現在フロアからの生存伸長量と勝利実績に応じて高価値軌跡の勾配比重を高める（平均重み=1.0に正規化）
        cur_fl = batch["global_feats"][:, 5]
        survival_gain = (batch["target_floor"] - cur_fl).clamp(min=0.0, max=1.0)
        weights = 0.70 + 0.80 * raw_win + 0.50 * survival_gain
        weights = weights / weights.mean().clamp(min=1e-4)
        win_loss = (
            F.binary_cross_entropy_with_logits(out["win_logit"], target_win, reduction="none") * weights
        ).mean()
        floor_loss = (
            F.smooth_l1_loss(out["floor_progress"], batch["target_floor"], reduction="none") * weights
        ).mean()
    else:
        win_loss = F.binary_cross_entropy_with_logits(out["win_logit"], target_win)
        floor_loss = F.smooth_l1_loss(out["floor_progress"], batch["target_floor"])

    bmask = batch["battle_mask"]
    b_denom = bmask.sum().clamp(min=1.0)
    battle_loss = (
        F.smooth_l1_loss(out["battle_hp_ratio"], batch["target_battle_hp"], reduction="none") * bmask
    ).sum() / b_denom

    total = win_loss + 2.5 * floor_loss + 1.5 * battle_loss
    if ranking_weight > 0.0:
        rank_loss, _, _ = _compute_conditional_ranking_loss(out, batch)
        total = total + ranking_weight * rank_loss
    return total


@torch.inference_mode()
def _eval_loader(
    model: SpireOracleNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    total_n = 0
    win_correct = 0
    floor_err = 0.0
    battle_err = 0.0
    battle_n = 0.0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        in_keys = _active_input_keys(batch)
        inputs = {k: batch[k] for k in in_keys}
        out = model(**inputs)
        loss = _compute_losses(out, batch, label_smoothing=0.0)

        bsz = batch["target_win"].size(0)
        loss_sum += float(loss.item()) * bsz
        total_n += bsz
        win_correct += int(((out["win_prob"] >= 0.5) == (batch["target_win"] >= 0.5)).sum().item())
        floor_err += float((out["floor_progress"] - batch["target_floor"]).abs().sum().item()) * 56.0
        bmask = batch["battle_mask"]
        battle_err += float(((out["battle_hp_ratio"] - batch["target_battle_hp"]).abs() * bmask).sum().item())
        battle_n += float(bmask.sum().item())

    return {
        "val_loss": loss_sum / max(1, total_n),
        "val_win_acc": win_correct / max(1, total_n),
        "val_floor_mae": floor_err / max(1, total_n),
        "val_battle_hp_mae": battle_err / max(1.0, battle_n),
    }


@torch.inference_mode()
def _eval_gpu_tensors(
    model: SpireOracleNet,
    tensors: dict[str, torch.Tensor],
    batch_size: int,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    n_total = int(tensors["target_win"].size(0))
    loss_sum = 0.0
    win_correct = 0
    floor_err = 0.0
    battle_err = 0.0
    battle_n = 0.0

    in_keys = _active_input_keys(tensors)
    rank_correct = 0
    rank_pairs = 0
    # ラン単位で連続並んだ検証テンソルでもラン横断の同条件ペア順位正答率を正確に計測できるよう固定順置換を作る
    gen = torch.Generator(device="cpu")
    gen.manual_seed(12345)
    val_perm = torch.randperm(n_total, generator=gen).to(tensors["target_win"].device)
    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        idx_sl = val_perm[start:end]
        batch = {k: v.index_select(0, idx_sl) for k, v in tensors.items()}
        inputs = {k: batch[k] for k in in_keys}
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            out = model(**inputs)
            loss = _compute_losses(out, batch, label_smoothing=0.0)
            _, r_corr, r_cnt = _compute_conditional_ranking_loss(out, batch)

        bsz = end - start
        loss_sum += float(loss.item()) * bsz
        win_correct += int(((out["win_prob"] >= 0.5) == (batch["target_win"] >= 0.5)).sum().item())
        floor_err += float((out["floor_progress"] - batch["target_floor"]).abs().sum().item()) * 56.0
        bmask = batch["battle_mask"]
        battle_err += float(((out["battle_hp_ratio"] - batch["target_battle_hp"]).abs() * bmask).sum().item())
        battle_n += float(bmask.sum().item())
        rank_correct += r_corr
        rank_pairs += r_cnt

    return {
        "val_loss": loss_sum / max(1, n_total),
        "val_win_acc": win_correct / max(1, n_total),
        "val_floor_mae": floor_err / max(1, n_total),
        "val_battle_hp_mae": battle_err / max(1.0, battle_n),
        "val_rank_acc": (rank_correct / rank_pairs) if rank_pairs > 0 else 0.0,
    }


@torch.inference_mode()
def _precompute_teacher_soft_targets(
    teacher_spec: str | Path,
    train_tensors: dict[str, torch.Tensor],
    in_keys: tuple[str, ...],
    device: torch.device,
    use_amp: bool,
    distill_weight: float,
) -> None:
    """マルチ教師アンサンブルで訓練テンソルを一括事前推論し、低分散ソフトターゲットをブレンドする。

    1回だけ一括推論した直後に教師モデル群を解放するため、エポック中の追加推論コスト・VRAM圧迫はゼロになる。
    """
    beta = max(0.0, min(1.0, float(distill_weight)))
    if beta <= 0.0:
        return
    t_models, t_weights, _, pool_mode = _load_models_and_meta_from_spec(teacher_spec, device)
    n_total = int(train_tensors["target_win"].size(0))
    use_logit_pool = (pool_mode == "logit") and (len(t_models) > 1)
    bs = 1024

    t_win = torch.empty_like(train_tensors["target_win"])
    t_fl = torch.empty_like(train_tensors["target_floor"])
    t_bhp = torch.empty_like(train_tensors["target_battle_hp"])

    for start in range(0, n_total, bs):
        end = min(n_total, start + bs)
        inp = {k: train_tensors[k][start:end] for k in in_keys}
        w_acc = torch.zeros(end - start, device=device, dtype=torch.float32)
        fl_acc = torch.zeros(end - start, device=device, dtype=torch.float32)
        bhp_acc = torch.zeros(end - start, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            for m, w in zip(t_models, t_weights):
                out = m(**inp)
                if use_logit_pool:
                    w_acc = w_acc + out["win_logit"].float() * float(w)
                else:
                    w_acc = w_acc + out["win_prob"].float() * float(w)
                fl_acc = fl_acc + out["floor_progress"].float() * float(w)
                bhp_acc = bhp_acc + out["battle_hp_ratio"].float() * float(w)
        if use_logit_pool:
            w_acc = torch.sigmoid(w_acc.clamp(-30.0, 30.0))
        t_win[start:end] = w_acc.clamp(0.0, 1.0)
        t_fl[start:end] = fl_acc.clamp(0.0, 1.0)
        t_bhp[start:end] = bhp_acc.clamp(0.0, 1.0)

    train_tensors["target_win"] = (1.0 - beta) * train_tensors["target_win"] + beta * t_win
    train_tensors["target_floor"] = (1.0 - beta) * train_tensors["target_floor"] + beta * t_fl
    train_tensors["target_battle_hp"] = (1.0 - beta) * train_tensors["target_battle_hp"] + beta * t_bhp
    del t_models


def train_from_buffer(
    arrays: dict[str, np.ndarray],
    out_checkpoint: str | Path,
    cfg: TrainConfig | None = None,
    warm_start_path: str | Path | None = None,
    distill_teacher_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """結合済みリプレイバッファ配列からモデルを学習し、最良重みを保存してメトリクスを返す。"""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    run_ids = arrays["run_id"]
    unique_runs = np.unique(run_ids)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(unique_runs)

    n_val_runs = max(1, int(len(unique_runs) * cfg.val_ratio))
    val_run_set = unique_runs[:n_val_runs]
    val_mask = np.isin(run_ids, val_run_set)
    train_idx = np.nonzero(~val_mask)[0]
    val_idx = np.nonzero(val_mask)[0]

    in_keys = _active_input_keys(arrays)
    arch_version = 3 if len(in_keys) > len(BASE_INPUT_KEYS) else 2

    # 学習・検証テンソルを丸ごとデバイス（VRAM）に常駐させ、毎ステップの CPU->GPU 転送オーバーヘッドを排除
    train_tensors = {
        k: torch.from_numpy(np.ascontiguousarray(arrays[k][train_idx])).to(device, non_blocking=True)
        for k in in_keys + TARGET_KEYS
    }
    val_tensors = {
        k: torch.from_numpy(np.ascontiguousarray(arrays[k][val_idx])).to(device, non_blocking=True)
        for k in in_keys + TARGET_KEYS
    }
    n_train = len(train_idx)
    n_val = len(val_idx)

    model_cfg = OracleModelConfig(
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        arch_version=arch_version,
    )
    model = SpireOracleNet(model_cfg).to(device)
    if warm_start_path is not None and Path(warm_start_path).exists():
        ckpt = torch.load(Path(warm_start_path), map_location=device, weights_only=False)
        ckpt_cfg = OracleModelConfig.from_dict(ckpt.get("model_config", {}))
        if (
            ckpt_cfg.arch_version == arch_version
            and ckpt_cfg.d_model == model_cfg.d_model
            and ckpt_cfg.num_layers == model_cfg.num_layers
            and ckpt_cfg.nhead == model_cfg.nhead
            and ckpt_cfg.dim_feedforward == model_cfg.dim_feedforward
        ):
            model.load_state_dict(ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if distill_teacher_path is not None and cfg.distill_weight > 0.0:
        t_spec = str(distill_teacher_path).strip()
        if t_spec and (";" in t_spec or "," in t_spec or Path(t_spec).exists()):
            _precompute_teacher_soft_targets(
                teacher_spec=t_spec,
                train_tensors=train_tensors,
                in_keys=in_keys,
                device=device,
                use_amp=use_amp,
                distill_weight=cfg.distill_weight,
            )
            if verbose:
                print(f"    [Distill] Precomputed teacher soft targets (weight={cfg.distill_weight:.2f})")
    guard = GpuLoadGuard(
        duty_cycle=cfg.duty_cycle,
        check_interval_steps=80,
        enabled=(cfg.use_gpu_guard and device.type == "cuda"),
    )

    best_val_loss = float("inf")
    best_metrics: dict[str, Any] = {}
    stale_epochs = 0
    t0 = time.perf_counter()

    train_run_ids_np = np.ascontiguousarray(arrays["run_id"][train_idx])
    train_g_np = np.ascontiguousarray(arrays["global_feats"][train_idx])
    train_bm_np = np.ascontiguousarray(arrays["battle_mask"][train_idx])

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        epoch_np_idx = _build_epoch_sample_indices(
            run_ids=train_run_ids_np,
            global_feats=train_g_np,
            battle_mask=train_bm_np,
            max_per_run=cfg.max_samples_per_run_per_epoch,
            battle_aux_weight=cfg.battle_aux_weight,
            rng=rng,
        )
        perm = torch.from_numpy(epoch_np_idx).to(device=device, dtype=torch.long)
        n_epoch_samples = int(perm.size(0))

        for start in range(0, n_epoch_samples, cfg.batch_size):
            guard.begin_step()
            idx_slice = perm[start : start + cfg.batch_size]
            batch = {k: v.index_select(0, idx_slice) for k, v in train_tensors.items()}
            inputs = _apply_token_mask_dropout({k: batch[k] for k in in_keys}, cfg.token_mask_prob)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                out = model(**inputs)
                loss = _compute_losses(
                    out,
                    batch,
                    label_smoothing=cfg.label_smoothing,
                    ranking_weight=cfg.ranking_weight,
                    advantage_weighting=cfg.advantage_weighting,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()
            guard.end_step(sync_cuda=True)

            bsz = int(idx_slice.size(0))
            train_loss_sum += float(loss.detach().item()) * bsz

        scheduler.step()
        val_metrics = _eval_gpu_tensors(model, val_tensors, batch_size=max(512, cfg.batch_size), use_amp=use_amp)
        train_loss = train_loss_sum / max(1, n_epoch_samples)

        mark = ""
        if val_metrics["val_loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["val_loss"]
            best_metrics = {
                **val_metrics,
                "train_loss": train_loss,
                "best_epoch": epoch,
                "train_samples": n_train,
                "val_samples": n_val,
            }
            save_checkpoint(out_checkpoint, model, metrics=best_metrics, epoch=epoch)
            stale_epochs = 0
            mark = " *BEST*"
        else:
            stale_epochs += 1

        if verbose:
            rank_str = f" | rank={val_metrics.get('val_rank_acc', 0.0)*100:4.1f}%" if "val_rank_acc" in val_metrics else ""
            print(
                f"    [Train] Ep {epoch:02d}/{cfg.epochs:02d} | train={train_loss:.4f} | "
                f"val={val_metrics['val_loss']:.4f} | acc={val_metrics['val_win_acc']*100:5.1f}%{rank_str} | "
                f"floorMAE={val_metrics['val_floor_mae']:4.1f}F | "
                f"hpMAE={val_metrics['val_battle_hp_mae']*100:4.1f}% | [{guard.status_str()}]{mark}"
            )

        if stale_epochs >= cfg.patience:
            if verbose:
                print(f"    [Train] Early Stopping (patience={cfg.patience})")
            break

    best_metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return best_metrics
