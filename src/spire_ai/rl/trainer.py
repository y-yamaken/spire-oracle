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
from spire_ai.nn.inference import save_checkpoint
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

    epochs: int = 18
    batch_size: int = 512
    lr: float = 5e-4
    weight_decay: float = 1e-2
    dropout: float = 0.20
    label_smoothing: float = 0.03
    patience: int = 4
    val_ratio: float = 0.15
    duty_cycle: float = 0.55
    use_gpu_guard: bool = True
    device: str = "auto"
    seed: int = 42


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


def _compute_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    target_win = batch["target_win"]
    if label_smoothing > 0.0:
        target_win = target_win * (1.0 - 2.0 * label_smoothing) + label_smoothing

    win_loss = F.binary_cross_entropy_with_logits(out["win_logit"], target_win)
    floor_loss = F.smooth_l1_loss(out["floor_progress"], batch["target_floor"])

    bmask = batch["battle_mask"]
    b_denom = bmask.sum().clamp(min=1.0)
    battle_loss = (
        F.smooth_l1_loss(out["battle_hp_ratio"], batch["target_battle_hp"], reduction="none") * bmask
    ).sum() / b_denom

    return win_loss + 2.5 * floor_loss + 1.5 * battle_loss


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
        win_correct += int(((out["win_prob"] >= 0.5).float() == batch["target_win"]).sum().item())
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
    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        batch = {k: v[start:end] for k, v in tensors.items()}
        inputs = {k: batch[k] for k in in_keys}
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            out = model(**inputs)
            loss = _compute_losses(out, batch, label_smoothing=0.0)

        bsz = end - start
        loss_sum += float(loss.item()) * bsz
        win_correct += int(((out["win_prob"] >= 0.5).float() == batch["target_win"]).sum().item())
        floor_err += float((out["floor_progress"] - batch["target_floor"]).abs().sum().item()) * 56.0
        bmask = batch["battle_mask"]
        battle_err += float(((out["battle_hp_ratio"] - batch["target_battle_hp"]).abs() * bmask).sum().item())
        battle_n += float(bmask.sum().item())

    return {
        "val_loss": loss_sum / max(1, n_total),
        "val_win_acc": win_correct / max(1, n_total),
        "val_floor_mae": floor_err / max(1, n_total),
        "val_battle_hp_mae": battle_err / max(1.0, battle_n),
    }


def train_from_buffer(
    arrays: dict[str, np.ndarray],
    out_checkpoint: str | Path,
    cfg: TrainConfig | None = None,
    warm_start_path: str | Path | None = None,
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

    model_cfg = OracleModelConfig(dropout=cfg.dropout, arch_version=arch_version)
    model = SpireOracleNet(model_cfg).to(device)
    if warm_start_path is not None and Path(warm_start_path).exists():
        ckpt = torch.load(Path(warm_start_path), map_location=device, weights_only=False)
        ckpt_cfg = OracleModelConfig.from_dict(ckpt.get("model_config", {}))
        if ckpt_cfg.arch_version == arch_version:
            model.load_state_dict(ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    guard = GpuLoadGuard(
        duty_cycle=cfg.duty_cycle,
        check_interval_steps=80,
        enabled=(cfg.use_gpu_guard and device.type == "cuda"),
    )

    best_val_loss = float("inf")
    best_metrics: dict[str, Any] = {}
    stale_epochs = 0
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        perm = torch.randperm(n_train, device=device)

        for start in range(0, n_train, cfg.batch_size):
            guard.begin_step()
            idx_slice = perm[start : start + cfg.batch_size]
            batch = {k: v.index_select(0, idx_slice) for k, v in train_tensors.items()}
            inputs = {k: batch[k] for k in in_keys}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                out = model(**inputs)
                loss = _compute_losses(out, batch, label_smoothing=cfg.label_smoothing)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()
            guard.end_step(sync_cuda=True)

            bsz = int(idx_slice.size(0))
            train_loss_sum += float(loss.detach().item()) * bsz

        scheduler.step()
        val_metrics = _eval_gpu_tensors(model, val_tensors, batch_size=max(512, cfg.batch_size), use_amp=use_amp)
        train_loss = train_loss_sum / max(1, n_train)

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
            print(
                f"    [Train] Ep {epoch:02d}/{cfg.epochs:02d} | train={train_loss:.4f} | "
                f"val={val_metrics['val_loss']:.4f} | acc={val_metrics['val_win_acc']*100:5.1f}% | "
                f"floorMAE={val_metrics['val_floor_mae']:4.1f}F | "
                f"hpMAE={val_metrics['val_battle_hp_mae']*100:4.1f}% | [{guard.status_str()}]{mark}"
            )

        if stale_epochs >= cfg.patience:
            if verbose:
                print(f"    [Train] Early Stopping (patience={cfg.patience})")
            break

    best_metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return best_metrics
