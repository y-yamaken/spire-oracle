"""SpireOracleNet 学習スクリプト（RTX 5090 向け GPU 負荷制御 GpuLoadGuard 搭載）。

ラン単位の Train/Val 分割でリークを防ぎつつ、
勝率予測（BCE）・到達フロア予測（SmoothL1）・戦闘終了時HP比率予測（Masked SmoothL1）を同時学習する。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from spire_ai.nn.gpu_guard import GpuLoadGuard
from spire_ai.nn.inference import save_checkpoint
from spire_ai.nn.model import OracleModelConfig, SpireOracleNet


class SpireNpzDataset(Dataset):
    """collect_data.py が生成した .npz ファイルを読み込むデータセット。"""

    INPUT_KEYS = (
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
    TARGET_KEYS = ("target_win", "target_floor", "target_battle_hp", "battle_mask")

    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray) -> None:
        self.data = {
            k: torch.from_numpy(np.ascontiguousarray(arrays[k][indices]))
            for k in self.INPUT_KEYS + self.TARGET_KEYS
        }
        self.length = len(indices)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.data.items()}


def compute_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    win_loss = F.binary_cross_entropy_with_logits(out["win_logit"], batch["target_win"])
    floor_loss = F.smooth_l1_loss(out["floor_progress"], batch["target_floor"])

    bmask = batch["battle_mask"]
    b_denom = bmask.sum().clamp(min=1.0)
    battle_loss = (
        F.smooth_l1_loss(out["battle_hp_ratio"], batch["target_battle_hp"], reduction="none") * bmask
    ).sum() / b_denom

    total = win_loss + 2.5 * floor_loss + 1.5 * battle_loss
    stats = {
        "total": float(total.detach().item()),
        "win": float(win_loss.detach().item()),
        "floor": float(floor_loss.detach().item()),
        "battle": float(battle_loss.detach().item()),
    }
    return total, stats


@torch.inference_mode()
def evaluate(
    model: SpireOracleNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    win_correct = 0
    floor_abs_err = 0.0
    battle_abs_err = 0.0
    battle_n = 0.0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        inputs = {k: batch[k] for k in SpireNpzDataset.INPUT_KEYS}
        out = model(**inputs)
        loss, _ = compute_losses(out, batch)

        bsz = batch["target_win"].size(0)
        total_loss += float(loss.item()) * bsz
        total_n += bsz

        pred_win = (out["win_prob"] >= 0.5).float()
        win_correct += int((pred_win == batch["target_win"]).sum().item())
        floor_abs_err += float((out["floor_progress"] - batch["target_floor"]).abs().sum().item()) * 56.0

        bmask = batch["battle_mask"]
        battle_abs_err += float(((out["battle_hp_ratio"] - batch["target_battle_hp"]).abs() * bmask).sum().item())
        battle_n += float(bmask.sum().item())

    return {
        "val_loss": total_loss / max(1, total_n),
        "val_win_acc": win_correct / max(1, total_n),
        "val_floor_mae": floor_abs_err / max(1, total_n),
        "val_battle_hp_mae": battle_abs_err / max(1.0, battle_n),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SpireOracleNet 学習スクリプト")
    parser.add_argument("--data", type=str, default="runs/datasets/bootstrap_v1.npz", help="学習データ .npz")
    parser.add_argument("--out", type=str, default="checkpoints/oracle_v1.pt", help="出力チェックポイント")
    parser.add_argument("--epochs", type=int, default=20, help="エポック数")
    parser.add_argument("--batch-size", type=int, default=128, help="ミニバッチサイズ")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="学習率")
    parser.add_argument("--duty-cycle", type=float, default=0.55, help="GPU稼働デューティ比上限 (0.1-0.95)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="ラン単位検証割合")
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    npz = np.load(args.data)
    arrays = {k: npz[k] for k in npz.files}
    run_ids = arrays["run_id"]
    unique_runs = np.unique(run_ids)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_runs)

    n_val_runs = max(1, int(len(unique_runs) * args.val_ratio))
    val_run_set = set(unique_runs[:n_val_runs].tolist())
    val_mask = np.isin(run_ids, list(val_run_set))
    train_idx = np.nonzero(~val_mask)[0]
    val_idx = np.nonzero(val_mask)[0]

    train_ds = SpireNpzDataset(arrays, train_idx)
    val_ds = SpireNpzDataset(arrays, val_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    cfg = OracleModelConfig()
    model = SpireOracleNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"

    guard = GpuLoadGuard(
        duty_cycle=args.duty_cycle,
        check_interval_steps=60,
        enabled=(device.type == "cuda"),
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"=== SpireOracleNet 学習開始 ===\n"
        f"Device: {device} | Params: {n_params:,} | DutyCycle: {args.duty_cycle:.0%}\n"
        f"Train: {len(train_ds):,} samples ({len(unique_runs) - n_val_runs} runs) | "
        f"Val: {len(val_ds):,} samples ({n_val_runs} runs)"
    )

    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for batch in train_loader:
            guard.begin_step()
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            inputs = {k: batch[k] for k in SpireNpzDataset.INPUT_KEYS}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                out = model(**inputs)
                loss, _ = compute_losses(out, batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            guard.end_step(sync_cuda=True)

            bsz = batch["target_win"].size(0)
            train_loss_sum += float(loss.detach().item()) * bsz
            train_n += bsz

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)
        train_loss = train_loss_sum / max(1, train_n)

        saved_mark = ""
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            save_checkpoint(args.out, model, metrics=val_metrics, epoch=epoch)
            saved_mark = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"win_acc={val_metrics['val_win_acc']*100:5.1f}% | "
            f"floor_MAE={val_metrics['val_floor_mae']:4.1f}F | "
            f"battleHP_MAE={val_metrics['val_battle_hp_mae']*100:4.1f}% | "
            f"[{guard.status_str()}]{saved_mark}"
        )

    print(
        f"\n=== 学習完了 ({time.perf_counter() - t0:.1f}s) ===\n"
        f"最良チェックポイント: {Path(args.out).resolve()} (best val_loss={best_val_loss:.4f})"
    )


if __name__ == "__main__":
    main()
