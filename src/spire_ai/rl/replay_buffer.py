"""ディスク永続化対応の世代別スライディング・リプレイバッファ。

各世代の自己対戦データ (.npz) をディレクトリに保存し、
直近 max_generations 世代・最大 max_samples サンプルを結合して学習用配列を返す。
中断・再起動（クラウド GPU のスポット中断含む）後もそのまま再開できる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from spire_ai.nn.encoder import EncodedState, StateEncoder


BUFFER_KEYS = (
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
    "target_win",
    "target_floor",
    "target_battle_hp",
    "battle_mask",
    "run_id",
)


class ReplayBuffer:
    """世代ごとの .npz シャードを管理する永続リプレイバッファ。"""

    def __init__(
        self,
        buffer_dir: str | Path,
        max_generations: int = 8,
        max_samples: int = 250_000,
    ) -> None:
        self.buffer_dir = Path(buffer_dir)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.max_generations = max_generations
        self.max_samples = max_samples

    def shard_path(self, iteration: int) -> Path:
        return self.buffer_dir / f"gen_{iteration:04d}.npz"

    def list_shards(self) -> list[Path]:
        return sorted(self.buffer_dir.glob("gen_*.npz"))

    def add_generation(
        self,
        iteration: int,
        samples: list[EncodedState],
        target_win: list[float],
        target_floor: list[float],
        target_battle_hp: list[float],
        battle_mask: list[float],
        run_ids: list[int],
    ) -> Path:
        """1 世代分の収集データを圧縮 .npz シャードとして保存する。"""
        batch = StateEncoder.collate(samples)
        # run_id が世代間で衝突しないよう世代オフセットを付与
        offset = iteration * 100_000
        global_run_ids = np.asarray([offset + r for r in run_ids], dtype=np.int64)

        out = self.shard_path(iteration)
        np.savez_compressed(
            out,
            **batch,
            target_win=np.asarray(target_win, dtype=np.float32),
            target_floor=np.asarray(target_floor, dtype=np.float32),
            target_battle_hp=np.asarray(target_battle_hp, dtype=np.float32),
            battle_mask=np.asarray(battle_mask, dtype=np.float32),
            run_id=global_run_ids,
        )
        return out

    def import_external_npz(self, npz_path: str | Path, iteration: int = 0) -> Path:
        """Phase 2 等で収集済みの外部 .npz を指定世代シャードとして取り込む。"""
        src = Path(npz_path)
        dst = self.shard_path(iteration)
        data = np.load(src)
        arrays = {k: data[k] for k in BUFFER_KEYS if k in data.files}
        offset = iteration * 100_000
        arrays["run_id"] = arrays["run_id"].astype(np.int64) + offset
        np.savez_compressed(dst, **arrays)
        return dst

    def load_merged(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """直近 max_generations 世代のシャードを結合し、最新 max_samples 件を返す。"""
        shards = self.list_shards()
        if not shards:
            raise RuntimeError(f"リプレイバッファが空です: {self.buffer_dir}")

        selected = shards[-self.max_generations :]
        chunks: dict[str, list[np.ndarray]] = {k: [] for k in BUFFER_KEYS}
        total_loaded = 0

        for path in selected:
            with np.load(path) as z:
                n = len(z["target_win"])
                total_loaded += n
                for k in BUFFER_KEYS:
                    chunks[k].append(z[k])

        merged = {k: np.concatenate(chunks[k], axis=0) for k in BUFFER_KEYS}

        # 上限超過時は新しいサンプル（末尾）を優先して切り出す
        n_total = len(merged["target_win"])
        if n_total > self.max_samples:
            sl = slice(n_total - self.max_samples, n_total)
            merged = {k: v[sl] for k, v in merged.items()}

        n_final = len(merged["target_win"])
        n_runs = int(len(np.unique(merged["run_id"])))
        win_rate = float(merged["target_win"].mean()) if n_final > 0 else 0.0
        avg_floor = float(merged["target_floor"].mean() * 56.0) if n_final > 0 else 0.0

        info = {
            "shards_used": len(selected),
            "total_samples": n_final,
            "unique_runs": n_runs,
            "sample_win_rate": win_rate,
            "sample_avg_floor": avg_floor,
        }
        return merged, info
