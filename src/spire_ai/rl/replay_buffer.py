"""ディスク永続化対応の世代別スライディング＋勝利・高到達優先リプレイバッファ。

各世代の自己対戦データ (.npz) をディレクトリに保存し、
直近 max_generations 世代の通常シャードに加えて、過去世代で発生した貴重な
「勝利ラン」および「高到達ラン（Act 2 ボス F33 以上）」を elite_pool.npz に永続保持する。
これにより A20H カリキュラム後半で序盤敗北サンプルが増えても、成功軌跡が押し出されず濃密に学習できる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from spire_ai.nn.encoder import EncodedState, StateEncoder


BASE_BUFFER_KEYS = (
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

V3_EXTRA_KEYS = (
    "boss_id",
    "potion_ids",
    "potion_feats",
    "potion_mask",
)

BUFFER_KEYS = BASE_BUFFER_KEYS


class ReplayBuffer:
    """世代ごとの .npz シャード＋勝利・高到達エリートプールを管理する永続リプレイバッファ。"""

    def __init__(
        self,
        buffer_dir: str | Path,
        max_generations: int = 8,
        max_samples: int = 320_000,
        max_elite_samples: int = 120_000,
        elite_floor_threshold: float = 33.0,
        min_win_ratio: float = 0.0,
    ) -> None:
        self.buffer_dir = Path(buffer_dir)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.max_generations = max_generations
        self.max_samples = max_samples
        self.max_elite_samples = max_elite_samples
        self.elite_floor_threshold = elite_floor_threshold
        self.min_win_ratio = max(0.0, min(0.75, float(min_win_ratio)))

    def shard_path(self, iteration: int) -> Path:
        return self.buffer_dir / f"gen_{iteration:04d}.npz"

    def elite_pool_path(self) -> Path:
        return self.buffer_dir / "elite_pool.npz"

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
        """1 世代分の収集データを圧縮 .npz シャードとして保存し、勝利・高到達ランをエリートプールへ追記する。"""
        batch = StateEncoder.collate(samples)
        offset = iteration * 100_000
        global_run_ids = np.asarray([offset + r for r in run_ids], dtype=np.int64)

        payload: dict[str, np.ndarray] = {
            **batch,
            "target_win": np.asarray(target_win, dtype=np.float32),
            "target_floor": np.asarray(target_floor, dtype=np.float32),
            "target_battle_hp": np.asarray(target_battle_hp, dtype=np.float32),
            "battle_mask": np.asarray(battle_mask, dtype=np.float32),
            "run_id": global_run_ids,
        }

        out = self.shard_path(iteration)
        np.savez_compressed(out, **payload)
        self._update_elite_pool(payload)
        return out

    def _update_elite_pool(self, payload: dict[str, np.ndarray]) -> None:
        """勝利ランまたは到達フロア閾値以上のランをエリートプールへ永続保存する。"""
        if self.max_elite_samples <= 0:
            return
        win_arr = payload["target_win"]
        fl_arr = payload["target_floor"] * 56.0
        elite_mask = (win_arr >= 0.5) | (fl_arr >= self.elite_floor_threshold)
        if not np.any(elite_mask):
            return

        new_elite = {k: v[elite_mask] for k, v in payload.items()}
        pool_path = self.elite_pool_path()

        if pool_path.exists():
            with np.load(pool_path) as z:
                keys = tuple(new_elite.keys())
                if all(k in z.files for k in keys):
                    exist_mask = ~np.isin(z["run_id"], np.unique(new_elite["run_id"]))
                    merged = {
                        k: np.concatenate([z[k][exist_mask], new_elite[k]], axis=0)
                        for k in keys
                    }
                else:
                    merged = new_elite
        else:
            merged = new_elite

        # 上限超過時は「高アセンション勝利 > 通常勝利 > 高到達フロア > 新しい世代」の優先順でラン単位に保持
        n_cur = len(merged["target_win"])
        if n_cur > self.max_elite_samples:
            rids = merged["run_id"]
            uniq_rids, first_idx = np.unique(rids, return_index=True)
            asc_bonus = np.round(merged["global_feats"][first_idx, 6] * 20.0) * 20.0
            priorities = (
                (merged["target_win"][first_idx] >= 0.5).astype(np.float64) * (1000.0 + asc_bonus)
                + merged["target_floor"][first_idx] * 56.0
                + (uniq_rids.astype(np.float64) / 1e9)
            )
            order = np.argsort(-priorities)
            keep_rids: list[int] = []
            acc_count = 0
            _, counts = np.unique(rids, return_counts=True)
            for idx_o in order:
                c = int(counts[idx_o])
                if acc_count + c > self.max_elite_samples and keep_rids:
                    continue
                keep_rids.append(int(uniq_rids[idx_o]))
                acc_count += c
                if acc_count >= self.max_elite_samples:
                    break
            keep_mask = np.isin(rids, np.asarray(keep_rids, dtype=np.int64))
            merged = {k: v[keep_mask] for k, v in merged.items()}

        np.savez_compressed(pool_path, **merged)

    def import_external_npz(
        self,
        npz_path: str | Path,
        iteration: int = 0,
        elite_pool_only: bool = False,
    ) -> Path:
        """外部 .npz を取り込む。elite_pool_only=True の場合は通常シャードを汚染せずエリートプールのみに登録する。"""
        src = Path(npz_path)
        with np.load(src) as data:
            avail_keys = [k for k in BASE_BUFFER_KEYS + V3_EXTRA_KEYS if k in data.files]
            arrays = {k: data[k] for k in avail_keys}
        if elite_pool_only:
            # 通常世代の run_id (>0) と衝突しない負の run_id を保証してエリートプールのみへ格納
            rids = arrays["run_id"].astype(np.int64)
            if np.any(rids >= 0):
                rids = -np.abs(rids) - 1
            arrays["run_id"] = rids
            self._update_elite_pool(arrays)
            return self.elite_pool_path()
        dst = self.shard_path(iteration)
        offset = iteration * 100_000
        arrays["run_id"] = arrays["run_id"].astype(np.int64) + offset
        np.savez_compressed(dst, **arrays)
        self._update_elite_pool(arrays)
        return dst

    def load_merged(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """直近 max_generations 世代シャード＋過去世代の勝利/高到達エリートプールを結合して返す。"""
        shards = self.list_shards()
        if not shards:
            raise RuntimeError(f"リプレイバッファが空です: {self.buffer_dir}")

        selected = shards[-self.max_generations :]
        with np.load(selected[-1]) as latest_z:
            has_v3 = all(k in latest_z.files for k in V3_EXTRA_KEYS)
        active_keys = BASE_BUFFER_KEYS + V3_EXTRA_KEYS if has_v3 else BASE_BUFFER_KEYS

        chunks: dict[str, list[np.ndarray]] = {k: [] for k in active_keys}
        for path in selected:
            with np.load(path) as z:
                if not all(k in z.files for k in active_keys):
                    continue
                for k in active_keys:
                    chunks[k].append(z[k])

        merged = {k: np.concatenate(chunks[k], axis=0) for k in active_keys}

        # 通常ウィンドウの上限切り詰め（新しいサンプル優先）
        recent_cap = max(1, self.max_samples)
        n_recent = len(merged["target_win"])
        if n_recent > recent_cap:
            sl = slice(n_recent - recent_cap, n_recent)
            merged = {k: v[sl] for k, v in merged.items()}

        # エリートプールからの補完結合
        # - min_win_ratio > 0 の場合: On-Policy の不偏敗北分布 (Act 1..4 全階層) を一切歪めないよう、
        #   不足する「純粋勝利ラン (target_win >= 0.5)」のみを N に比例した必要量 E = (r*N - W)/(1 - r) だけ高アセンション優先で補完する。
        #   これにより初期世代でのエリート過剰流入 (生存者バイアス) と後半世代での勝率希釈 (負例バイアス) を同時に防ぐ。
        elite_added_samples = 0
        elite_added_runs = 0
        pool_path = self.elite_pool_path()
        if pool_path.exists() and self.max_elite_samples > 0:
            with np.load(pool_path) as ez:
                if all(k in ez.files for k in active_keys):
                    active_rids = np.unique(merged["run_id"])
                    extra_mask = ~np.isin(ez["run_id"], active_rids)
                    if self.min_win_ratio > 0.0:
                        n_cur = len(merged["target_win"])
                        w_cur = float((merged["target_win"] >= 0.5).sum())
                        need_win = int(max(0.0, (self.min_win_ratio * n_cur - w_cur) / max(0.05, 1.0 - self.min_win_ratio)))
                        win_extra_mask = extra_mask & (ez["target_win"] >= 0.5)
                        if need_win > 0 and np.any(win_extra_mask):
                            cand_rids = ez["run_id"][win_extra_mask]
                            uniq_rids, first_idx = np.unique(cand_rids, return_index=True)
                            _, counts = np.unique(cand_rids, return_counts=True)
                            cand_g = ez["global_feats"][win_extra_mask]
                            asc_sc = np.round(cand_g[first_idx, 6] * 20.0) * 100.0 + (uniq_rids.astype(np.float64) * 1e-6)
                            order = np.argsort(-asc_sc)
                            chosen_rids: list[int] = []
                            acc = 0
                            for idx_o in order:
                                chosen_rids.append(int(uniq_rids[idx_o]))
                                acc += int(counts[idx_o])
                                if acc >= need_win:
                                    break
                            pick_mask = win_extra_mask & np.isin(ez["run_id"], np.asarray(chosen_rids, dtype=np.int64))
                            if np.any(pick_mask):
                                extra = {k: ez[k][pick_mask] for k in active_keys}
                                elite_added_samples = int(len(extra["target_win"]))
                                elite_added_runs = int(len(chosen_rids))
                                merged = {
                                    k: np.concatenate([extra[k], merged[k]], axis=0)
                                    for k in active_keys
                                }
                    elif np.any(extra_mask):
                        extra = {k: ez[k][extra_mask] for k in active_keys}
                        elite_added_samples = int(len(extra["target_win"]))
                        elite_added_runs = int(len(np.unique(extra["run_id"])))
                        merged = {
                            k: np.concatenate([extra[k], merged[k]], axis=0)
                            for k in active_keys
                        }

        n_final = len(merged["target_win"])
        n_runs = int(len(np.unique(merged["run_id"])))
        win_rate = float(merged["target_win"].mean()) if n_final > 0 else 0.0
        avg_floor = float(merged["target_floor"].mean() * 56.0) if n_final > 0 else 0.0

        info = {
            "shards_used": len(selected),
            "total_samples": n_final,
            "unique_runs": n_runs,
            "elite_retained_runs": elite_added_runs,
            "elite_retained_samples": elite_added_samples,
            "sample_win_rate": win_rate,
            "sample_avg_floor": avg_floor,
        }
        return merged, info
