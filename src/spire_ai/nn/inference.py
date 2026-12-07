"""SpireOracleNet のチェックポイント読み書きと高速バッチ推論ラッパー。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spire_ai.nn.encoder import StateEncoder
from spire_ai.nn.model import OracleModelConfig, SpireOracleNet


@dataclass(frozen=True)
class OraclePrediction:
    """1 盤面に対する NN の価値予測結果。"""

    win_prob: float
    expected_floor: float
    battle_hp_ratio: float

    @property
    def combined_value(self) -> float:
        """勝率と到達進捗を統合した総合スコア（0..100 スケール）。"""
        return (self.win_prob * 65.0) + ((self.expected_floor / 56.0) * 35.0)


class OracleEvaluator:
    """学習済み SpireOracleNet を使って状態辞書リストを高速バッチ推論するクラス。"""

    def __init__(
        self,
        model: SpireOracleNet,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.encoder = StateEncoder()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "cpu",
    ) -> OracleEvaluator:
        """保存済みチェックポイントから評価器を復元する。"""
        ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
        cfg_dict = ckpt.get("model_config", {})
        cfg = OracleModelConfig(**cfg_dict)
        model = SpireOracleNet(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model=model, device=device)

    @torch.inference_mode()
    def evaluate_states(self, states: list[dict[str, Any]]) -> list[OraclePrediction]:
        """複数の状態辞書を一括推論し、各状態の予測価値を返す。"""
        if not states:
            return []
        encoded = [self.encoder.encode(s) for s in states]
        batch_np = self.encoder.collate(encoded)
        batch_t = {
            k: torch.from_numpy(v).to(self.device, non_blocking=True)
            for k, v in batch_np.items()
        }
        out = self.model(**batch_t)
        win_probs = out["win_prob"].detach().cpu().numpy()
        floors = out["floor_progress"].detach().cpu().numpy() * 56.0
        battle_hps = out["battle_hp_ratio"].detach().cpu().numpy()

        return [
            OraclePrediction(
                win_prob=float(win_probs[i]),
                expected_floor=float(floors[i]),
                battle_hp_ratio=float(battle_hps[i]),
            )
            for i in range(len(states))
        ]

    def evaluate_state(self, state: dict[str, Any]) -> OraclePrediction:
        """単一状態の価値を予測する。"""
        return self.evaluate_states([state])[0]


def save_checkpoint(
    path: str | Path,
    model: SpireOracleNet,
    metrics: dict[str, Any] | None = None,
    epoch: int = 0,
) -> Path:
    """モデル重みと設定・メトリクスをチェックポイントファイルに保存する。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        out_path,
    )
    return out_path
