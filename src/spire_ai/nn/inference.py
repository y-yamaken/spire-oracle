"""SpireOracleNet のチェックポイント読み書きと高速バッチ推論ラッパー。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np
import torch

from spire_ai.nn.encoder import EncodedState, StateEncoder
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

    @property
    def logit_combined_value(self) -> float:
        """低勝率帯 (A20H: p≈0.03) でのシグモイド飽和による感度消失を防ぐ対数オッズ統合価値。

        p=0.5 近傍 (A0) での傾き d(65*p)/d(logit) = 65 * 0.25 = 16.25 に一致させているため、
        A0 では従来の combined_value と同じスケール感度を保ちつつ、A20H でもオッズ改善を等感度に評価できる。
        """
        p = max(1e-4, min(1.0 - 1e-4, self.win_prob))
        logit = max(-4.5, min(4.5, math.log(p / (1.0 - p))))
        return 50.0 + (logit * 16.25) + ((self.expected_floor / 56.0) * 35.0)

    def battle_value_for_afterstate(self, after_state: dict[str, Any]) -> float:
        """戦闘 1 手後状態（継続中・勝利確定・敗北確定のいずれにも対応）の統合 NN 価値 (0..1) を返す。"""
        if bool(after_state.get("in_battle", True)):
            hp_term = max(0.0, min(1.0, self.battle_hp_ratio))
        else:
            outcome = str(after_state.get("outcome", "")).upper()
            cur_hp = float(after_state.get("cur_hp", 0))
            max_hp = max(1.0, float(after_state.get("max_hp", 80)))
            if "LOSS" in outcome or cur_hp <= 0.0:
                hp_term = 0.0
            else:
                hp_term = max(0.0, min(1.0, cur_hp / max_hp))
        fl_term = max(0.0, min(1.0, self.expected_floor / 56.0))
        return (hp_term * 0.55) + (self.win_prob * 0.30) + (fl_term * 0.15)


def blend_macro_scores(
    nn_values: list[float],
    heur_values: list[float],
    w_nn: float,
    nn_tau: float = 3.5,
    heur_tau: float = 25.0,
    base_win_prob: float | None = None,
    w_direct: float | None = None,
) -> list[float]:
    """NN Afterstate 価値とヒューリスティック評価を同一スケール (0..100) に正規化してブレンドする。

    base_win_prob が与えられた場合は、ベルヌーイ分散 α = 4 * p0 * (1 - p0) ∈ [0, 1] に基づく
    分散適応型ブレンド (Variance-Adaptive Blending) を行う:
    - p0 ≈ 0.5 (α ≈ 1.0) の非飽和領域では自然な確率スパンを持つ直接価値ブレンドを優先し、
    - p0 ≈ 0.03 (α ≈ 0.11) のシグモイド飽和領域 (高難度サバイバル局面) では潰れた確率差を
      ソフトスパン正規化 (nn_tau, heur_tau) で自動復元する。
    """
    if not nn_values or len(nn_values) != len(heur_values):
        return list(heur_values)
    if len(nn_values) == 1:
        return [50.0]

    nn_min, nn_max = min(nn_values), max(nn_values)
    nn_denom = max(nn_max - nn_min, max(1e-5, nn_tau))

    h_min, h_max = min(heur_values), max(heur_values)
    h_span_raw = h_max - h_min
    h_denom_soft = max(h_span_raw, max(1e-5, heur_tau))

    alpha = 0.0
    if base_win_prob is not None:
        p0 = max(0.0, min(1.0, float(base_win_prob)))
        alpha = max(0.0, min(1.0, 4.0 * p0 * (1.0 - p0)))
    wd = w_nn if w_direct is None else w_direct

    out: list[float] = []
    for nv, hv in zip(nn_values, heur_values):
        nn_norm = ((nv - nn_min) / nn_denom) * 100.0
        h_soft = ((hv - h_min) / h_denom_soft) * 100.0
        soft_score = w_nn * nn_norm + (1.0 - w_nn) * h_soft

        if alpha > 1e-6:
            h_minmax = ((hv - h_min) / h_span_raw) * 100.0 if h_span_raw > 1e-5 else 50.0
            direct_score = wd * nv + (1.0 - wd) * h_minmax
            blended = alpha * direct_score + (1.0 - alpha) * soft_score
        else:
            blended = soft_score

        hard_pen = -200.0 if (h_max - hv) >= 180.0 else 0.0
        out.append(blended + hard_pen)
    return out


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
        self.encoder = StateEncoder(version=self.model.config.arch_version)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "cpu",
    ) -> OracleEvaluator:
        """保存済みチェックポイントから評価器を復元する（v2 / v3 自動判別）。"""
        ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
        cfg_dict = ckpt.get("model_config", {})
        cfg = OracleModelConfig.from_dict(cfg_dict)
        model = SpireOracleNet(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model=model, device=device)

    @torch.inference_mode()
    def evaluate_encoded(self, encoded: list[EncodedState]) -> list[OraclePrediction]:
        """エンコード済み状態リストを一括推論し、各状態の予測価値を返す。"""
        if not encoded:
            return []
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
            for i in range(len(encoded))
        ]

    @torch.inference_mode()
    def evaluate_states(self, states: list[dict[str, Any]]) -> list[OraclePrediction]:
        """複数の状態辞書を一括推論し、各状態の予測価値を返す。"""
        if not states:
            return []
        encoded = [self.encoder.encode(s) for s in states]
        return self.evaluate_encoded(encoded)

    def evaluate_state(self, state: dict[str, Any]) -> OraclePrediction:
        """単一状態の価値を予測する。"""
        return self.evaluate_states([state])[0]


class BatchedOracleEvaluator:
    """マルチスレッド自己対戦・アリーナ用の自動バッチ化 GPU 推論サーバー。

    複数ワーカースレッドからの evaluate_states() リクエストを数ミリ秒単位で自動集約し、
    単一の専用 GPU スレッドが bfloat16 で一括推論することで CPU スレッド競合を解消し
    RTX 5090 等の GPU スループットを効率よく引き出す。
    """

    def __init__(
        self,
        model: SpireOracleNet,
        device: str = "cuda",
        max_batch_size: int = 256,
        max_wait_ms: float = 2.5,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.encoder = StateEncoder(version=self.model.config.arch_version)
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_sec = max(0.0002, float(max_wait_ms) / 1000.0)
        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        self._queue: queue.Queue[
            tuple[list[EncodedState], threading.Event, list[list[OraclePrediction]]] | None
        ] = queue.Queue()
        self._closed = False
        self.total_batches = 0
        self.total_states = 0
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="SpireGpuEvalServer",
            daemon=True,
        )
        self._thread.start()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "cuda",
        max_batch_size: int = 256,
        max_wait_ms: float = 2.5,
    ) -> BatchedOracleEvaluator:
        ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
        cfg_dict = ckpt.get("model_config", {})
        cfg = OracleModelConfig.from_dict(cfg_dict)
        model = SpireOracleNet(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(
            model=model,
            device=device,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )

    def evaluate_encoded(self, encoded: list[EncodedState]) -> list[OraclePrediction]:
        if not encoded:
            return []
        if self._closed:
            raise RuntimeError("BatchedOracleEvaluator はすでにクローズされています。")
        done = threading.Event()
        result_box: list[list[OraclePrediction]] = []
        self._queue.put((encoded, done, result_box))
        done.wait()
        return result_box[0]

    def evaluate_states(self, states: list[dict[str, Any]]) -> list[OraclePrediction]:
        if not states:
            return []
        if self._closed:
            raise RuntimeError("BatchedOracleEvaluator はすでにクローズされています。")
        # エンコード自体は各ワーカースレッド上で並列実行（NumPy 軽量処理）
        encoded = [self.encoder.encode(s) for s in states]
        return self.evaluate_encoded(encoded)

    def evaluate_state(self, state: dict[str, Any]) -> OraclePrediction:
        return self.evaluate_states([state])[0]

    def stats_str(self) -> str:
        avg = self.total_states / max(1, self.total_batches)
        return f"GPU推論 {self.total_states:,}状態 / {self.total_batches:,}バッチ (平均 {avg:.1f}/batch)"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> BatchedOracleEvaluator:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @torch.inference_mode()
    def _worker_loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                break

            reqs = [first]
            total_n = len(first[0])
            deadline = time.perf_counter() + self.max_wait_sec

            while total_n < self.max_batch_size:
                remain = deadline - time.perf_counter()
                if remain <= 0.0:
                    break
                try:
                    nxt = self._queue.get(timeout=remain)
                except queue.Empty:
                    break
                if nxt is None:
                    # 終了要求を受けたら手元のバッチを処理してから抜ける
                    self._queue.put(None)
                    break
                reqs.append(nxt)
                total_n += len(nxt[0])

            flat_encoded: list[EncodedState] = []
            counts: list[int] = []
            for enc_list, _, _ in reqs:
                flat_encoded.extend(enc_list)
                counts.append(len(enc_list))

            batch_np = StateEncoder.collate(flat_encoded)
            batch_t = {
                k: torch.from_numpy(v).to(self.device, non_blocking=True)
                for k, v in batch_np.items()
            }
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                out = self.model(**batch_t)

            win_probs = out["win_prob"].float().detach().cpu().numpy()
            floors = out["floor_progress"].float().detach().cpu().numpy() * 56.0
            battle_hps = out["battle_hp_ratio"].float().detach().cpu().numpy()

            self.total_batches += 1
            self.total_states += total_n

            offset = 0
            for (_, done, result_box), cnt in zip(reqs, counts):
                preds = [
                    OraclePrediction(
                        win_prob=float(win_probs[offset + i]),
                        expected_floor=float(floors[offset + i]),
                        battle_hp_ratio=float(battle_hps[offset + i]),
                    )
                    for i in range(cnt)
                ]
                offset += cnt
                result_box.append(preds)
                done.set()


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
