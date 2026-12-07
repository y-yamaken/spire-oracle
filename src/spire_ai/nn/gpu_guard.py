"""RTX 5090 等での GPU 100% 張り付き・電力スパイクを防止する負荷制御ユーティリティ。"""

from __future__ import annotations

import subprocess
import time


class GpuLoadGuard:
    """学習ループのミニバッチ間に適切な休止を挟み、GPU 使用率・温度を安全域に保つ。"""

    def __init__(
        self,
        duty_cycle: float = 0.55,
        min_sleep_sec: float = 0.002,
        max_sleep_sec: float = 0.25,
        max_temp_c: int = 76,
        check_interval_steps: int = 100,
        enabled: bool = True,
    ) -> None:
        self.duty_cycle = max(0.1, min(0.95, duty_cycle))
        self.min_sleep_sec = min_sleep_sec
        self.max_sleep_sec = max_sleep_sec
        self.max_temp_c = max_temp_c
        self.check_interval_steps = check_interval_steps
        self.enabled = enabled

        self._step_start: float = 0.0
        self._steps: int = 0
        self.last_temp_c: int | None = None
        self.last_power_w: float | None = None
        self.last_util_pct: int | None = None

    def begin_step(self) -> None:
        """ミニバッチ計算開始時に呼ぶ。"""
        if not self.enabled:
            return
        self._step_start = time.perf_counter()

    def end_step(self, sync_cuda: bool = True) -> None:
        """ミニバッチ計算終了時に呼び、目標デューティ比に合わせて休止を入れる。"""
        if not self.enabled:
            return
        if sync_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

        compute_sec = max(0.0, time.perf_counter() - self._step_start)
        # duty_cycle = compute / (compute + sleep) => sleep = compute * (1 - d) / d
        sleep_sec = compute_sec * (1.0 - self.duty_cycle) / self.duty_cycle
        sleep_sec = max(self.min_sleep_sec, min(self.max_sleep_sec, sleep_sec))

        self._steps += 1
        if self._steps % self.check_interval_steps == 0:
            self._poll_nvidia_smi()
            if self.last_temp_c is not None and self.last_temp_c >= self.max_temp_c:
                # 温度が高ければ追加でクールダウン
                sleep_sec = max(sleep_sec, 0.20)

        if sleep_sec > 0.0:
            time.sleep(sleep_sec)

    def _poll_nvidia_smi(self) -> None:
        """nvidia-smi から現在の温度・電力・使用率を取得する（失敗時は無視）。"""
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1.5,
                text=True,
            ).strip()
            if not out:
                return
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                self.last_temp_c = int(float(parts[0]))
                self.last_power_w = float(parts[1])
                self.last_util_pct = int(float(parts[2]))
        except Exception:
            pass

    def status_str(self) -> str:
        if self.last_temp_c is None:
            return f"duty={self.duty_cycle:.0%}"
        return (
            f"duty={self.duty_cycle:.0%}, GPU={self.last_util_pct}%, "
            f"{self.last_temp_c}C, {self.last_power_w:.0f}W"
        )
