"""Steam 実ゲーム（CommunicationMod）向けの全 JSON・判断結果トレースロガー。

1 セッションにつき 1 ファイル（logs/traces/comm_trace_YYYYMMDD_HHMMSS.jsonl）を作成し、
受信した生 JSON（raw_msg）、推奨手 Top-K、実際に送信したコマンド、解析時間、
フォールバック・エラー情報を 1 行 1 JSON（JSONL）で逐次フラッシュ記録する。
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import threading
from typing import Any

from spire_ai.bridge.comm_advisor import OracleAdvice

logger = logging.getLogger("spire_oracle.comm")


def _detect_cpp_search_status(
    advice: OracleAdvice | None,
    fallback_reason: str | None = None,
) -> tuple[bool | None, str | None]:
    """戦闘アドバイスが C++ 先読み探索で計算されたか、簡易フォールバックかを判定する。"""
    if advice is None or not advice.in_battle:
        return None, None
    if advice.candidates:
        first_reason = advice.candidates[0].reason or ""
        if "C++先読み" in first_reason:
            return True, None
    headline = advice.headline or ""
    if "C++先読み" in headline:
        return True, None
    # HAND_SELECT（手札選択画面）は仕様上カード選択ロジック
    if advice.screen_state == "CARD_SELECT":
        return None, "HAND_SELECT"
    return False, fallback_reason or "簡易フォールバック"


def _serialize_candidates(advice: OracleAdvice | None, top_k: int = 5) -> list[dict[str, Any]]:
    if advice is None:
        return []
    out: list[dict[str, Any]] = []
    for c in advice.candidates[:top_k]:
        out.append(
            {
                "rank": c.rank,
                "action_index": c.action_index,
                "command": c.command,
                "label": c.label,
                "score": round(float(c.score), 3),
                "reason": c.reason,
                "delta_win_pct": c.delta_win_pct,
                "expected_hp": c.expected_hp,
                "win_rate": c.win_rate,
                "pv": list(c.pv),
            }
        )
    return out


class CommTraceLogger:
    """CommunicationMod の全メッセージと判断結果を JSONL で保存するスレッドセーフ記録器。"""

    def __init__(
        self,
        trace_dir: str | Path,
        enabled: bool = True,
        max_files: int = 30,
        session_tag: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.trace_dir = Path(trace_dir)
        self.max_files = max(1, int(max_files))
        self._lock = threading.Lock()
        self._seq = 0
        self._file = None
        self.path: Path | None = None

        if not self.enabled:
            return

        self.trace_dir.mkdir(parents=True, exist_ok=True)
        tag = session_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = self.trace_dir / f"comm_trace_{tag}.jsonl"
        suffix = 1
        while candidate.exists():
            candidate = self.trace_dir / f"comm_trace_{tag}_{suffix}.jsonl"
            suffix += 1

        self.path = candidate
        self._file = self.path.open("a", encoding="utf-8")
        self._rotate_old_files()

    def _rotate_old_files(self) -> None:
        """古いトレースファイルが max_files を超えたら古い順に削除する。"""
        try:
            files = sorted(
                self.trace_dir.glob("comm_trace_*.jsonl"),
                key=lambda p: p.stat().st_mtime,
            )
            excess = len(files) - self.max_files
            for old in files[: max(0, excess)]:
                if old != self.path:
                    old.unlink(missing_ok=True)
        except OSError:
            pass

    def _write_record(self, rec: dict[str, Any]) -> None:
        if not self.enabled or self._file is None:
            return
        with self._lock:
            try:
                self._seq += 1
                rec["seq"] = self._seq
                rec["ts"] = datetime.now().isoformat(timespec="milliseconds")
                self._file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._file.flush()
            except Exception as exc:
                logger.warning("トレース書き込み失敗（継続します）: %s", exc)

    def record_state(
        self,
        msg_num: int,
        raw_msg: dict[str, Any],
        advice: OracleAdvice | None,
        elapsed_ms: float,
        sent_command: str | None = None,
        send_source: str | None = None,
        fallback_reason: str | None = None,
        error: str | None = None,
    ) -> None:
        """受信 1 メッセージに対する生 JSON と参謀判断結果を 1 レコードとして記録する。"""
        used_cpp, fallback_note = _detect_cpp_search_status(advice, fallback_reason=fallback_reason)
        rec: dict[str, Any] = {
            "event": "advise_error" if error else "state",
            "msg_num": msg_num,
            "elapsed_ms": round(float(elapsed_ms), 2),
            "ready_for_command": bool(raw_msg.get("ready_for_command", False)),
            "in_game": advice.in_game if advice is not None else bool(raw_msg.get("in_game", False)),
            "in_battle": advice.in_battle if advice is not None else False,
            "screen_state": advice.screen_state if advice is not None else None,
            "act": advice.act if advice is not None else None,
            "floor_num": advice.floor_num if advice is not None else None,
            "cur_hp": advice.cur_hp if advice is not None else None,
            "max_hp": advice.max_hp if advice is not None else None,
            "gold": advice.gold if advice is not None else None,
            "best_command": advice.best_command if advice is not None else None,
            "sent_command": sent_command,
            "send_source": send_source,
            "headline": advice.headline if advice is not None else None,
            "used_cpp_search": used_cpp,
            "fallback_note": fallback_note,
            "top_candidates": _serialize_candidates(advice, top_k=5),
            "raw_msg": raw_msg,
        }
        if error:
            rec["error"] = error
        self._write_record(rec)

    def record_parse_error(self, raw_line: str, error: str) -> None:
        """JSON パース失敗時の生行を記録する。"""
        self._write_record(
            {
                "event": "parse_error",
                "raw_line": raw_line[:4000],
                "error": error,
            }
        )

    def record_ui_command(self, command: str, advice: OracleAdvice | None) -> None:
        """Web UI 経由（1手任せる・候補クリック等）で送信したコマンドを記録する。"""
        self._write_record(
            {
                "event": "ui_command",
                "sent_command": command,
                "send_source": "ui",
                "screen_state": advice.screen_state if advice is not None else None,
                "floor_num": advice.floor_num if advice is not None else None,
                "best_command": advice.best_command if advice is not None else None,
            }
        )

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self._file.flush()
                    self._file.close()
                except OSError:
                    pass
                self._file = None
