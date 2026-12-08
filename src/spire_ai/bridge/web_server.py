"""Spire Oracle リアルタイム参謀 Web サーバー（標準ライブラリのみで動作）。

LIVE_SIM（C++ シミュレーター直結）と STEAM_COMM（CommunicationMod 連携）の
両方を同一 UI（advisor_ui.html）でサーブする。
"""

from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from spire_ai.bridge.comm_advisor import OracleAdvice
from spire_ai.bridge.sim_session import LiveSimSession

UI_HTML_PATH = Path(__file__).resolve().parent / "advisor_ui.html"

# イベントでのカード獲得（ShowCardAndObtainEffect 等）や変化・強化アニメーション完了前に
# 次の部屋へ遷移して獲得カードが消滅するのを防ぐための最低待機秒数
EVENT_EFFECT_MIN_DELAY_SEC = 1.5


def compute_autoplay_delay_sec(
    advice: OracleAdvice,
    user_delay_ms: int,
    prev_raw_screen: str | None = None,
    macro_delay_ms: int | None = None,
) -> float:
    """実ゲーム自動プレイ時の待機秒数を算出する。

    戦闘中は user_delay_ms、非戦闘（報酬・マップ・イベント・ショップ等）は
    macro_delay_ms（未指定時は user_delay_ms）を適用しつつ、
    イベント結果直後の遷移（ShowCardAndObtainEffect 等が進行し得る場面）では
    設定値に関わらず最低 EVENT_EFFECT_MIN_DELAY_SEC 秒を確保する。
    """
    selected_ms = user_delay_ms if (advice.in_battle or macro_delay_ms is None) else macro_delay_ms
    base_sec = max(0.0, min(10.0, float(selected_ms) / 1000.0))
    st = advice.state if isinstance(advice.state, dict) else {}
    raw_screen = str(st.get("raw_screen_type", "")).upper()
    prev = (prev_raw_screen or "").upper()

    needs_effect_wait = (
        (raw_screen == "EVENT" and prev == "EVENT")
        or (raw_screen == "MAP" and prev in ("EVENT", "GRID", "REST"))
        or (raw_screen == "COMBAT_REWARD" and prev in ("CARD_REWARD", "GRID"))
    )
    if needs_effect_wait:
        return max(base_sec, EVENT_EFFECT_MIN_DELAY_SEC)
    return base_sec


class CommSharedState:
    """CommunicationMod ブリッジスレッドと Web UI スレッド間で状態を共有するコンテナ。"""

    def __init__(
        self,
        has_nn: bool,
        autoplay: bool = False,
        autoplay_delay_ms: int = 0,
        macro_delay_ms: int = 1200,
        overlay_enabled: bool = True,
        on_overlay_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.has_nn = has_nn
        self.autoplay = autoplay
        self.autoplay_delay_ms = max(0, min(10000, int(autoplay_delay_ms)))
        self.macro_delay_ms = max(0, min(10000, int(macro_delay_ms)))
        self.overlay_enabled = bool(overlay_enabled)
        self._on_overlay_toggle = on_overlay_toggle
        self.latest_advice: OracleAdvice | None = None
        self.history: list[dict[str, Any]] = []
        self._pending_command: str | None = None
        self._cmd_event = threading.Event()
        self._client_seen = threading.Event()
        self._state_version: int = 0
        self._sent_state_version: int = -1

    def mark_client_seen(self) -> None:
        self._client_seen.set()

    def has_client_seen(self) -> bool:
        return self._client_seen.is_set()

    def wait_for_client(self, timeout: float = 2.2) -> bool:
        return self._client_seen.wait(timeout=timeout)

    def update_advice(self, advice: OracleAdvice) -> None:
        with self._lock:
            self.latest_advice = advice
            self._state_version += 1

    def record_sent_command(self, cmd: str, advice: OracleAdvice | None) -> None:
        with self._lock:
            if cmd != "STATE":
                self._sent_state_version = self._state_version
            self.history.append(
                {
                    "step": len(self.history),
                    "floor": advice.floor_num if advice else 0,
                    "phase": advice.screen_state if advice else "COMM",
                    "label": cmd,
                }
            )

    def set_autoplay(
        self,
        enabled: bool | None = None,
        delay_ms: int | None = None,
        macro_delay_ms: int | None = None,
        overlay_enabled: bool | None = None,
    ) -> None:
        cb: Callable[[bool], None] | None = None
        cb_val: bool | None = None
        with self._lock:
            if delay_ms is not None:
                self.autoplay_delay_ms = max(0, min(10000, int(delay_ms)))
            if macro_delay_ms is not None:
                self.macro_delay_ms = max(0, min(10000, int(macro_delay_ms)))
            if overlay_enabled is not None:
                self.overlay_enabled = bool(overlay_enabled)
                if self._on_overlay_toggle is not None:
                    cb = self._on_overlay_toggle
                    cb_val = self.overlay_enabled
            if enabled is not None:
                self.autoplay = enabled
                if (
                    enabled
                    and self.latest_advice
                    and self.latest_advice.best_command
                    and self._sent_state_version != self._state_version
                ):
                    self._pending_command = self.latest_advice.best_command
                    self._sent_state_version = self._state_version
                    self._cmd_event.set()
        if cb is not None and cb_val is not None:
            cb(cb_val)

    def get_state_version(self) -> int:
        with self._lock:
            return self._state_version

    def wait_for_autoplay_send(
        self,
        expected_version: int,
        delay_sec: float,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """指定秒数だけ待機し、そのまま自動送信してよいか返す。

        待機中に自動プレイが OFF にされたり、手動操作や新盤面で状態が進んだ場合は即座に中断して False を返す。
        """
        deadline = time.monotonic() + max(0.0, delay_sec)
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            with self._lock:
                if not self.autoplay:
                    return False
                if self._state_version != expected_version or self._sent_state_version == expected_version:
                    return False
            remain = deadline - time.monotonic()
            if remain <= 0.0:
                return True
            time.sleep(min(0.05, remain))

    def request_command(self, action_index: int | None = None) -> str | None:
        with self._lock:
            if not self.latest_advice:
                return None
            # 同一盤面に対して既に送信済みなら、次の状態更新が返るまで二重送信をブロック
            if self._sent_state_version == self._state_version:
                return None
            cmd = self.latest_advice.best_command
            if action_index is not None:
                for c in self.latest_advice.candidates:
                    if c.action_index == action_index:
                        cmd = c.command
                        break
            if cmd:
                self._pending_command = cmd
                self._sent_state_version = self._state_version
                self._cmd_event.set()
            return cmd

    def request_raw_command(self, cmd: str) -> None:
        with self._lock:
            self._pending_command = cmd
            self._cmd_event.set()

    def pop_pending_command(self, timeout: float = 0.2) -> str | None:
        if not self._cmd_event.wait(timeout=timeout):
            return None
        with self._lock:
            cmd = self._pending_command
            self._pending_command = None
            self._cmd_event.clear()
            return cmd

    def get_payload(self) -> dict[str, Any]:
        with self._lock:
            if self.latest_advice is None:
                advice_dict: dict[str, Any] = {
                    "mode": "STEAM_COMM",
                    "in_game": False,
                    "in_battle": False,
                    "screen_state": "WAITING",
                    "act": 0,
                    "floor_num": 0,
                    "cur_hp": 0,
                    "max_hp": 1,
                    "gold": 0,
                    "ascension": 0,
                    "keys": {"red": False, "green": False, "blue": False},
                    "deck_size": 0,
                    "relic_count": 0,
                    "win_prob": None,
                    "expected_floor": None,
                    "battle_hp_ratio": None,
                    "best_command": None,
                    "best_action_index": None,
                    "headline": "CommunicationMod からの接続を待機しています...",
                    "candidates": [],
                    "state": {},
                }
            else:
                advice_dict = asdict(self.latest_advice)

            return {
                "advice": advice_dict,
                "history": self.history[-20:],
                "meta": {
                    "has_nn": self.has_nn,
                    "autoplay": self.autoplay,
                    "autoplay_delay_ms": self.autoplay_delay_ms,
                    "macro_delay_ms": self.macro_delay_ms,
                    "overlay_enabled": self.overlay_enabled,
                },
            }


class AdvisorRouter:
    """ソケット非依存の HTTP ルーティング処理（実サーバーと単体テストで共通利用）。"""

    def __init__(
        self,
        sim_session: LiveSimSession | None = None,
        comm_state: CommSharedState | None = None,
    ) -> None:
        if sim_session is None and comm_state is None:
            raise ValueError("sim_session または comm_state のいずれかを指定してください。")
        self.sim_session = sim_session
        self.comm_state = comm_state
        self.html_bytes = UI_HTML_PATH.read_bytes()

    def handle_get(self, path: str) -> tuple[int, str, bytes]:
        if path in ("/", "/index.html"):
            if self.comm_state is not None:
                self.comm_state.mark_client_seen()
            return 200, "text/html; charset=utf-8", self.html_bytes
        if path == "/api/state":
            if self.comm_state is not None:
                self.comm_state.mark_client_seen()
            payload = (
                self.sim_session.get_current_payload()
                if self.sim_session is not None
                else self.comm_state.get_payload()  # type: ignore[union-attr]
            )
            return 200, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return 404, "application/json; charset=utf-8", b'{"error":"not found"}'

    def handle_post(self, path: str, body: dict[str, Any]) -> tuple[int, str, bytes]:
        def _ok(payload: dict[str, Any]) -> tuple[int, str, bytes]:
            return 200, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8")

        if path == "/api/step":
            aidx = body.get("action_index")
            if self.sim_session is not None:
                return _ok(self.sim_session.step_action(aidx))
            assert self.comm_state is not None
            self.comm_state.request_command(aidx)
            return _ok(self.comm_state.get_payload())

        if path == "/api/step_multi" and self.sim_session is not None:
            return _ok(self.sim_session.step_multiple(int(body.get("count", 5))))

        if path == "/api/reset" and self.sim_session is not None:
            return _ok(
                self.sim_session.reset(
                    seed=int(body.get("seed", 800)),
                    ascension=int(body.get("ascension", 20)),
                    target_heart=bool(body.get("target_heart", True)),
                )
            )

        if path == "/api/autoplay" and self.comm_state is not None:
            enabled = bool(body["enabled"]) if "enabled" in body else None
            delay_ms = int(body["delay_ms"]) if "delay_ms" in body else None
            macro_delay_ms = int(body["macro_delay_ms"]) if "macro_delay_ms" in body else None
            overlay_enabled = bool(body["overlay_enabled"]) if "overlay_enabled" in body else None
            self.comm_state.set_autoplay(
                enabled=enabled,
                delay_ms=delay_ms,
                macro_delay_ms=macro_delay_ms,
                overlay_enabled=overlay_enabled,
            )
            return _ok(self.comm_state.get_payload())

        if path == "/api/refresh" and self.comm_state is not None:
            self.comm_state.request_raw_command("STATE")
            return _ok(self.comm_state.get_payload())

        return 400, "application/json; charset=utf-8", b'{"error":"unsupported endpoint"}'


def create_advisor_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    sim_session: LiveSimSession | None = None,
    comm_state: CommSharedState | None = None,
) -> ThreadingHTTPServer:
    """参謀 UI を提供する ThreadingHTTPServer インスタンスを生成する。"""
    router = AdvisorRouter(sim_session=sim_session, comm_state=comm_state)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # CommunicationMod モードで stdout/stderr を汚さないよう静かに処理
            return

        def _send_raw(self, status: int, content_type: str, raw: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            status, ctype, raw = router.handle_get(self.path)
            self._send_raw(status, ctype, raw)

        def do_POST(self) -> None:
            body = self._read_json()
            status, ctype, raw = router.handle_post(self.path, body)
            self._send_raw(status, ctype, raw)

    return ThreadingHTTPServer((host, port), Handler)
