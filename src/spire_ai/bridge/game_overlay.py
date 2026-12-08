"""Slay the Spire 実ゲーム画面上に AI の選択印を重ねる透過クリックスルー・オーバーレイ（Windows 専用）。

Python 標準ライブラリ（tkinter + ctypes）のみで動作し、追加依存は不要。
- Slay the Spire のクライアント領域に自動追従
- WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE により完全クリック透過＆フォーカス非奪取
- ゲームウィンドウが非表示・最小化中やオーバーレイ OFF 時は自動で隠れる
- 専用デーモンスレッドで独立動作し、例外が出ても CommunicationMod ブリッジ本体に影響しない
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import sys
import threading
import time
from typing import Any

from spire_ai.bridge.comm_advisor import OracleAdvice

logger = logging.getLogger("spire_oracle.overlay")


@dataclass(frozen=True)
class OverlayBox:
    """ゲームクライアント領域に対する正規化座標 (0.0〜1.0) のハイライト枠。"""

    x1: float
    y1: float
    x2: float
    y2: float
    tag: str
    color: str = "#fbbf24"  # 金色（AI 選択対象）
    tag_below: bool = False  # True ならタグを枠の下に表示（画面上端の見切れ防止）


@dataclass(frozen=True)
class OverlayLine:
    """マップの縦ガイド線など、補助線描画用の正規化座標。"""

    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "#fbbf24"
    dash: tuple[int, int] = (8, 6)


@dataclass(frozen=True)
class OverlayPayload:
    """オーバーレイに描画する 1 フレーム分の指示。"""

    title: str
    subtitle: str
    boxes: tuple[OverlayBox, ...]
    lines: tuple[OverlayLine, ...] = ()
    is_autoplay: bool = False
    delay_sec: float = 0.0
    updated_at: float = 0.0


# 左寄せの RoomEventDialog レイアウトを使うイベント ID 集合
_ROOM_DIALOG_EVENTS = frozenset({
    "Neow Event",
    "Mushrooms",
    "Masked Bandits",
    "Colosseum",
    "Dead Adventurer",
    "Mind Bloom",
})


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def compute_overlay_markers(
    advice: OracleAdvice,
    command: str | None = None,
    is_autoplay: bool = False,
    delay_sec: float = 0.0,
) -> OverlayPayload | None:
    """OracleAdvice と実行予定コマンドから、ゲーム画面上のオーバーレイ表示内容と枠座標を計算する。"""
    if not advice.in_game:
        return None
    cmd = (command or advice.best_command or "").strip()
    if not cmd:
        return None

    # 該当コマンドの候補詳細（ラベル・根拠）を取得
    cand_label = cmd
    cand_reason = ""
    for c in advice.candidates:
        if c.command == cmd:
            cand_label = c.label
            cand_reason = c.reason
            break

    st = advice.state if isinstance(advice.state, dict) else {}
    raw_screen = str(st.get("raw_screen_type", "")).upper()
    boxes: list[OverlayBox] = []
    lines: list[OverlayLine] = []

    prefix = "▶ AI 選択" if is_autoplay else "💡 AI 推奨"
    delay_note = f" ({delay_sec:.1f}s後)" if (is_autoplay and delay_sec >= 0.25) else ""
    title = f"{prefix}{delay_note}: {cand_label}"

    # 1. 戦闘画面 (NONE / HAND_SELECT)
    if advice.in_battle and isinstance(st.get("battle"), dict):
        battle = st["battle"]
        hand = battle.get("hand") or []
        monsters = battle.get("monsters") or []

        m_play = re.match(r"^PLAY\s+(\d+)(?:\s+(\d+))?$", cmd, re.IGNORECASE)
        m_pot = re.match(r"^POTION\s+use\s+(\d+)(?:\s+(\d+))?$", cmd, re.IGNORECASE)

        if m_play:
            h_idx = int(m_play.group(1)) - 1
            t_idx = int(m_play.group(2)) if m_play.group(2) is not None else None
            n_hand = max(1, len(hand))
            if 0 <= h_idx < n_hand:
                # Slay the Spire の手札領域（下部中央）を実測ベースでフィット
                card_w = min(0.105, 0.70 / max(n_hand, 1))
                total_w = card_w * n_hand
                start_x = 0.50 - total_w * 0.5
                cx = start_x + (h_idx + 0.5) * card_w
                hw = max(0.044, card_w * 0.48)
                boxes.append(
                    OverlayBox(
                        x1=_clamp01(cx - hw),
                        y1=0.785,
                        x2=_clamp01(cx + hw),
                        y2=0.992,
                        tag=f"▼ [{h_idx + 1}]",
                        color="#fbbf24",
                    )
                )
            if t_idx is not None:
                # 撃破済みモンスターのスロットも保持した元の配列位置を使って座標ズレを防止
                n_total = max(t_idx + 1, len(monsters))
                if n_total == 1:
                    mx = 0.735
                    box_hw, box_y1, box_y2 = 0.085, 0.42, 0.72
                elif n_total == 2:
                    mx = 0.650 if t_idx == 0 else 0.800
                    box_hw, box_y1, box_y2 = 0.075, 0.46, 0.72
                elif n_total == 3:
                    mx = (0.57, 0.71, 0.85)[min(t_idx, 2)]
                    box_hw, box_y1, box_y2 = 0.068, 0.46, 0.72
                else:
                    span = min(0.42, 0.13 * (n_total - 1))
                    mx = (0.70 - span * 0.5) + (span * t_idx / max(1, n_total - 1))
                    box_hw, box_y1, box_y2 = 0.064, 0.46, 0.72
                boxes.append(
                    OverlayBox(
                        x1=_clamp01(mx - box_hw),
                        y1=box_y1,
                        x2=_clamp01(mx + box_hw),
                        y2=box_y2,
                        tag="🎯 TARGET",
                        color="#f87171",
                    )
                )
        elif m_pot:
            p_slot = int(m_pot.group(1))
            # トップバーのゴールド右隣のポーションスロット実測座標
            px = 0.402 + p_slot * 0.032
            boxes.append(
                OverlayBox(
                    x1=_clamp01(px - 0.017),
                    y1=0.012,
                    x2=_clamp01(px + 0.017),
                    y2=0.068,
                    tag="▲ POTION",
                    color="#38bdf8",
                    tag_below=True,
                )
            )
        elif cmd.upper() == "END":
            boxes.append(
                OverlayBox(
                    x1=0.795,
                    y1=0.768,
                    x2=0.910,
                    y2=0.848,
                    tag="▶ END",
                    color="#38bdf8",
                )
            )

    # 2. カード報酬 (CARD_REWARD: 3択 / 4択 / SKIP)
    elif raw_screen == "CARD_REWARD":
        m_ch = re.match(r"^CHOOSE\s+(\d+)$", cmd, re.IGNORECASE)
        if m_ch:
            idx = int(m_ch.group(1))
            # Pick Card 候補数から総枚数を推定（通常 3 枚、Question Card 等で 4 枚）
            n_cards = sum(1 for c in advice.candidates if c.command.startswith("CHOOSE "))
            n_cards = max(idx + 1, min(5, n_cards or 3))
            step = 0.178 if n_cards <= 3 else (0.155 if n_cards == 4 else 0.135)
            start_x = 0.50 - step * (n_cards - 1) * 0.5
            cx = start_x + idx * step
            boxes.append(
                OverlayBox(
                    x1=_clamp01(cx - 0.078),
                    y1=0.29,
                    x2=_clamp01(cx + 0.078),
                    y2=0.73,
                    tag=f"▼ AI 選択 [{idx + 1}]",
                    color="#fbbf24",
                )
            )
        elif cmd.upper() in ("SKIP", "PROCEED"):
            boxes.append(
                OverlayBox(
                    x1=0.425,
                    y1=0.765,
                    x2=0.575,
                    y2=0.845,
                    tag="▶ SKIP",
                    color="#38bdf8",
                )
            )

    # 3. 戦闘後報酬リスト (COMBAT_REWARD)
    elif raw_screen == "COMBAT_REWARD":
        m_ch = re.match(r"^CHOOSE\s+(\d+)$", cmd, re.IGNORECASE)
        if m_ch:
            idx = int(m_ch.group(1))
            cy = 0.365 + idx * 0.092
            boxes.append(
                OverlayBox(
                    x1=0.375,
                    y1=_clamp01(cy - 0.040),
                    x2=0.625,
                    y2=_clamp01(cy + 0.040),
                    tag=f"▶ [{idx + 1}]",
                    color="#fbbf24",
                )
            )
        elif cmd.upper() == "PROCEED":
            boxes.append(
                OverlayBox(
                    x1=0.795,
                    y1=0.655,
                    x2=0.945,
                    y2=0.775,
                    tag="▶ PROCEED",
                    color="#38bdf8",
                )
            )

    # 4. ボスレリック (BOSS_REWARD: 逆三角形 3 択)
    elif raw_screen == "BOSS_REWARD":
        m_ch = re.match(r"^CHOOSE\s+(\d+)$", cmd, re.IGNORECASE)
        if m_ch:
            idx = int(m_ch.group(1))
            pos_map = {
                0: (0.42, 0.45),
                1: (0.58, 0.45),
                2: (0.50, 0.59),
            }
            cx, cy = pos_map.get(idx, (0.50, 0.50))
            boxes.append(
                OverlayBox(
                    x1=_clamp01(cx - 0.045),
                    y1=_clamp01(cy - 0.065),
                    x2=_clamp01(cx + 0.045),
                    y2=_clamp01(cy + 0.065),
                    tag=f"▼ AI [{idx + 1}]",
                    color="#fbbf24",
                )
            )
        elif cmd.upper() in ("SKIP", "PROCEED"):
            boxes.append(
                OverlayBox(
                    x1=0.795,
                    y1=0.655,
                    x2=0.945,
                    y2=0.775,
                    tag="▶ SKIP",
                    color="#38bdf8",
                )
            )

    # 5. イベント (EVENT: Neow等の部屋イベントは左寄せ、通常イラストイベントは右寄せ)
    elif raw_screen == "EVENT":
        m_ch = re.match(r"^CHOOSE\s+(\d+)$", cmd, re.IGNORECASE)
        if m_ch:
            idx = int(m_ch.group(1))
            event_id = str(st.get("event_id", ""))
            cur_room = str(st.get("cur_room", ""))
            is_room_dialog = (cur_room == "NeowRoom") or (event_id in _ROOM_DIALOG_EVENTS)

            # ロック済み(disabled)行を含む全行数と、choice_index の実際の表示行を計算
            ev_opts = st.get("event_options") or []
            if ev_opts:
                n_rows = len(ev_opts)
                row_idx = idx
                for r_i, opt in enumerate(ev_opts):
                    if opt.get("choice_index") == idx:
                        row_idx = r_i
                        break
            else:
                n_rows = sum(1 for c in advice.candidates if c.command.startswith("CHOOSE "))
                n_rows = max(idx + 1, min(6, n_rows or 1))
                row_idx = idx

            if is_room_dialog:
                # Neow 等の左寄せイベント実測座標
                x1, x2 = 0.092, 0.555
                y_bottom, step = 0.920, 0.073
            else:
                # 黄金の偶像等の右寄せイラストイベント実測座標
                x1, x2 = 0.425, 0.880
                y_bottom, step = 0.852, 0.076

            top_y = y_bottom - (n_rows - 1) * step
            cy = top_y + row_idx * step
            boxes.append(
                OverlayBox(
                    x1=x1,
                    y1=_clamp01(cy - 0.030),
                    x2=x2,
                    y2=_clamp01(cy + 0.030),
                    tag=f"▶ AI 選択肢 {idx + 1}",
                    color="#fbbf24",
                )
            )

    # 6. 焚き火 (REST: 2択は左右、3択は左右＋中央下、4択は2x2)
    elif raw_screen == "REST":
        m_ch = re.match(r"^CHOOSE\s+(\d+)$", cmd, re.IGNORECASE)
        if m_ch:
            idx = int(m_ch.group(1))
            n_opts = max(idx + 1, sum(1 for c in advice.candidates if c.command.startswith("CHOOSE ")))
            if n_opts <= 2:
                pos_list = [(0.415, 0.375), (0.585, 0.375)]
            elif n_opts == 3:
                pos_list = [(0.415, 0.375), (0.585, 0.375), (0.500, 0.605)]
            else:
                pos_list = [(0.415, 0.365), (0.585, 0.365), (0.415, 0.600), (0.585, 0.600)]
            cx, cy = pos_list[idx] if idx < len(pos_list) else (0.50, 0.45)
            boxes.append(
                OverlayBox(
                    x1=_clamp01(cx - 0.068),
                    y1=_clamp01(cy - 0.088),
                    x2=_clamp01(cx + 0.068),
                    y2=_clamp01(cy + 0.088),
                    tag="▼ AI 選択",
                    color="#fbbf24",
                )
            )

    # 7. マップ (MAP: 選択列の縦ガイドライン＋予測マス枠＋バナーガイド)
    elif raw_screen == "MAP":
        m_map = re.search(r"Map\s*\((\d+),(\d+)\)\s*(\S+)", cand_label)
        if m_map:
            mx_col = int(m_map.group(1))
            my_row = int(m_map.group(2))
            m_room = m_map.group(3)
            side = "左端" if mx_col <= 1 else ("やや左" if mx_col == 2 else ("中央" if mx_col == 3 else ("やや右" if mx_col == 4 else "右端")))
            title = f"{prefix}{delay_note}: マップ {side} (列 {mx_col + 1}/7, {my_row + 1}段目) [{m_room}]"
            # マップ 7 列 (0..6) の実測横位置: x ≈ 0.285 + col * 0.068
            # 縦位置は全 15 段 (0..14) の実測スクロールカーブで追従
            gx = _clamp01(0.285 + mx_col * 0.068)
            _MAP_ROW_Y = (
                0.78, 0.76, 0.72, 0.68, 0.66,
                0.64, 0.60, 0.56, 0.55, 0.55,
                0.50, 0.48, 0.44, 0.44, 0.415,
            )
            gy = _MAP_ROW_Y[max(0, min(my_row, len(_MAP_ROW_Y) - 1))]
            lines.append(OverlayLine(x1=gx, y1=0.18, x2=gx, y2=0.88, color="#fbbf24"))
            boxes.append(
                OverlayBox(
                    x1=_clamp01(gx - 0.036),
                    y1=_clamp01(gy - 0.052),
                    x2=_clamp01(gx + 0.036),
                    y2=_clamp01(gy + 0.052),
                    tag=f"▼ 列{mx_col + 1} [{m_room}]",
                    color="#fbbf24",
                )
            )
        elif "Boss" in cand_label:
            title = f"{prefix}{delay_note}: ボスへ進む"
            boxes.append(
                OverlayBox(
                    x1=0.40,
                    y1=0.18,
                    x2=0.60,
                    y2=0.44,
                    tag="▲ BOSS",
                    color="#f87171",
                    tag_below=True,
                )
            )

    # 8. ショップ画面 (SHOP_SCREEN: 上段カード5 / 下段無色2 / レリック3 / ポーション3 / 除去 / 立ち去る)
    elif raw_screen == "SHOP_SCREEN":
        shop_slots = st.get("shop_slots") if isinstance(st.get("shop_slots"), dict) else {}
        slot_info = shop_slots.get(cmd.upper()) or shop_slots.get(cmd)
        if isinstance(slot_info, dict):
            kind = str(slot_info.get("kind", ""))
            slot = int(slot_info.get("slot", 0))
            if kind == "purge":
                boxes.append(
                    OverlayBox(x1=0.745, y1=0.550, x2=0.885, y2=0.880, tag="▼ カード除去", color="#fbbf24")
                )
            elif kind == "card":
                if slot < 5:
                    cx = 0.215 + slot * 0.150
                    boxes.append(
                        OverlayBox(
                            x1=_clamp01(cx - 0.068), y1=0.165, x2=_clamp01(cx + 0.068), y2=0.505,
                            tag="▼ 購入", color="#fbbf24",
                        )
                    )
                else:
                    cx = 0.215 + (slot - 5) * 0.150
                    boxes.append(
                        OverlayBox(
                            x1=_clamp01(cx - 0.068), y1=0.545, x2=_clamp01(cx + 0.068), y2=0.885,
                            tag="▼ 購入", color="#fbbf24",
                        )
                    )
            elif kind == "relic":
                cx = 0.520 + min(slot, 2) * 0.078
                boxes.append(
                    OverlayBox(
                        x1=_clamp01(cx - 0.036), y1=0.600, x2=_clamp01(cx + 0.036), y2=0.720,
                        tag="▼ レリック", color="#fbbf24",
                    )
                )
            elif kind == "potion":
                cx = 0.520 + min(slot, 2) * 0.078
                boxes.append(
                    OverlayBox(
                        x1=_clamp01(cx - 0.036), y1=0.780, x2=_clamp01(cx + 0.036), y2=0.890,
                        tag="▼ ポーション", color="#fbbf24",
                    )
                )
        elif cmd.upper() in ("LEAVE", "CANCEL", "PROCEED"):
            boxes.append(
                OverlayBox(x1=0.005, y1=0.795, x2=0.145, y2=0.870, tag="▶ 立ち去る", color="#38bdf8")
            )

    # 9. CONFIRM（青決定ボタン） / PROCEED（赤進む矢印） 共通ボタン
    if not boxes and cmd.upper() == "CONFIRM":
        boxes.append(
            OverlayBox(
                x1=0.855,
                y1=0.795,
                x2=0.995,
                y2=0.865,
                tag="▶ CONFIRM",
                color="#38bdf8",
            )
        )
    elif not boxes and cmd.upper() == "PROCEED":
        boxes.append(
            OverlayBox(
                x1=0.795,
                y1=0.655,
                x2=0.945,
                y2=0.775,
                tag="▶ PROCEED",
                color="#38bdf8",
            )
        )

    subtitle = cand_reason if len(cand_reason) <= 95 else (cand_reason[:92] + "...")
    return OverlayPayload(
        title=title,
        subtitle=subtitle,
        boxes=tuple(boxes),
        lines=tuple(lines),
        is_autoplay=is_autoplay,
        delay_sec=delay_sec,
        updated_at=time.monotonic(),
    )


def _find_sts_client_rect() -> tuple[int, int, int, int] | None:
    """Slay the Spire ウィンドウのクライアント領域 (left, top, width, height) を取得する（Windows 専用）。"""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        target_hwnd: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
            if "Slay the Spire" in title and "Oracle" not in title:
                target_hwnd.append(hwnd)
                return False
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not target_hwnd:
            return None

        hwnd = target_hwnd[0]
        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w < 200 or h < 150:
            return None
        pt = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None
        return (int(pt.x), int(pt.y), int(w), int(h))
    except Exception:
        return None


class GameOverlay:
    """Slay the Spire ウィンドウ上に追従するクリック透過オーバーレイ HUD。"""

    TRANSPARENT_KEY = "#010203"

    def __init__(self, enabled: bool = True) -> None:
        self._lock = threading.Lock()
        self._enabled = enabled
        self._payload: OverlayPayload | None = None
        self._dirty = True
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            self._dirty = True

    def update(self, payload: OverlayPayload | None) -> None:
        with self._lock:
            self._payload = payload
            self._dirty = True

    def clear(self) -> None:
        self.update(None)

    def start(self) -> None:
        if sys.platform != "win32":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="SpireOverlay", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=1.5)
        self._thread = None

    def _apply_clickthrough_style(self, hwnd: int) -> None:
        """Win32 拡張スタイルで完全クリック透過・フォーカス非奪取・タスクバー非表示にする。"""
        import ctypes

        user32 = ctypes.windll.user32
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(
            hwnd,
            GWL_EXSTYLE,
            style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        )

    def _run_loop(self) -> None:
        try:
            import ctypes
            import tkinter as tk

            # 高 DPI 環境でも GetClientRect と座標系を一致させる
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass

            root = tk.Tk()
            root.withdraw()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-transparentcolor", self.TRANSPARENT_KEY)
            root.configure(bg=self.TRANSPARENT_KEY)

            canvas = tk.Canvas(
                root,
                bg=self.TRANSPARENT_KEY,
                highlightthickness=0,
                bd=0,
            )
            canvas.pack(fill="both", expand=True)

            root.update_idletasks()
            hwnd = int(root.winfo_id())
            # Tk トップレベルは winfo_id() の親 (GetParent) が実ウィンドウハンドルになることがある
            parent_hwnd = ctypes.windll.user32.GetParent(hwnd)
            self._apply_clickthrough_style(parent_hwnd if parent_hwnd else hwnd)

            last_rect: tuple[int, int, int, int] | None = None
            is_visible = False

            def _redraw(payload: OverlayPayload, w: int, h: int) -> None:
                canvas.delete("all")
                # 0. マップ列ガイド等の補助線
                for ln in payload.lines:
                    lx1 = int(ln.x1 * w)
                    ly1 = int(ln.y1 * h)
                    lx2 = int(ln.x2 * w)
                    ly2 = int(ln.y2 * h)
                    canvas.create_line(lx1, ly1, lx2, ly2, fill="#0f172a", width=5, dash=ln.dash)
                    canvas.create_line(lx1, ly1, lx2, ly2, fill=ln.color, width=2, dash=ln.dash)

                # 1. 選択対象のハイライト枠＆マーカー
                for box in payload.boxes:
                    x1 = int(box.x1 * w)
                    y1 = int(box.y1 * h)
                    x2 = int(box.x2 * w)
                    y2 = int(box.y2 * h)
                    # 外側黒縁＋内側カラー枠で明るい背景でも暗い背景でも視認性を確保
                    canvas.create_rectangle(x1 - 2, y1 - 2, x2 + 2, y2 + 2, outline="#0f172a", width=6)
                    canvas.create_rectangle(x1, y1, x2, y2, outline=box.color, width=4)

                    if box.tag:
                        tx = (x1 + x2) // 2
                        ty = min(h - 20, y2 + 18) if box.tag_below else max(24, y1 - 18)
                        tw = max(76, len(box.tag) * 11 + 18)
                        canvas.create_rectangle(
                            tx - tw // 2, ty - 14, tx + tw // 2, ty + 14,
                            fill="#0f172a", outline=box.color, width=2,
                        )
                        canvas.create_text(
                            tx, ty,
                            text=box.tag,
                            fill=box.color,
                            font=("Yu Gothic UI", 11, "bold"),
                        )

                # 2. 上部中央の小型 HUD バナー（ゲーム上部の HP/Gold バーを避けた位置）
                bw = min(int(w * 0.56), 760)
                bh = 58 if payload.subtitle else 38
                bx1 = (w - bw) // 2
                by1 = int(h * 0.085)
                bx2 = bx1 + bw
                by2 = by1 + bh
                border_col = "#fbbf24" if payload.is_autoplay else "#38bdf8"
                canvas.create_rectangle(bx1, by1, bx2, by2, fill="#0b1220", outline=border_col, width=2)
                canvas.create_text(
                    bx1 + 14,
                    by1 + (18 if payload.subtitle else bh // 2),
                    text=payload.title,
                    anchor="w",
                    fill="#fef3c7" if payload.is_autoplay else "#e0f2fe",
                    font=("Yu Gothic UI", 12, "bold"),
                )
                if payload.subtitle:
                    canvas.create_text(
                        bx1 + 14,
                        by1 + 41,
                        text=payload.subtitle,
                        anchor="w",
                        fill="#93c5fd",
                        font=("Yu Gothic UI", 9),
                    )

            def _tick() -> None:
                nonlocal last_rect, is_visible
                if self._stop_event.is_set():
                    try:
                        root.quit()
                    except Exception:
                        pass
                    return

                with self._lock:
                    enabled = self._enabled
                    payload = self._payload
                    dirty = self._dirty
                    self._dirty = False

                rect = _find_sts_client_rect() if (enabled and payload is not None) else None
                if not enabled or payload is None or rect is None:
                    if is_visible:
                        root.withdraw()
                        is_visible = False
                    root.after(120, _tick)
                    return

                x, y, w, h = rect
                if rect != last_rect:
                    root.geometry(f"{w}x{h}+{x}+{y}")
                    last_rect = rect
                    dirty = True

                if not is_visible:
                    root.deiconify()
                    root.attributes("-topmost", True)
                    is_visible = True
                    dirty = True

                if dirty:
                    _redraw(payload, w, h)

                root.after(60, _tick)

            root.after(50, _tick)
            root.mainloop()
            # Tk オブジェクトは必ず生成スレッド内で破棄・参照解除する（Tcl_AsyncDelete 防止）
            try:
                canvas.destroy()
            except Exception:
                pass
            try:
                root.destroy()
            except Exception:
                pass
            canvas = None
            root = None
        except Exception as exc:
            logger.warning("ゲームオーバーレイを終了しました（ブリッジ本体は継続）: %s", exc)
