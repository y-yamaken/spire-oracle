"""Spire Oracle リアルタイム参謀 UI & Steam CommunicationMod ブリッジ統合起動 CLI。

使い方:
  1. ライブシミュレーター参謀 UI（今すぐブラウザで体験）:
     python scripts/run_advisor.py --mode sim --port 8765

  2. Steam 版 Slay the Spire (CommunicationMod) 連携モード:
     config.properties にスラッシュ表記で指定:
     command=D:/git/slay-the-spire-ai-play/.venv/Scripts/python.exe D:/git/slay-the-spire-ai-play/scripts/run_advisor.py --mode comm --port 8765
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import threading
import time
import traceback
import webbrowser

# CommunicationMod から任意の作業ディレクトリ・PYTHONPATH 未設定で起動されても動作するよう解決
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spire_ai.bridge.comm_advisor import CommAdvisor
from spire_ai.bridge.game_overlay import GameOverlay, compute_overlay_markers
from spire_ai.bridge.sim_session import LiveSimSession
from spire_ai.bridge.trace_logger import CommTraceLogger
from spire_ai.bridge.web_server import (
    CommSharedState,
    compute_autoplay_delay_sec,
    create_advisor_server,
)
from spire_ai.nn.inference import OracleEvaluator


def _setup_comm_logger() -> logging.Logger:
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "comm_bridge.log"

    logger = logging.getLogger("spire_oracle.comm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    return logger


def _resolve_checkpoint(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def run_sim_mode(args: argparse.Namespace) -> None:
    ckpt = _resolve_checkpoint(args.checkpoint)
    session = LiveSimSession(
        checkpoint_path=ckpt,
        seed=args.seed,
        ascension=args.ascension,
        target_heart=args.heart,
        det=args.det,
        lookahead=args.lookahead,
    )
    server = create_advisor_server(host=args.host, port=args.port, sim_session=session)
    url = f"http://{args.host}:{args.port}"
    print("=== Spire Oracle リアルタイム参謀 UI (LIVE SIM モード) ===")
    print(f"URL: {url}")
    print(f"モデル: {ckpt} (loaded={session.evaluator is not None})")
    print("終了するには Ctrl+C を押してください。")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _decode_comm_line(raw: bytes) -> str:
    """CommunicationMod からの 1 行バイト列を UTF-8 / CP932(Shift-JIS) 自動判定でデコードする。"""
    try:
        return raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return raw.decode("cp932", errors="replace").strip()


def run_comm_mode(args: argparse.Namespace) -> None:
    """CommunicationMod と stdin/stdout JSON で通信しつつ、参謀 Web UI を同時起動する。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    logger = _setup_comm_logger()
    logger.info("=== Spire Oracle CommunicationMod Bridge 起動 ===")
    logger.info("cwd=%s, python=%s, port=%s", Path.cwd(), sys.executable, args.port)

    trace_dir = Path(args.trace_dir)
    if not trace_dir.is_absolute():
        trace_dir = REPO_ROOT / trace_dir
    trace_logger = CommTraceLogger(trace_dir=trace_dir, enabled=(not args.no_trace))
    if trace_logger.path is not None:
        logger.info("実機トレースログ出力先: %s", trace_logger.path)

    try:
        ckpt = _resolve_checkpoint(args.checkpoint)
        evaluator = OracleEvaluator.from_checkpoint(ckpt, device="cpu") if ckpt.exists() else None
        logger.info("checkpoint=%s (loaded=%s)", ckpt, evaluator is not None)

        advisor = CommAdvisor(evaluator=evaluator, target_heart=args.heart)
        overlay = GameOverlay(enabled=(not args.no_overlay))
        overlay.start()
        shared = CommSharedState(
            has_nn=(evaluator is not None),
            autoplay=args.autoplay,
            autoplay_delay_ms=args.autoplay_delay,
            macro_delay_ms=args.macro_delay,
            overlay_enabled=(not args.no_overlay),
            on_overlay_toggle=overlay.set_enabled,
        )

        server = create_advisor_server(host=args.host, port=args.port, comm_state=shared)
        t_web = threading.Thread(target=server.serve_forever, daemon=True)
        t_web.start()

        url = f"http://{args.host}:{args.port}"
        logger.info("参謀 Web UI 起動完了: %s", url)
        if not args.no_browser:
            def _open_browser_if_needed() -> None:
                # 既存の Chrome タブが開いたままなら 1〜2 秒以内に /api/state へ自動再接続してくるため新規タブを抑止
                if shared.wait_for_client(timeout=2.2):
                    logger.info("既存の参謀 UI タブからの再接続を検知したため、新規タブの自動オープンをスキップしました")
                    return
                webbrowser.open(url)
                logger.info("既存タブ未検知のため参謀 UI をブラウザで開きました: %s", url)

            threading.Thread(target=_open_browser_if_needed, daemon=True).start()

        stdout_lock = threading.Lock()

        def send_comm_line(text: str) -> None:
            with stdout_lock:
                sys.stdout.write(text + "\n")
                sys.stdout.flush()

        # CommunicationMod プロトコル: 起動完了を "ready" で通知
        send_comm_line("ready")
        logger.info("CommunicationMod へ 'ready' 送信完了")

        stop_event = threading.Event()

        # Web UI からの即時コマンド送信（1手任せる・候補クリック・STATE再取得・Autoplay ON）
        def command_sender_loop() -> None:
            while not stop_event.is_set():
                cmd = shared.pop_pending_command(timeout=0.1)
                if cmd:
                    shared.record_sent_command(cmd, shared.latest_advice)
                    trace_logger.record_ui_command(cmd, shared.latest_advice)
                    send_comm_line(cmd)
                    logger.info("UI経由送信コマンド: %s", cmd)

        t_sender = threading.Thread(target=command_sender_loop, daemon=True)
        t_sender.start()

        msg_count = 0
        consecutive_comm_errors = 0
        prev_raw_screen: str | None = None
        for raw_line in sys.stdin.buffer:
            line = _decode_comm_line(raw_line)
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("JSON パース失敗: %s", exc)
                trace_logger.record_parse_error(line, str(exc))
                continue

            msg_count += 1

            # CommunicationMod のコマンド拒否エラー応答（game_state なし）は MAIN_MENU で上書きせず STATE で再同期する
            if msg.get("error") and not msg.get("game_state"):
                err_str = str(msg.get("error"))
                logger.warning("CommunicationMod エラー応答: %s", err_str)
                sent_resync: str | None = None
                if msg.get("ready_for_command", False) and consecutive_comm_errors < 2:
                    consecutive_comm_errors += 1
                    sent_resync = "STATE"
                    send_comm_line("STATE")
                    logger.info("エラー復帰のため STATE を自動送信しました (%d/2)", consecutive_comm_errors)
                trace_logger.record_state(
                    msg_num=msg_count,
                    raw_msg=msg,
                    advice=shared.latest_advice,
                    elapsed_ms=0.0,
                    sent_command=sent_resync,
                    send_source="error_resync" if sent_resync else None,
                    error=err_str,
                )
                continue

            consecutive_comm_errors = 0
            t0 = time.perf_counter()
            try:
                advice = advisor.advise(msg)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                shared.update_advice(advice)
            except Exception:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                tb = traceback.format_exc()
                logger.error("msg#%d 解析中にエラー（継続します）:\n%s", msg_count, tb)
                trace_logger.record_state(
                    msg_num=msg_count,
                    raw_msg=msg,
                    advice=None,
                    elapsed_ms=elapsed_ms,
                    error=tb,
                )
                continue

            if msg_count <= 5 or msg_count % 20 == 0:
                logger.info(
                    "msg#%d in_game=%s screen=%s floor=%s best=%s",
                    msg_count,
                    advice.in_game,
                    advice.screen_state,
                    advice.floor_num,
                    advice.best_command,
                )

            ready_for_cmd = bool(msg.get("ready_for_command", False))
            cur_raw_screen = str((advice.state or {}).get("raw_screen_type", "")).upper()
            sent_cmd: str | None = None
            send_src: str | None = None
            if ready_for_cmd and shared.autoplay and advice.best_command:
                expected_ver = shared.get_state_version()
                delay_sec = compute_autoplay_delay_sec(
                    advice=advice,
                    user_delay_ms=shared.autoplay_delay_ms,
                    prev_raw_screen=prev_raw_screen,
                    macro_delay_ms=shared.macro_delay_ms,
                )
                overlay.update(
                    compute_overlay_markers(
                        advice=advice,
                        command=advice.best_command,
                        is_autoplay=True,
                        delay_sec=delay_sec,
                    )
                )
                if delay_sec > 0.0:
                    logger.info(
                        "自動プレイ待機 %.2fs (screen=%s, prev=%s, battle=%dms, macro=%dms)",
                        delay_sec,
                        cur_raw_screen,
                        prev_raw_screen,
                        shared.autoplay_delay_ms,
                        shared.macro_delay_ms,
                    )
                if shared.wait_for_autoplay_send(expected_ver, delay_sec, stop_event=stop_event):
                    sent_cmd = advice.best_command
                    send_src = "autoplay"
                    shared.record_sent_command(sent_cmd, advice)
                    send_comm_line(sent_cmd)
                    logger.info("自動プレイ送信コマンド: %s", sent_cmd)
                else:
                    logger.info("自動プレイ待機中に中断されました (screen=%s)", cur_raw_screen)
            elif advice.in_game and advice.best_command:
                overlay.update(
                    compute_overlay_markers(
                        advice=advice,
                        command=advice.best_command,
                        is_autoplay=False,
                        delay_sec=0.0,
                    )
                )
            else:
                overlay.clear()

            if advice.in_game:
                prev_raw_screen = cur_raw_screen

            trace_logger.record_state(
                msg_num=msg_count,
                raw_msg=msg,
                advice=advice,
                elapsed_ms=elapsed_ms,
                sent_command=sent_cmd,
                send_source=send_src,
                fallback_reason=advisor.last_fallback_reason,
            )
    except Exception:
        logger.error("致命的エラーが発生しました:\n%s", traceback.format_exc())
        raise
    finally:
        logger.info("CommunicationMod Bridge 終了")
        trace_logger.close()
        try:
            overlay.stop()
        except Exception:
            pass
        try:
            stop_event.set()
            server.shutdown()
            server.server_close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Spire Oracle リアルタイム参謀 UI / Steam ブリッジ")
    parser.add_argument("--mode", choices=["sim", "comm"], default="sim", help="sim=シミュレーターデモ / comm=Steam連携")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web UI ホスト")
    parser.add_argument("--port", type=int, default=8765, help="Web UI ポート")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/oracle_best.pt", help="学習済み NN パス")
    parser.add_argument("--seed", type=int, default=800, help="[sim] 初期シード")
    parser.add_argument("--ascension", type=int, default=20, help="[sim] アセンション")
    parser.add_argument("--heart", action="store_true", default=True, help="心臓ルートを有効化")
    parser.add_argument("--det", type=int, default=6, help="[sim] 戦闘決定化ワールド数")
    parser.add_argument("--lookahead", type=int, default=1, help="[sim] 先読みターン数")
    parser.add_argument("--autoplay", action="store_true", help="[comm] 起動時から自動プレイを有効化")
    parser.add_argument(
        "--autoplay-delay",
        type=int,
        default=0,
        help="[comm] 自動プレイ時の戦闘中操作間ウェイト（ミリ秒、例: 400）",
    )
    parser.add_argument(
        "--macro-delay",
        type=int,
        default=1200,
        help="[comm] 自動プレイ時の非戦闘（報酬・マップ・イベント・ショップ等）ウェイト（ミリ秒、既定: 1200）",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="[comm] ゲーム画面上の選択印オーバーレイを初期状態で無効化",
    )
    parser.add_argument("--trace-dir", type=str, default="logs/traces", help="[comm] 実機トレース JSONL の保存ディレクトリ")
    parser.add_argument("--no-trace", action="store_true", help="[comm] 実機トレース JSONL 出力を無効化")
    parser.add_argument("--no-browser", action="store_true", help="起動時にブラウザを自動で開かない")
    args = parser.parse_args()

    if args.mode == "sim":
        run_sim_mode(args)
    else:
        run_comm_mode(args)


if __name__ == "__main__":
    main()
