"""Steam 実ゲーム トレースログ（JSONL）自動診断＆リプレイ比較 CLI。

使い方:
  # 最新のトレースを自動診断（エラー・フォールバック・ループ疑い・不審なENDを抽出）
  python scripts/analyze_comm_trace.py

  # 指定ファイルを診断＋最新の CommAdvisor で全盤面リプレイ比較
  python scripts/analyze_comm_trace.py logs/traces/comm_trace_20261208_023000.jsonl --replay
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spire_ai.bridge.comm_advisor import CommAdvisor
from spire_ai.nn.inference import OracleEvaluator


def find_latest_trace(trace_dir: Path) -> Path | None:
    if not trace_dir.exists():
        return None
    files = sorted(trace_dir.glob("comm_trace_*.jsonl"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def load_trace_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                records.append({"event": "corrupt_line", "line_no": line_no, "error": str(exc)})
    return records


def analyze_trace(
    records: list[dict[str, Any]],
    replay: bool = False,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """トレースレコード一覧を解析し、異常・フォールバック・ループ・リプレイ差分を構造化返却する。"""
    state_recs = [r for r in records if r.get("event") == "state"]
    errors = [r for r in records if r.get("event") in ("parse_error", "advise_error", "corrupt_line")]
    ui_cmds = [r for r in records if r.get("event") == "ui_command"]

    max_floor = max((int(r.get("floor_num") or 0) for r in state_recs), default=0)
    battle_recs = [r for r in state_recs if r.get("in_battle") and r.get("screen_state") == "BATTLE"]
    cpp_used = sum(1 for r in battle_recs if r.get("used_cpp_search") is True)
    fallbacks = [r for r in battle_recs if r.get("used_cpp_search") is False]

    elapsed_list = [float(r.get("elapsed_ms", 0.0)) for r in state_recs if r.get("elapsed_ms") is not None]
    avg_ms = (sum(elapsed_list) / len(elapsed_list)) if elapsed_list else 0.0
    max_ms = max(elapsed_list) if elapsed_list else 0.0

    # 1. 同一フロア・同一画面・同一推奨ラベルでの同一コマンド連続送信ループ疑い検知
    loop_warnings: list[dict[str, Any]] = []
    streak_key: tuple[Any, Any, Any, Any] | None = None
    streak_count = 0
    for r in state_recs:
        cmd = r.get("sent_command") or r.get("best_command")
        if not cmd or not r.get("ready_for_command"):
            continue
        # 戦闘中の PLAY / END は正常に繰り返されるため非戦闘画面のみチェック
        if r.get("in_battle"):
            streak_key = None
            streak_count = 0
            continue
        top_label = ""
        cands = r.get("top_candidates") or []
        if cands:
            top_label = str(cands[0].get("label", ""))
        key = (r.get("floor_num"), r.get("screen_state"), cmd, top_label)
        if key == streak_key:
            streak_count += 1
            if streak_count == 3:
                loop_warnings.append(
                    {
                        "seq": r.get("seq"),
                        "floor": r.get("floor_num"),
                        "screen": r.get("screen_state"),
                        "command": f"{cmd} ({top_label})",
                    }
                )
        else:
            streak_key = key
            streak_count = 1

    # 2. エナジー余剰かつプレイ可能カードがあるのに END を推奨した場面を抽出
    suspicious_ends: list[dict[str, Any]] = []
    for r in battle_recs:
        if r.get("best_command") != "END" or not r.get("ready_for_command"):
            continue
        raw = r.get("raw_msg") or {}
        gs = raw.get("game_state") or {}
        combat = gs.get("combat_state") or {}
        player = combat.get("player") or {}
        energy = int(player.get("energy", 0))
        hand = combat.get("hand") or []
        playable_cards = [
            str(c.get("id", c.get("name", "?")))
            for c in hand
            if bool(c.get("is_playable", False)) and str(c.get("type", "")).upper() in ("ATTACK", "SKILL", "POWER")
        ]
        if energy > 0 and playable_cards:
            suspicious_ends.append(
                {
                    "seq": r.get("seq"),
                    "floor": r.get("floor_num"),
                    "turn": combat.get("turn", 0),
                    "energy": energy,
                    "playable_cards": playable_cards,
                    "headline": r.get("headline"),
                }
            )

    # 3. リプレイ比較（最新版 CommAdvisor で全 ready 状態を再評価）
    replay_diffs: list[dict[str, Any]] = []
    if replay:
        evaluator = (
            OracleEvaluator.from_checkpoint(checkpoint, device="cpu")
            if checkpoint is not None and checkpoint.exists()
            else None
        )
        advisor = CommAdvisor(evaluator=evaluator, target_heart=True)
        for r in state_recs:
            raw_msg = r.get("raw_msg")
            if not isinstance(raw_msg, dict) or not r.get("in_game"):
                continue
            new_adv = advisor.advise(raw_msg)
            old_cmd = r.get("best_command")
            new_cmd = new_adv.best_command
            if old_cmd != new_cmd:
                replay_diffs.append(
                    {
                        "seq": r.get("seq"),
                        "floor": r.get("floor_num"),
                        "screen": r.get("screen_state"),
                        "old_command": old_cmd,
                        "new_command": new_cmd,
                        "old_headline": r.get("headline"),
                        "new_headline": new_adv.headline,
                    }
                )

    fallback_reasons = Counter(str(r.get("fallback_note") or "unknown") for r in fallbacks)

    return {
        "total_records": len(records),
        "state_records": len(state_recs),
        "ui_commands": len(ui_cmds),
        "max_floor": max_floor,
        "battle_records": len(battle_recs),
        "cpp_search_count": cpp_used,
        "fallback_count": len(fallbacks),
        "fallback_reasons": dict(fallback_reasons),
        "avg_elapsed_ms": round(avg_ms, 2),
        "max_elapsed_ms": round(max_ms, 2),
        "errors": errors,
        "fallbacks": fallbacks,
        "loop_warnings": loop_warnings,
        "suspicious_ends": suspicious_ends,
        "replay_diffs": replay_diffs,
    }


def print_report(path: Path, summary: dict[str, Any], replay: bool) -> None:
    print("=" * 72)
    print(f"実機トレース診断レポート: {path}")
    print("=" * 72)
    print(f"  総レコード数         : {summary['total_records']} (状態={summary['state_records']}, UI操作={summary['ui_commands']})")
    print(f"  最高到達フロア       : Floor {summary['max_floor']}")
    print(f"  解析時間             : 平均 {summary['avg_elapsed_ms']:.1f}ms / 最大 {summary['max_elapsed_ms']:.1f}ms")
    b_cnt = summary["battle_records"]
    cpp_rate = (summary["cpp_search_count"] / b_cnt * 100.0) if b_cnt > 0 else 0.0
    print(f"  戦闘 C++先読み稼働率 : {summary['cpp_search_count']}/{b_cnt} ({cpp_rate:.1f}%) / フォールバック {summary['fallback_count']} 件")
    print(f"  エラー件数           : {len(summary['errors'])} 件")
    print(f"  ループ疑い           : {len(summary['loop_warnings'])} 件")
    print(f"  余剰エナジーEND      : {len(summary['suspicious_ends'])} 件")

    if summary["errors"]:
        print("\n[エラー一覧（先頭5件）]")
        for e in summary["errors"][:5]:
            print(f"  - seq={e.get('seq')} event={e.get('event')}: {str(e.get('error', ''))[:160]}")

    if summary["fallbacks"]:
        print("\n[C++探索フォールバック理由]")
        for reason, cnt in summary["fallback_reasons"].items():
            print(f"  - ({cnt}回) {reason}")
        for fb in summary["fallbacks"][:5]:
            print(f"    例: seq={fb.get('seq')} F{fb.get('floor_num')} best={fb.get('best_command')} note={fb.get('fallback_note')}")

    if summary["loop_warnings"]:
        print("\n[非戦闘ループ疑い]")
        for lw in summary["loop_warnings"][:10]:
            print(f"  - seq={lw['seq']} F{lw['floor']} {lw['screen']} cmd={lw['command']}")

    if summary["suspicious_ends"]:
        print("\n[余剰エナジーあり END（先頭10件）]")
        for se in summary["suspicious_ends"][:10]:
            print(
                f"  - seq={se['seq']} F{se['floor']} T{se['turn']} En={se['energy']} "
                f"playable={se['playable_cards']} | {se['headline']}"
            )

    if replay:
        diffs = summary["replay_diffs"]
        print(f"\n[最新版 CommAdvisor リプレイ差分: {len(diffs)} 件]")
        for d in diffs[:15]:
            print(
                f"  - seq={d['seq']} F{d['floor']} {d['screen']}: "
                f"旧={d['old_command']} -> 新={d['new_command']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Steam 実ゲームトレースログ（JSONL）自動診断＆リプレイ比較")
    parser.add_argument("trace_file", nargs="?", default=None, help="JSONL ファイルパス（省略時は最新ファイルを自動選択）")
    parser.add_argument("--trace-dir", type=str, default="logs/traces", help="トレースディレクトリ")
    parser.add_argument("--replay", action="store_true", help="最新の CommAdvisor で全盤面をリプレイし判断差分を抽出")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/oracle_best.pt", help="リプレイ時に使用する NN チェックポイント")
    args = parser.parse_args()

    if args.trace_file:
        path = Path(args.trace_file)
    else:
        tdir = Path(args.trace_dir)
        if not tdir.is_absolute():
            tdir = REPO_ROOT / tdir
        found = find_latest_trace(tdir)
        if found is None:
            print(f"トレースファイルが見つかりません: {tdir}")
            sys.exit(1)
        path = found

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = REPO_ROOT / ckpt

    records = load_trace_records(path)
    summary = analyze_trace(records, replay=args.replay, checkpoint=ckpt)
    print_report(path, summary, replay=args.replay)


if __name__ == "__main__":
    main()
