"""Colab セッション上の Gumbel AlphaZero 学習成果物 (history / best_eval_64 / checkpoints) を非干渉 REST API で逐次回収するスクリプト。

ローカル PC の CPU/GPU 演算は一切行わず、ファイル転送のみを実行する。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def _download(colab_exe: str, session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    res = subprocess.run(
        [colab_exe, "download", "-s", session, remote_path, str(tmp_path)],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
        tmp_path.replace(local_path)
        return True
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Gumbel AlphaZero チェックポイント逐次回収")
    parser.add_argument("--session", type=str, default="spire-az")
    parser.add_argument("--remote-dir", type=str, default="/content/spire/runs/alphazero_v4")
    parser.add_argument("--local-dir", type=str, default="runs/alphazero_colab_v4")
    parser.add_argument("--best-ckpt-dst", type=str, default="checkpoints/alphazero_colab_best.pt")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    colab_exe = str(repo_root / ".venv" / "Scripts" / "colab.exe")
    local_dir = repo_root / args.local_dir
    rdir = args.remote_dir.rstrip("/")

    sess = subprocess.run([colab_exe, "sessions"], capture_output=True, text=True)
    if args.session not in (sess.stdout + sess.stderr):
        print(f"[Sync] Colab session '{args.session}' は既に終了しています。", flush=True)
        subprocess.run([colab_exe, "usage"])
        sys.exit(0)

    synced = []
    for fname in (
        "history.json",
        "best_eval_64.json",
        "high_budget_eval_64.json",
        "alphazero_best.pt",
        "alphazero_latest.pt",
        "elite_a20h.npz",
    ):
        if _download(colab_exe, args.session, f"{rdir}/{fname}", local_dir / fname):
            synced.append(fname)

    best_src = local_dir / "alphazero_best.pt"
    best_json = local_dir / "best_eval_64.json"
    v1_best_json = repo_root / "runs" / "alphazero_colab" / "best_eval_64.json"
    if best_src.exists() and best_json.exists():
        cand_meta = json.loads(best_json.read_text(encoding="utf-8")).get("arena_mcts", {})
        cand_key = (
            int(cand_meta.get("a20_wins", 0)),
            float(cand_meta.get("score", 0.0)),
            float(cand_meta.get("a20_avg_floor", 0.0)),
        )
        ref_key = (-1, -1.0, -1.0)
        if v1_best_json.exists():
            ref_meta = json.loads(v1_best_json.read_text(encoding="utf-8")).get("arena_mcts", {})
            ref_key = (
                int(ref_meta.get("a20_wins", 0)),
                float(ref_meta.get("score", 0.0)),
                float(ref_meta.get("a20_avg_floor", 0.0)),
            )
        dst = repo_root / args.best_ckpt_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        if cand_key >= ref_key or not dst.exists():
            dst.write_bytes(best_src.read_bytes())

    hist_p = local_dir / "history.json"
    summary = ""
    if hist_p.exists():
        hist = json.loads(hist_p.read_text(encoding="utf-8"))
        if hist:
            last = hist[-1]
            summary = f"latest_gen={last.get('gen')}, decisions={last.get('decisions', 0):,}"
    print(f"[Sync OK] files={synced} | {summary}", flush=True)


if __name__ == "__main__":
    main()
