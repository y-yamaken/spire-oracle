"""Phase 3 RL モジュール（ReplayBuffer / SelfPlay / Trainer / Dashboard）のユニットテスト。"""

from __future__ import annotations

from pathlib import Path

from spire_ai.rl.dashboard import export_training_dashboard
from spire_ai.rl.replay_buffer import ReplayBuffer
from spire_ai.rl.self_play import SelfPlayConfig, run_self_play_batch
from spire_ai.rl.trainer import TrainConfig, train_from_buffer


def test_replay_buffer_self_play_and_trainer_e2e(tmp_path: Path) -> None:
    """小規模な自己対戦 → リプレイバッファ保存/結合 → 学習 → ダッシュボード生成が一貫動作すること。"""
    buf = ReplayBuffer(tmp_path / "buffer", max_generations=3, max_samples=5000)

    sp_cfg = SelfPlayConfig(
        num_runs=6,
        start_seed=9000,
        workers=2,
        ascension_schedule=(0, 20),
        det=1,
        boss_det=2,
        lookahead=0,
        intra_beam=6,
        inter_beam=2,
    )
    samples, win, fl, bhp, bmask, rids, stats = run_self_play_batch(sp_cfg, evaluator=None, verbose=False)
    assert stats["runs"] == 6
    assert len(samples) > 10

    shard = buf.add_generation(1, samples, win, fl, bhp, bmask, rids)
    assert shard.exists()

    merged, info = buf.load_merged()
    assert info["total_samples"] == len(samples)
    assert info["unique_runs"] == 6

    ckpt_path = tmp_path / "cand.pt"
    train_cfg = TrainConfig(
        epochs=2,
        batch_size=32,
        patience=2,
        use_gpu_guard=False,
        device="cpu",
    )
    metrics = train_from_buffer(merged, ckpt_path, cfg=train_cfg, verbose=False)
    assert ckpt_path.exists()
    assert "val_loss" in metrics

    dash = export_training_dashboard(
        [
            {
                "iteration": 1,
                "buffer": info,
                "train": metrics,
                "arena": {
                    "a0_win_rate": 0.5,
                    "a0_avg_floor": 40.0,
                    "a20_win_rate": 0.0,
                    "a20_avg_floor": 22.0,
                    "score": 50.0,
                },
                "promoted": True,
            }
        ],
        tmp_path / "dashboard.html",
    )
    assert dash.exists()
    assert "Spire Oracle Expert Iteration" in dash.read_text(encoding="utf-8")
