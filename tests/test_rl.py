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


def test_replay_buffer_retains_elite_victory_runs_across_generations(tmp_path: Path) -> None:
    """古い通常シャードが世代上限で押し出されても、過去の勝利・高到達ランがエリートプールから保持されること。"""
    from spire_ai.env import SpireEnvironment
    from spire_ai.nn.encoder import StateEncoder

    buf = ReplayBuffer(tmp_path / "elite_buf", max_generations=1, max_samples=5000, max_elite_samples=2000)
    enc = StateEncoder(version=3)
    s = enc.encode(SpireEnvironment("IRONCLAD", seed=1, ascension=20).get_state())

    # Gen 1: ラン0（勝利）+ ラン1（低フロア敗北）
    buf.add_generation(
        iteration=1,
        samples=[s, s, s, s],
        target_win=[1.0, 1.0, 0.0, 0.0],
        target_floor=[1.0, 1.0, 0.15, 0.15],
        target_battle_hp=[0.8, 0.8, 0.0, 0.0],
        battle_mask=[1.0, 0.0, 1.0, 0.0],
        run_ids=[0, 0, 1, 1],
    )
    # Gen 2: ラン0（低フロア敗北のみ）。max_generations=1 なので通常シャードは Gen 2 のみになる
    buf.add_generation(
        iteration=2,
        samples=[s, s],
        target_win=[0.0, 0.0],
        target_floor=[0.20, 0.20],
        target_battle_hp=[0.0, 0.0],
        battle_mask=[1.0, 0.0],
        run_ids=[0, 0],
    )

    merged, info = buf.load_merged()
    # Gen 2 の 2 サンプル + Gen 1 の勝利ラン 2 サンプル = 計 4 サンプルが結合されること
    assert info["total_samples"] == 4
    assert info["elite_retained_runs"] == 1
    assert info["elite_retained_samples"] == 2
    assert int((merged["target_win"] >= 0.5).sum()) == 2
