"""SpireOracleNet・StateEncoder・OracleHybridAgent のユニットテスト。"""

from __future__ import annotations

from pathlib import Path

import torch

from spire_ai.env import SpireEnvironment
from spire_ai.neural_agent import OracleHybridAgent, OracleHybridConfig
from spire_ai.nn.encoder import StateEncoder
from spire_ai.nn.inference import OracleEvaluator, save_checkpoint
from spire_ai.nn.model import OracleModelConfig, SpireOracleNet


def test_encoder_and_model_forward_and_checkpoint(tmp_path: Path) -> None:
    """状態エンコード・順伝播・チェックポイント保存復元が一貫して動くこと。"""
    env = SpireEnvironment("IRONCLAD", seed=42, ascension=20)
    enc = StateEncoder()
    s0 = enc.encode(env.get_state())
    batch = enc.collate([s0, s0])

    net = SpireOracleNet(OracleModelConfig(d_model=64, nhead=4, num_layers=2, dim_feedforward=128))
    t_batch = {k: torch.from_numpy(v) for k, v in batch.items()}
    out = net(**t_batch)

    assert out["win_prob"].shape == (2,)
    assert out["floor_progress"].shape == (2,)
    assert out["battle_hp_ratio"].shape == (2,)
    assert torch.all((out["win_prob"] >= 0.0) & (out["win_prob"] <= 1.0))

    ckpt_path = save_checkpoint(tmp_path / "test_oracle.pt", net, metrics={"val_loss": 0.5}, epoch=1)
    evaluator = OracleEvaluator.from_checkpoint(ckpt_path, device="cpu")
    pred = evaluator.evaluate_state(env.get_state())
    assert 0.0 <= pred.win_prob <= 1.0
    assert 0.0 <= pred.expected_floor <= 56.0
    assert 0.0 <= pred.battle_hp_ratio <= 1.0


def test_oracle_hybrid_agent_macro_and_battle_step() -> None:
    """OracleHybridAgent が Afterstate 推論付きでマクロ・戦闘の両ステップを実行できること。"""
    net = SpireOracleNet(OracleModelConfig(d_model=64, nhead=4, num_layers=2, dim_feedforward=128))
    evaluator = OracleEvaluator(model=net, device="cpu")
    cfg = OracleHybridConfig(
        determinizations=2,
        boss_determinizations=2,
        lookahead_turns=1,
        boss_lookahead_turns=1,
        intra_turn_beam=8,
        inter_turn_beam=2,
        record_trace=True,
    )
    agent = OracleHybridAgent(evaluator=evaluator, config=cfg)
    env = SpireEnvironment("IRONCLAD", seed=123, ascension=0)

    saw_macro_nn = False
    saw_battle = False
    for step in range(40):
        if env.is_done:
            break
        idx, rec = agent.choose_action(env, step_seed=step + 1)
        assert rec is not None
        if rec.phase == "BATTLE":
            saw_battle = True
        elif "NN勝率" in rec.reason:
            saw_macro_nn = True
        env.step(idx)

    assert saw_macro_nn
    assert saw_battle


def test_v3_features_map_afterstate_and_v2_backward_compat(tmp_path: Path) -> None:
    """v3 エンコーダ（ボス・ポーション・5ゾーン・マップ特徴）と旧 v2 チェックポイント互換が両立すること。"""
    env = SpireEnvironment("IRONCLAD", seed=77, ascension=20)
    # F0 ネオーを抜けて MAP_SCREEN まで進める
    for _ in range(10):
        if env.screen_state == "MAP_SCREEN" or env.is_done:
            break
        env.step(0)
    assert env.screen_state == "MAP_SCREEN"

    st_map = env.get_state()
    enc_v3 = StateEncoder(version=3)
    e3 = enc_v3.encode(st_map)
    assert e3.global_feats.shape == (48,)
    assert e3.card_ids.shape == (64,)
    assert e3.boss_id is not None
    assert e3.potion_ids is not None and e3.potion_ids.shape == (5,)

    # 旧 v2 形式（arch_version キー無し）のチェックポイントが互換ロードできること
    net_v2 = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=2))
    v2_ckpt = tmp_path / "legacy_v2.pt"
    legacy_cfg = net_v2.config.to_dict()
    legacy_cfg.pop("arch_version")
    torch.save({"epoch": 1, "model_config": legacy_cfg, "model_state_dict": net_v2.state_dict(), "metrics": {}}, v2_ckpt)

    ev_v2 = OracleEvaluator.from_checkpoint(v2_ckpt, device="cpu")
    assert ev_v2.encoder.version == 2
    p2 = ev_v2.evaluate_state(st_map)
    assert 0.0 <= p2.win_prob <= 1.0

    # v3 モデルでは nn_map_weight > 0 / nn_battle_bonus > 0 指定時に MAP_SCREEN でも戦闘でも NN 評価が効くこと
    net_v3 = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=3))
    ev_v3 = OracleEvaluator(net_v3, device="cpu")
    agent_v3 = OracleHybridAgent(
        evaluator=ev_v3,
        config=OracleHybridConfig(nn_map_weight=0.35, nn_battle_bonus=35.0, record_trace=True),
    )
    _, rec_map = agent_v3.choose_action(env, step_seed=1)
    assert rec_map is not None
    if len(env.get_legal_actions()) > 1:
        assert "NN勝率" in rec_map.reason

    # 戦闘 Afterstate 価値（継続中・勝利確定・敗北確定）と自己対戦でのターン途中 Afterstate 収集が一貫動作すること
    pred = ev_v3.evaluate_state(st_map)
    v_win = pred.battle_value_for_afterstate({"in_battle": False, "outcome": "VICTORY", "cur_hp": 60, "max_hp": 80})
    v_loss = pred.battle_value_for_afterstate({"in_battle": False, "outcome": "LOSS", "cur_hp": 0, "max_hp": 80})
    assert v_win > v_loss

    from spire_ai.rl.self_play import SelfPlayConfig, run_self_play_batch

    sp_samples, _, _, sp_bhp, sp_bmask, _, sp_stats = run_self_play_batch(
        SelfPlayConfig(num_runs=2, workers=2, ascension_schedule=(0, 20), det=2, elite_det=2, boss_det=2),
        evaluator=ev_v3,
        verbose=False,
    )
    assert sp_stats["runs"] == 2
    assert len(sp_samples) == len(sp_bhp) == len(sp_bmask)
    assert sum(sp_bmask) > 0


def test_soft_span_blend_ranking_loss_and_rollout_td(tmp_path: Path) -> None:
    """ソフトスパン正規化ブレンド・条件付きランキング損失・2フロア先読みロールアウト・TD(λ)が一貫動作すること。"""
    from spire_ai.nn.inference import blend_macro_scores
    from spire_ai.rl.replay_buffer import ReplayBuffer
    from spire_ai.rl.self_play import SelfPlayConfig, run_self_play_batch
    from spire_ai.rl.trainer import TrainConfig, train_from_buffer

    # 1. ヒューリスティックが僅差 (0.2点差) でも NN が明確差 (4.0点差) を出していれば NN の最善手が勝つこと
    blended = blend_macro_scores(
        nn_values=[24.0, 20.0],
        heur_values=[50.0, 50.2],
        w_nn=0.65,
        nn_tau=3.5,
        heur_tau=25.0,
    )
    assert blended[0] > blended[1]

    # 2. 2フロア先読みロールアウト + TD(λ) 付き自己対戦からバッファ保存・ランキング損失付き学習が通ること
    net = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=3))
    ev = OracleEvaluator(net, device="cpu")
    samples, win, fl, bhp, bmask, rids, stats = run_self_play_batch(
        SelfPlayConfig(
            num_runs=3,
            workers=2,
            ascension_schedule=(0, 20, 20),
            rollout_floors=2,
            max_rollouts_per_run=2,
            td_lambda=0.80,
            det=1,
            elite_det=1,
            boss_det=1,
            intra_beam=6,
            inter_beam=2,
        ),
        evaluator=ev,
        verbose=False,
    )
    assert stats["runs"] == 3
    assert len(samples) == len(win) == len(fl)
    assert all(0.0 <= w <= 1.0 for w in win)
    assert all(0.0 <= f <= 1.0 for f in fl)

    buf = ReplayBuffer(tmp_path / "buf", max_generations=4, max_samples=50_000)
    buf.add_generation(1, samples, win, fl, bhp, bmask, rids)
    merged, _ = buf.load_merged()

    out_ckpt = tmp_path / "trained.pt"
    metrics = train_from_buffer(
        arrays=merged,
        out_checkpoint=out_ckpt,
        cfg=TrainConfig(
            epochs=2,
            batch_size=32,
            ranking_weight=1.2,
            advantage_weighting=True,
            use_gpu_guard=False,
            device="cpu",
        ),
        verbose=False,
    )
    assert out_ckpt.exists()
    assert "val_rank_acc" in metrics
