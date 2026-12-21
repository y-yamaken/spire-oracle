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

    # v3 モデルでは nn_map_weight > 0 指定時に MAP_SCREEN でも乱数リークなしの決定論的マップ Afterstate 評価が効くこと
    net_v3 = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=3))
    ev_v3 = OracleEvaluator(net_v3, device="cpu")
    agent_v3 = OracleHybridAgent(evaluator=ev_v3, config=OracleHybridConfig(nn_map_weight=0.2, record_trace=True))
    _, rec_map = agent_v3.choose_action(env, step_seed=1)
    assert rec_map is not None
    if len(env.get_legal_actions()) > 1:
        assert "NN勝率" in rec_map.reason
