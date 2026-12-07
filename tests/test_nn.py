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
