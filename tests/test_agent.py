"""ハイブリッドエージェント・戦闘探索・思考可視化のテスト。"""

from __future__ import annotations

from pathlib import Path
import random

from spire_ai.agent import AgentConfig, HybridSpireAgent
from spire_ai.env import SpireEnvironment
from spire_ai.visualizer import export_html_report


def test_combat_search_returns_ranked_candidates() -> None:
    """C++ 戦闘探索が複数候補のスコア・期待HP・読み筋を返すこと。"""
    env = SpireEnvironment(character="IRONCLAD", seed=42, ascension=0)
    rng = random.Random(42)
    for _ in range(100):
        if env.is_in_battle or env.is_done:
            break
        env.step(rng.randrange(env.num_legal_actions()))

    assert env.is_in_battle
    out = env.search_battle(determinizations=4, lookahead_turns=1, intra_turn_beam=12, inter_turn_beam=3)
    assert len(out.candidates) >= 1
    assert 0 <= out.best_action_index < env.num_legal_actions()
    assert out.candidates[0].action_index == out.best_action_index
    assert out.nodes_expanded >= 0
    # スコア降順に並んでいること
    scores = [c.mean_score for c in out.candidates]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_agent_play_run_and_html_report(tmp_path: Path) -> None:
    """ハイブリッドエージェントが 1 ラン完走し、思考レポート HTML を出力できること。"""
    cfg = AgentConfig(
        determinizations=3,
        boss_determinizations=4,
        lookahead_turns=1,
        boss_lookahead_turns=1,
        intra_turn_beam=10,
        inter_turn_beam=3,
        record_trace=True,
    )
    agent = HybridSpireAgent(config=cfg)
    summary = agent.play_run(seed=101, ascension=0)

    assert summary.outcome in ("VICTORY", "LOSS")
    assert summary.floor_num >= 5
    assert len(summary.trace) > 10

    html_file = export_html_report(summary, tmp_path / "report.html")
    assert html_file.exists()
    content = html_file.read_text(encoding="utf-8")
    assert "Slay the Spire ハイブリッド AI 思考レポート" in content
    assert "TRACE =" in content
