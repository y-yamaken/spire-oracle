"""spire_core / SpireEnvironment の基本動作テスト。"""

from __future__ import annotations

import random

import pytest

from spire_ai import SpireEnvironment


def test_initial_state_ironclad() -> None:
    """アイアンクラッド A0 / A20 の初期状態が正しく生成されること。"""
    env = SpireEnvironment(character="IRONCLAD", seed=12345, ascension=0)
    state = env.get_state()

    assert not env.is_done
    assert env.outcome == "UNDECIDED"
    assert env.act == 1
    assert env.ascension == 0
    assert state["cur_hp"] == 80
    assert state["max_hp"] == 80
    assert len(state["deck"]) == 10  # Strike x5, Defend x4, Bash x1
    assert any(r["name"] == "Burning Blood" for r in state["relics"])

    actions = env.get_legal_actions()
    assert len(actions) > 0
    assert all(a.label for a in actions)

    env_a20 = SpireEnvironment(character="IRONCLAD", seed=12345, ascension=20)
    state_a20 = env_a20.get_state()
    assert env_a20.ascension == 20
    assert state_a20["max_hp"] == 75
    assert state_a20["cur_hp"] < state_a20["max_hp"]
    assert len(state_a20["deck"]) == 11  # Ascender's Bane 追加


def test_python_step_loop_reaches_battle_and_finishes() -> None:
    """Python 側のステップループで戦闘へ遷移し、そのままラン完了まで破綻しないこと。"""
    env = SpireEnvironment(character="IRONCLAD", seed=42, ascension=0)
    rng = random.Random(42)
    saw_battle = False

    for _ in range(10000):
        if env.is_done:
            break
        if env.is_in_battle:
            saw_battle = True
            state = env.get_state()
            assert "battle" in state
            assert len(state["battle"]["monsters"]) > 0
        actions = env.get_legal_actions()
        assert len(actions) > 0
        chosen = rng.choice(actions)
        env.step(chosen.index)

    assert saw_battle
    assert env.is_done
    assert env.outcome in ("VICTORY", "LOSS")


def test_clone_and_determinize_battle() -> None:
    """clone() の独立性と determinize_battle() が可視情報を保持することを検証する。"""
    env = SpireEnvironment(character="IRONCLAD", seed=777, ascension=0)
    rng = random.Random(777)

    # 最初の戦闘に入るまで進める
    for _ in range(200):
        if env.is_in_battle or env.is_done:
            break
        n = env.num_legal_actions()
        env.step(rng.randrange(n))

    assert env.is_in_battle, "テストシードで戦闘に遷移できませんでした"

    before_state = env.get_state()
    clone_a = env.clone()
    clone_b = env.clone()

    clone_a.determinize_battle(1001)
    clone_b.determinize_battle(2002)

    # 可視情報（HP・エナジー・手札・敵HP）が変化していないこと
    state_a = clone_a.get_state()
    state_b = clone_b.get_state()
    assert state_a["cur_hp"] == before_state["cur_hp"]
    assert state_a["battle"]["energy"] == before_state["battle"]["energy"]
    assert state_a["battle"]["hand"] == before_state["battle"]["hand"]
    assert state_b["battle"]["hand"] == before_state["battle"]["hand"]
    assert state_a["battle"]["draw_pile_size"] == before_state["battle"]["draw_pile_size"]

    # clone を進めても元の env が影響を受けないこと
    orig_steps = env.steps
    clone_a.step(0)
    assert env.steps == orig_steps
    assert clone_a.steps == orig_steps + 1


@pytest.mark.parametrize("ascension", [0, 20])
def test_cpp_rollout_multiple_seeds(ascension: int) -> None:
    """複数シードで C++ ランダムロールアウトがクラッシュせず完了すること。"""
    for seed in range(1, 21):
        env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=ascension)
        res = env.rollout_random(rng_seed=seed * 31, max_steps=20000)
        assert res["done"] is True
        assert res["steps"] > 0
        assert res["floor_num"] >= 1
