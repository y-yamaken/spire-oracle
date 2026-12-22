"""Phase 4 ブリッジ（CommunicationMod パーサー / 参謀エンジン / Web API）のユニットテスト。"""

from __future__ import annotations

import json
import threading
import time

from spire_ai.bridge.comm_advisor import AdviceCandidate, CommAdvisor, OracleAdvice
from spire_ai.bridge.comm_parser import parse_comm_message
from spire_ai.bridge.game_overlay import GameOverlay, compute_overlay_markers
from spire_ai.bridge.sim_session import LiveSimSession
from spire_ai.bridge.web_server import (
    AdvisorRouter,
    CommSharedState,
    EVENT_EFFECT_MIN_DELAY_SEC,
    compute_autoplay_delay_sec,
)
from spire_ai.nn.inference import OracleEvaluator
from spire_ai.nn.model import OracleModelConfig, SpireOracleNet


SAMPLE_COMM_BATTLE = {
    "in_game": True,
    "ready_for_command": True,
    "available_commands": ["play", "potion", "end", "state"],
    "game_state": {
        "act": 1,
        "floor": 6,
        "ascension_level": 20,
        "current_hp": 52,
        "max_hp": 75,
        "gold": 140,
        "room_type": "MonsterRoomElite",
        "screen_type": "NONE",
        "keys": {"ruby": False, "emerald": False, "sapphire": False},
        "deck": [
            {"name": "Strike", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"},
            {"name": "Defend", "upgrades": 0, "type": "SKILL", "rarity": "BASIC"},
            {"name": "Bash", "upgrades": 1, "type": "ATTACK", "rarity": "BASIC"},
        ],
        "relics": [{"name": "Burning Blood", "counter": -1}],
        "potions": [
            {"id": "Fire Potion", "name": "Fire Potion", "can_use": True, "requires_target": True},
            {"id": "Potion Slot", "name": "Potion Slot", "can_use": False, "requires_target": False},
        ],
        "combat_state": {
            "turn": 1,
            "player": {"current_hp": 52, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
            "hand": [
                {"name": "Bash+", "upgrades": 1, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                {"name": "Strike", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                {"name": "Defend", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
            ],
            "draw_pile": [{}, {}, {}],
            "discard_pile": [],
            "exhaust_pile": [],
            "monsters": [
                {
                    "name": "Gremlin Nob",
                    "current_hp": 84,
                    "max_hp": 84,
                    "block": 0,
                    "is_gone": False,
                    "half_dead": False,
                    "intent": "ATTACK",
                    "move_adjusted_damage": 16,
                    "move_hits": 1,
                    "powers": [{"id": "Anger", "name": "Enrage", "amount": 2}],
                }
            ],
        },
    },
}

SAMPLE_COMM_REWARD = {
    "in_game": True,
    "ready_for_command": True,
    "available_commands": ["choose", "skip", "state"],
    "game_state": {
        "act": 1,
        "floor": 6,
        "ascension_level": 20,
        "current_hp": 45,
        "max_hp": 75,
        "gold": 170,
        "room_type": "MonsterRoomElite",
        "screen_type": "CARD_REWARD",
        "choice_list": ["corruption", "clash", "anger"],
        "screen_state": {
            "cards": [
                {"name": "Corruption", "upgrades": 0},
                {"name": "Clash", "upgrades": 0},
                {"name": "Anger", "upgrades": 0},
            ]
        },
        "keys": {"ruby": False, "emerald": False, "sapphire": False},
        "deck": [{"name": "Strike", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"}],
        "relics": [{"name": "Burning Blood", "counter": -1}],
        "potions": [],
    },
}


def test_comm_parser_and_advisor_battle_and_reward() -> None:
    """CommunicationMod の戦闘(Gremlin Nob)とカード報酬に対して適切な推奨が返ること。"""
    net = SpireOracleNet(OracleModelConfig(d_model=64, nhead=4, num_layers=2, dim_feedforward=128))
    evaluator = OracleEvaluator(net, device="cpu")
    advisor = CommAdvisor(evaluator=evaluator, target_heart=True)

    # 1. 戦闘（Gremlin Nob に対してスキルより Bash+ が優先されること）
    state_b, acts_b = parse_comm_message(SAMPLE_COMM_BATTLE)
    assert state_b["in_battle"] is True
    assert len(acts_b) >= 4

    adv_b = advisor.advise(SAMPLE_COMM_BATTLE)
    assert adv_b.best_command is not None
    assert adv_b.win_prob is not None
    assert "Bash+" in adv_b.candidates[0].label

    # 2. カード報酬（Corruption が最有力候補になること）
    adv_r = advisor.advise(SAMPLE_COMM_REWARD)
    assert adv_r.best_command == "CHOOSE 0"
    assert "Corruption" in adv_r.candidates[0].label
    assert adv_r.candidates[0].delta_win_pct is not None

    # 3. 日本語クライアントのカード名・イベント文でもエラーなく内部IDで正しく評価できること
    jp_reward = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "skip"],
        "game_state": {
            "act": 1,
            "floor": 1,
            "ascension_level": 20,
            "current_hp": 68,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoom",
            "screen_type": "CARD_REWARD",
            "choice_list": ["堕落", "クラッシュ", "怒り"],
            "screen_state": {
                "cards": [
                    {"id": "Corruption", "name": "堕落", "upgrades": 0},
                    {"id": "Clash", "name": "クラッシュ", "upgrades": 0},
                    {"id": "Anger", "name": "怒り", "upgrades": 0},
                ]
            },
            "keys": {"ruby": False, "emerald": False, "sapphire": False},
            "deck": [
                {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"},
                {"id": "Defend_R", "name": "防御", "upgrades": 0, "type": "SKILL", "rarity": "BASIC"},
            ],
            "relics": [{"id": "Burning Blood", "name": "燃える血", "counter": -1}],
            "potions": [],
        },
    }
    adv_jp = advisor.advise(jp_reward)
    assert adv_jp.best_command == "CHOOSE 0"
    assert "堕落" in adv_jp.candidates[0].label
    assert "Corruption" in adv_jp.candidates[0].label

    # 4. COMBAT_REWARD で card をスキップせず必ず開き、スキップ後に戻った場合のみ PROCEED になること
    combat_reward_only_card = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "proceed"],
        "game_state": {
            "act": 1,
            "floor": 4,
            "ascension_level": 20,
            "current_hp": 60,
            "max_hp": 75,
            "gold": 120,
            "room_type": "MonsterRoom",
            "screen_type": "COMBAT_REWARD",
            "choice_list": ["card"],
            "keys": {},
            "deck": [{"id": "Strike_R", "name": "ストライク", "upgrades": 0}],
            "relics": [],
            "potions": [],
        },
    }
    adv_open = advisor.advise(combat_reward_only_card)
    assert adv_open.best_command == "CHOOSE 0"
    assert "Open Card Reward" in adv_open.candidates[0].label

    # 3枚とも弱いカード報酬で SKIP を選んだ直後に同じフロアの COMBAT_REWARD に戻ると PROCEED になる
    weak_cards = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "skip"],
        "game_state": {
            "act": 1,
            "floor": 4,
            "ascension_level": 20,
            "current_hp": 60,
            "max_hp": 75,
            "gold": 120,
            "room_type": "MonsterRoom",
            "screen_type": "CARD_REWARD",
            "choice_list": ["clash"],
            "screen_state": {"cards": [{"id": "Clash", "name": "クラッシュ", "upgrades": 0}]},
            "keys": {},
            "deck": [{"id": "Strike_R", "name": "ストライク", "upgrades": 0}],
            "relics": [],
            "potions": [],
        },
    }
    adv_skip = advisor.advise(weak_cards)
    assert adv_skip.best_command == "SKIP"
    adv_after_skip = advisor.advise(combat_reward_only_card)
    assert adv_after_skip.best_command == "PROCEED"

    # 5. 鍛冶 (GRID for_upgrade=True) でストライクではなく強打(Bash)を選び、確認画面では CONFIRM を選ぶこと
    smith_grid = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "cancel"],
        "game_state": {
            "act": 1,
            "floor": 7,
            "ascension_level": 20,
            "current_hp": 62,
            "max_hp": 75,
            "gold": 120,
            "room_type": "RestRoom",
            "screen_type": "GRID",
            "choice_list": ["ストライク", "防御", "強打"],
            "screen_state": {
                "for_upgrade": True,
                "for_purge": False,
                "for_transform": False,
                "confirm_up": False,
                "num_cards": 1,
                "cards": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0},
                    {"id": "Bash", "name": "強打", "upgrades": 0},
                ],
            },
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
        },
    }
    adv_smith = advisor.advise(smith_grid)
    assert adv_smith.best_command == "CHOOSE 2"
    assert "Bash" in adv_smith.candidates[0].label
    assert adv_smith.candidates[0].score > adv_smith.candidates[1].score

    smith_confirm = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["confirm", "cancel"],
        "game_state": {
            "act": 1,
            "floor": 7,
            "ascension_level": 20,
            "current_hp": 62,
            "max_hp": 75,
            "gold": 120,
            "room_type": "RestRoom",
            "screen_type": "GRID",
            "choice_list": [],
            "screen_state": {
                "for_upgrade": True,
                "confirm_up": True,
                "cards": [],
            },
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
        },
    }
    adv_confirm = advisor.advise(smith_confirm)
    assert adv_confirm.best_command == "CONFIRM"

    # 6. MAP 画面で CommunicationMod の map / next_nodes から DP 先読みスコアが正しく計算されること
    map_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose"],
        "game_state": {
            "act": 1,
            "floor": 0,
            "ascension_level": 20,
            "current_hp": 68,
            "max_hp": 75,
            "gold": 99,
            "room_type": "NeowRoom",
            "screen_type": "MAP",
            "choice_list": ["x=1", "x=4"],
            "screen_state": {
                "current_node": {"x": -1, "y": -1},
                "next_nodes": [
                    {"x": 1, "y": 0, "symbol": "M"},
                    {"x": 4, "y": 0, "symbol": "M"},
                ],
                "boss_available": False,
            },
            "map": [
                # x=1 ルート: M -> R -> E (高価値)
                {"x": 1, "y": 0, "symbol": "M", "children": [{"x": 1, "y": 1}]},
                {"x": 1, "y": 1, "symbol": "R", "children": [{"x": 1, "y": 2}]},
                {"x": 1, "y": 2, "symbol": "E", "children": []},
                # x=4 ルート: M -> ? -> M (やや低価値)
                {"x": 4, "y": 0, "symbol": "M", "children": [{"x": 4, "y": 1}]},
                {"x": 4, "y": 1, "symbol": "?", "children": [{"x": 4, "y": 2}]},
                {"x": 4, "y": 2, "symbol": "M", "children": []},
            ],
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
        },
    }
    adv_map = advisor.advise(map_msg)
    assert adv_map.candidates[0].score > 0.0
    assert adv_map.candidates[0].score > adv_map.candidates[1].score
    assert adv_map.best_command == "CHOOSE 0"
    assert "DP先読み" in adv_map.candidates[0].reason


def test_cpp_snapshot_search_lethal_order_potion_and_targeting() -> None:
    """実ゲーム JSON から C++ 先読み探索が『脆弱→攻撃リーサル＋ポーション温存』と『最適ターゲット選択』を解けること。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=1)

    # シナリオ A: JawWorm HP16(攻撃12) に対し、Bash(8+脆弱)->Strike(9)=17 で Fire Potion を温存して無傷リーサル
    lethal_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "potion", "end"],
        "game_state": {
            "act": 1,
            "floor": 1,
            "ascension_level": 20,
            "current_hp": 60,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoom",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド"}],
            "potions": [
                {"id": "Fire Potion", "name": "炎のポーション", "can_use": True, "requires_target": True},
                {"id": "Potion Slot", "name": "Potion Slot", "can_use": False, "requires_target": False},
            ],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 60, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Bash", "name": "強打", "upgrades": 0, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                ],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "JawWorm",
                        "name": "ジョーワーム",
                        "current_hp": 16,
                        "max_hp": 44,
                        "block": 0,
                        "is_gone": False,
                        "half_dead": False,
                        "intent": "ATTACK",
                        "move_base_damage": 12,
                        "move_adjusted_damage": 12,
                        "move_hits": 1,
                        "powers": [],
                    }
                ],
            },
        },
    }
    adv_a = advisor.advise(lethal_msg)
    assert "[C++先読み" in adv_a.candidates[0].reason
    # Strike先行(PLAY 1 0) や Fire Potion(POTION use 0 0) ではなく、Bash先行(PLAY 2 0) を最善に選ぶ
    assert adv_a.best_command == "PLAY 2 0"
    assert adv_a.candidates[0].win_rate == 1.0
    assert len(adv_a.candidates[0].pv) >= 2

    # シナリオ B: 複数敵 (0: Cultist 非攻撃 HP48, 1: Red Louse 攻撃7 HP6) -> 敵1撃破(PLAY 1 1)を選ぶ
    target_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1,
            "floor": 3,
            "ascension_level": 20,
            "current_hp": 50,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoom",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 50, "max_hp": 75, "energy": 1, "block": 0, "powers": []},
                "hand": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                ],
                "draw_pile": [{"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1}],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Cultist",
                        "name": "狂信者",
                        "current_hp": 48,
                        "max_hp": 50,
                        "block": 0,
                        "is_gone": False,
                        "half_dead": False,
                        "intent": "BUFF",
                        "move_base_damage": 0,
                        "move_hits": 0,
                        "powers": [],
                    },
                    {
                        "id": "FuzzyLouseNormal",
                        "name": "赤いシラミ",
                        "current_hp": 6,
                        "max_hp": 14,
                        "block": 0,
                        "is_gone": False,
                        "half_dead": False,
                        "intent": "ATTACK",
                        "move_base_damage": 7,
                        "move_adjusted_damage": 7,
                        "move_hits": 1,
                        "powers": [],
                    },
                ],
            },
        },
    }
    adv_b = advisor.advise(target_msg)
    assert "[C++先読み" in adv_b.candidates[0].reason
    assert adv_b.best_command == "PLAY 1 1"

    # シナリオ C: 未知の Mod カードが手札にあってもクラッシュせず簡易評価へフォールバックすること
    unknown_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1,
            "floor": 1,
            "ascension_level": 0,
            "current_hp": 70,
            "max_hp": 80,
            "gold": 99,
            "room_type": "MonsterRoom",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 70, "max_hp": 80, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "ModdedUnknownCard", "name": "謎カード", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {"id": "JawWorm", "name": "ジョーワーム", "current_hp": 40, "max_hp": 44, "block": 0, "is_gone": False, "half_dead": False, "intent": "ATTACK", "move_base_damage": 11, "move_hits": 1, "powers": []}
                ],
            },
        },
    }
    adv_c = advisor.advise(unknown_msg)
    assert adv_c.best_command is not None

    # シナリオ D: エリクサー後の HAND_SELECT（任意枚数）で、非エセリアル状態異常/Strikeを選び、エセリアルや強カードのみなら CONFIRM する
    elixir_hs = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "confirm"],
        "game_state": {
            "act": 1,
            "floor": 16,
            "ascension_level": 20,
            "current_hp": 50,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoomBoss",
            "screen_type": "HAND_SELECT",
            "choice_list": ["火傷", "アセンダーの災厄", "堕落"],
            "screen_state": {
                "selected": [],
                "max_cards": 10,
                "can_pick_zero": True,
                "hand": [
                    {"id": "Burn", "name": "火傷", "type": "STATUS", "ethereal": False},
                    {"id": "AscendersBane", "name": "アセンダーの災厄", "type": "CURSE", "ethereal": True},
                    {"id": "Corruption", "name": "堕落", "type": "POWER", "ethereal": False},
                ],
            },
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
            "combat_state": {
                "turn": 2,
                "player": {"current_hp": 50, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Burn", "name": "火傷", "type": "STATUS", "ethereal": False},
                    {"id": "AscendersBane", "name": "アセンダーの災厄", "type": "CURSE", "ethereal": True},
                    {"id": "Corruption", "name": "堕落", "type": "POWER", "ethereal": False},
                ],
                "monsters": [{"id": "Hexaghost", "name": "ヘクサゴースト", "current_hp": 200, "max_hp": 264, "block": 0, "is_gone": False, "half_dead": False, "intent": "ATTACK", "move_base_damage": 6, "move_hits": 2, "powers": []}],
            },
        },
    }
    adv_d1 = advisor.advise(elixir_hs)
    assert adv_d1.best_command == "CHOOSE 0"  # 火傷を廃棄対象に選ぶ

    # 火傷を選び終えて残りがアセンダーの災厄(エセリアル)と堕落だけなら CONFIRM で確定
    elixir_hs["game_state"]["choice_list"] = ["アセンダーの災厄", "堕落"]
    elixir_hs["game_state"]["screen_state"]["hand"] = elixir_hs["game_state"]["screen_state"]["hand"][1:]
    adv_d2 = advisor.advise(elixir_hs)
    assert adv_d2.best_command == "CONFIRM"

    # シナリオ E: 既に脆弱(Vulnerable=1)が付いているデカアゴムシ(HP9, 攻撃12)に対し、
    # Strike(6*1.5=9) で確実に即リーサルを取ること（statusBits 漏れ回帰テスト）
    vuln_lethal_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1,
            "floor": 1,
            "ascension_level": 20,
            "current_hp": 50,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoom",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [],
            "potions": [],
            "combat_state": {
                "turn": 3,
                "player": {"current_hp": 50, "max_hp": 75, "energy": 1, "block": 0, "powers": []},
                "hand": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                ],
                "draw_pile": [],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "JawWorm",
                        "name": "デカアゴムシ",
                        "current_hp": 9,
                        "max_hp": 44,
                        "block": 0,
                        "is_gone": False,
                        "half_dead": False,
                        "intent": "ATTACK",
                        "move_base_damage": 12,
                        "move_adjusted_damage": 12,
                        "move_hits": 1,
                        "powers": [{"id": "Vulnerable", "amount": 1}],
                    }
                ],
            },
        },
    }
    adv_e = advisor.advise(vuln_lethal_msg)
    assert "[C++先読み" in adv_e.candidates[0].reason
    assert adv_e.best_command == "PLAY 2 0"  # Defend ではなく Strike(6*1.5=9) で即撃破
    assert adv_e.candidates[0].win_rate == 1.0

    # シナリオ F: 瓶詰の妖精(FairyPotion)所持時に、わざと無防備ENDで自殺復活(HP22)を狙わず防御/脱力すること
    fairy_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1,
            "floor": 13,
            "ascension_level": 20,
            "current_hp": 33,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoomElite",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド", "counter": -1}],
            "potions": [
                {"id": "FairyPotion", "name": "瓶詰の妖精", "can_use": False, "requires_target": False},
                {"id": "Potion Slot", "name": "Potion Slot", "can_use": False, "requires_target": False},
            ],
            "combat_state": {
                "turn": 10,
                "player": {
                    "current_hp": 33,
                    "max_hp": 75,
                    "energy": 3,
                    "block": 0,
                    "powers": [
                        {"id": "Dexterity", "amount": -4},
                        {"id": "Strength", "amount": -4},
                    ],
                },
                "hand": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Shrug It Off", "name": "受け流し", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Shrug It Off", "name": "受け流し", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Clothesline", "name": "ラリアット", "upgrades": 0, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                ],
                "draw_pile": [{"id": "Bash", "name": "強打", "upgrades": 0, "cost": 2}],
                "discard_pile": [
                    {"id": "Pommel Strike", "name": "ポンメルストライク", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                ],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Lagavulin",
                        "name": "ラガヴーリン",
                        "current_hp": 52,
                        "max_hp": 112,
                        "block": 0,
                        "is_gone": False,
                        "half_dead": False,
                        "intent": "ATTACK",
                        "move_base_damage": 20,
                        "move_adjusted_damage": 15,
                        "move_hits": 1,
                        "powers": [{"id": "Weakened", "amount": 1}],
                    }
                ],
            },
        },
    }
    adv_f = advisor.advise(fairy_msg)
    assert "[C++先読み" in adv_f.candidates[0].reason
    assert adv_f.best_command != "END"


def test_live_sim_and_comm_web_router_endpoints() -> None:
    """LIVE SIM / STEAM COMM 参謀ルーターの全エンドポイントが正しく応答すること。"""
    session = LiveSimSession(
        checkpoint_path=None,
        seed=800,
        ascension=20,
        target_heart=True,
        det=2,
        lookahead=1,
    )
    router = AdvisorRouter(sim_session=session)

    status, ctype, html_raw = router.handle_get("/")
    assert status == 200
    assert "text/html" in ctype
    assert "Spire Oracle" in html_raw.decode("utf-8")

    status, _, state_raw = router.handle_get("/api/state")
    assert status == 200
    data = json.loads(state_raw.decode("utf-8"))
    assert data["advice"]["mode"] == "LIVE_SIM"
    assert len(data["advice"]["candidates"]) >= 1

    status, _, step_raw = router.handle_post("/api/step", {"action_index": None})
    assert status == 200
    after = json.loads(step_raw.decode("utf-8"))
    assert len(after["history"]) == 1

    status, _, reset_raw = router.handle_post("/api/reset", {"seed": 100, "ascension": 0, "target_heart": False})
    assert status == 200
    reset_data = json.loads(reset_raw.decode("utf-8"))
    assert reset_data["meta"]["seed"] == 100
    assert reset_data["advice"]["ascension"] == 0

    # STEAM COMM 共有状態ルーターの自動プレイ切替とコマンド送信キュー検証
    comm_state = CommSharedState(has_nn=False, autoplay=False)
    advisor = CommAdvisor(evaluator=None, target_heart=True)
    comm_state.update_advice(advisor.advise(SAMPLE_COMM_REWARD))
    comm_router = AdvisorRouter(comm_state=comm_state)

    # 既存タブからの /api/state ポーリング検知（新規タブ抑止用）
    assert comm_state.has_client_seen() is False
    assert comm_state.wait_for_client(timeout=0.01) is False
    st_code, _, _ = comm_router.handle_get("/api/state")
    assert st_code == 200
    assert comm_state.has_client_seen() is True
    assert comm_state.wait_for_client(timeout=0.01) is True

    status, _, auto_raw = comm_router.handle_post("/api/autoplay", {"enabled": True})
    assert status == 200
    assert json.loads(auto_raw.decode("utf-8"))["meta"]["autoplay"] is True
    assert comm_state.pop_pending_command(timeout=0.1) == "CHOOSE 0"

    # 同一盤面への連打（二重送信）がガードされ、STATE 再取得や次盤面更新後は再び送信できること
    assert comm_state.request_command() is None
    comm_state.request_raw_command("STATE")
    assert comm_state.pop_pending_command(timeout=0.1) == "STATE"
    comm_state.update_advice(advisor.advise(SAMPLE_COMM_REWARD))
    assert comm_state.request_command() == "CHOOSE 0"
    assert comm_state.pop_pending_command(timeout=0.1) == "CHOOSE 0"


def test_comm_trace_logger_and_analyzer(tmp_path) -> None:
    """実機 JSON トレース記録器と自動診断・リプレイ解析スクリプトが一貫動作すること。"""
    import importlib.util
    from pathlib import Path

    from spire_ai.bridge.trace_logger import CommTraceLogger

    trace_dir = tmp_path / "traces"
    logger = CommTraceLogger(trace_dir=trace_dir, enabled=True, max_files=2, session_tag="test01")
    assert logger.path is not None and logger.path.exists()

    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=2, search_lookahead=1)

    valid_battle = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1,
            "floor": 1,
            "ascension_level": 20,
            "current_hp": 60,
            "max_hp": 75,
            "gold": 99,
            "room_type": "MonsterRoom",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド", "counter": -1}],
            "potions": [],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 60, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Bash", "name": "強打", "upgrades": 0, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                ],
                "draw_pile": [{"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1}],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "JawWorm",
                        "name": "デカアゴムシ",
                        "current_hp": 16,
                        "max_hp": 44,
                        "block": 0,
                        "is_gone": False,
                        "half_dead": False,
                        "intent": "ATTACK",
                        "move_base_damage": 12,
                        "move_adjusted_damage": 12,
                        "move_hits": 1,
                        "powers": [],
                    }
                ],
            },
        },
    }

    # 1. C++ 先読み成功ケース
    adv_battle = advisor.advise(valid_battle)
    logger.record_state(
        msg_num=1,
        raw_msg=valid_battle,
        advice=adv_battle,
        elapsed_ms=12.5,
        sent_command=adv_battle.best_command,
        send_source="autoplay",
        fallback_reason=advisor.last_fallback_reason,
    )

    # 2. 未知カードによる簡易フォールバックケース
    unknown_battle = json.loads(json.dumps(valid_battle))
    unknown_battle["game_state"]["combat_state"]["hand"][0]["id"] = "ModCustomCardXYZ"
    adv_fb = advisor.advise(unknown_battle)
    logger.record_state(
        msg_num=2,
        raw_msg=unknown_battle,
        advice=adv_fb,
        elapsed_ms=1.2,
        sent_command=None,
        fallback_reason=advisor.last_fallback_reason,
    )

    # 3. UI 経由コマンド & パースエラー記録
    logger.record_ui_command("PLAY 2 0", adv_battle)
    logger.record_parse_error("{broken json", "Expecting property name")
    logger.close()

    # analyze_comm_trace.py をロードして診断＋リプレイ検証
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "analyze_comm_trace.py"
    spec = importlib.util.spec_from_file_location("analyze_comm_trace", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    recs = mod.load_trace_records(logger.path)
    assert len(recs) == 4
    assert recs[0]["raw_msg"]["game_state"]["floor"] == 1
    assert recs[0]["used_cpp_search"] is True
    assert recs[1]["used_cpp_search"] is False
    assert "ModCustomCardXYZ" in str(recs[1]["fallback_note"])

    summary = mod.analyze_trace(recs, replay=True, checkpoint=None)
    assert summary["state_records"] == 2
    assert summary["ui_commands"] == 1
    assert summary["cpp_search_count"] == 1
    assert summary["fallback_count"] == 1
    assert len(summary["errors"]) == 1
    assert isinstance(summary["replay_diffs"], list)

    # ローテーション確認（max_files=2 なので 3 個作ったら 2 個だけ残る）
    l2 = CommTraceLogger(trace_dir=trace_dir, enabled=True, max_files=2, session_tag="test02")
    l2.close()
    l3 = CommTraceLogger(trace_dir=trace_dir, enabled=True, max_files=2, session_tag="test03")
    l3.close()
    assert len(list(trace_dir.glob("comm_trace_*.jsonl"))) == 2


def test_comm_vocab_ids_match_simulator_and_full_afterstate_nn() -> None:
    """実機パーサーのカード/レリック/敵IDが学習時sts_lightspeedと完全一致し、全非戦闘でAfterstate NN評価が効くこと。"""
    from spire_ai import spire_core
    from spire_ai.env import SpireEnvironment

    # 1. シミュレータ初期状態（アイアンクラッド）と実機パーサーの ID 一致を確認
    env = SpireEnvironment("IRONCLAD", seed=1, ascension=0)
    sim_state = env.get_state()
    sim_strike_id = next(c["id"] for c in sim_state["deck"] if c["name"] == "Strike")
    sim_defend_id = next(c["id"] for c in sim_state["deck"] if c["name"] == "Defend")
    sim_bash_id = next(c["id"] for c in sim_state["deck"] if c["name"] == "Bash")
    sim_bb_id = next(r["id"] for r in sim_state["relics"] if r["name"] == "Burning Blood")

    comm_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "cancel"],
        "game_state": {
            "act": 1,
            "floor": 15,
            "ascension_level": 20,
            "current_hp": 56,
            "max_hp": 75,
            "gold": 250,
            "act_boss": "Hexaghost",
            "room_type": "RestRoom",
            "screen_type": "GRID",
            "choice_list": ["ストライク", "強打"],
            "screen_state": {
                "for_upgrade": True,
                "for_purge": False,
                "for_transform": False,
                "num_cards": 1,
                "confirm_up": False,
                "cards": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"},
                    {"id": "Bash", "name": "強打", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"},
                ],
            },
            "keys": {},
            "deck": [
                {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"},
                {"id": "Defend_R", "name": "防御", "upgrades": 0, "type": "SKILL", "rarity": "BASIC"},
                {"id": "Bash", "name": "強打", "upgrades": 0, "type": "ATTACK", "rarity": "BASIC"},
            ],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド", "counter": -1}],
            "potions": [],
        },
    }
    parsed_state, _ = parse_comm_message(comm_msg)
    assert parsed_state["deck"][0]["id"] == sim_strike_id
    assert parsed_state["deck"][1]["id"] == sim_defend_id
    assert parsed_state["deck"][2]["id"] == sim_bash_id
    assert parsed_state["relics"][0]["id"] == sim_bb_id
    assert parsed_state["boss_id"] == spire_core.resolve_boss_id("Hexaghost")

    # 2. GRID (鍛冶) でも NN Afterstate 評価が動作すること
    net = SpireOracleNet(OracleModelConfig(d_model=64, nhead=4, num_layers=2, dim_feedforward=128))
    evaluator = OracleEvaluator(net, device="cpu")
    advisor = CommAdvisor(evaluator=evaluator, target_heart=True)
    adv_smith = advisor.advise(comm_msg)
    assert any(c.delta_win_pct is not None and "NN勝率" in c.reason for c in adv_smith.candidates)

    # 3. 戦闘中の GRID (Headbutt 等) が UPGRADE ではなく COMBAT_PICK になること
    combat_grid_msg = json.loads(json.dumps(comm_msg))
    combat_grid_msg["game_state"]["screen_state"]["for_upgrade"] = False
    combat_grid_msg["game_state"]["screen_state"]["cards"] = [
        {"id": "Burn", "name": "火傷", "upgrades": 0, "type": "STATUS", "rarity": "COMMON"},
        {"id": "Carnage", "name": "大虐殺", "upgrades": 0, "type": "ATTACK", "rarity": "UNCOMMON"},
    ]
    combat_grid_msg["game_state"]["choice_list"] = ["火傷", "大虐殺"]
    combat_grid_msg["game_state"]["combat_state"] = {
        "turn": 5,
        "player": {"current_hp": 40, "max_hp": 75, "energy": 1, "block": 5, "powers": []},
        "hand": [],
        "monsters": [],
    }
    p_cg, _ = parse_comm_message(combat_grid_msg)
    assert p_cg["card_select"]["select_type"] == "COMBAT_PICK"
    adv_cg = advisor.advise(combat_grid_msg)
    assert adv_cg.best_command == "CHOOSE 1"  # 火傷ではなく大虐殺を山札トップへ
    assert "COMBAT_PICK" in adv_cg.candidates[0].reason


def test_reptomancer_slime_split_and_match_and_keep() -> None:
    """Reptomancer即死・スライム5枠目分裂例外・神経衰弱イベントの回帰テスト。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=1)

    # 1. A20 Reptomancer 戦（実ゲームの [0]=Reptomancer, [1]=Dagger, [2]=Dagger 配置で召喚先読みしても落ちず逆変換も正確）
    repto_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 3,
            "floor": 46,
            "ascension_level": 20,
            "current_hp": 71,
            "max_hp": 75,
            "gold": 134,
            "room_type": "MonsterRoomElite",
            "screen_type": "NONE",
            "keys": {},
            "deck": [],
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 71, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Bash", "name": "強打", "upgrades": 0, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [{"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1}],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Reptomancer", "name": "レプトマンサー", "current_hp": 190, "max_hp": 190,
                        "block": 0, "is_gone": False, "half_dead": False,
                        "intent": "UNKNOWN", "move_base_damage": -1, "move_hits": 1, "powers": [],
                    },
                    {
                        "id": "Dagger", "name": "ダガー", "current_hp": 22, "max_hp": 22,
                        "block": 0, "is_gone": False, "half_dead": False,
                        "intent": "ATTACK_DEBUFF", "move_base_damage": 9, "move_adjusted_damage": 9, "move_hits": 1,
                        "powers": [{"id": "Minion", "amount": 1}],
                    },
                    {
                        "id": "Dagger", "name": "ダガー", "current_hp": 5, "max_hp": 22,
                        "block": 0, "is_gone": False, "half_dead": False,
                        "intent": "ATTACK_DEBUFF", "move_base_damage": 9, "move_adjusted_damage": 9, "move_hits": 1,
                        "powers": [{"id": "Minion", "amount": 1}],
                    },
                ],
            },
        },
    }
    adv_repto = advisor.advise(repto_msg)
    assert "[C++先読み" in adv_repto.candidates[0].reason
    # ターゲット番号は実ゲーム配列の 0..2 に収まっていること
    for c in adv_repto.candidates:
        if c.command.startswith("PLAY ") and len(c.command.split()) == 3:
            assert int(c.command.split()[2]) in (0, 1, 2)

    # 2. スライムボス戦 5 スロット目 (idx=4) の AcidSlime_L が分裂しても bitset 例外にならないこと
    slime5_msg = json.loads(json.dumps(repto_msg))
    slime5_msg["game_state"]["floor"] = 16
    slime5_msg["game_state"]["room_type"] = "MonsterRoomBoss"
    slime5_msg["game_state"]["combat_state"]["monsters"] = [
        {"id": "SpikeSlime_M", "name": "SpikeSlime_M", "current_hp": 27, "max_hp": 32, "block": 0, "is_gone": False, "half_dead": False, "intent": "DEBUFF", "move_base_damage": -1, "move_hits": 1, "powers": []},
        {"id": "SpikeSlime_L", "name": "SpikeSlime_L", "current_hp": 0, "max_hp": 70, "block": 0, "is_gone": True, "half_dead": False, "intent": "DEBUFF", "move_base_damage": -1, "move_hits": 1, "powers": []},
        {"id": "SpikeSlime_M", "name": "SpikeSlime_M", "current_hp": 27, "max_hp": 32, "block": 0, "is_gone": False, "half_dead": False, "intent": "DEBUFF", "move_base_damage": -1, "move_hits": 1, "powers": []},
        {"id": "SlimeBoss", "name": "SlimeBoss", "current_hp": 0, "max_hp": 150, "block": 0, "is_gone": True, "half_dead": False, "intent": "UNKNOWN", "move_base_damage": -1, "move_hits": 1, "powers": []},
        {"id": "AcidSlime_L", "name": "AcidSlime_L", "current_hp": 35, "max_hp": 70, "block": 0, "is_gone": False, "half_dead": False, "intent": "UNKNOWN", "move_base_damage": -1, "move_hits": 1, "powers": [{"id": "Split", "amount": -1}]},
    ]
    adv_slime = advisor.advise(slime5_msg)
    assert "[C++先読み" in adv_slime.candidates[0].reason
    assert advisor.last_fallback_reason is None

    # 3. 神経衰弱 (Match and Keep!) 最適ソルバー検証
    def _mk_msg(choices: list[str]) -> dict:
        return {
            "in_game": True,
            "ready_for_command": True,
            "available_commands": ["choose"],
            "game_state": {
                "act": 3, "floor": 36, "ascension_level": 20,
                "current_hp": 53, "max_hp": 75, "gold": 100,
                "room_type": "EventRoom", "screen_type": "EVENT",
                "choice_list": choices,
                "screen_state": {"event_id": "Match and Keep!"},
                "keys": {}, "deck": [], "relics": [], "potions": [],
            },
        }

    # 既知ハズレ札 (barricade, bash) がある状態で1枚目は未公開 card2 を選ぶ
    adv_m1 = advisor.advise(_mk_msg(["barricade", "bash", "card2", "card3", "card4", "card5"]))
    assert adv_m1.best_command == "CHOOSE 2"

    # 既知の強カードペア (shrug it off × 2) が揃ったら、1枚目 -> 2枚目で確定獲得
    adv_m2 = advisor.advise(_mk_msg(["bash", "shrug it off", "card2", "shrug it off", "card4", "card5"]))
    assert adv_m2.best_command == "CHOOSE 1"
    # 2枚目選択（index 1 が消えて index 2 がもう片方の shrug it off）
    adv_m3 = advisor.advise(_mk_msg(["bash", "card2", "shrug it off", "card4", "card5"]))
    assert adv_m3.best_command == "CHOOSE 2"

    # 呪いペア (pain × 2) は絶対に踏まず未公開 card2 を選ぶ
    adv_m4 = advisor.advise(_mk_msg(["pain", "pain", "card2", "card3", "card4", "card5"]))
    assert adv_m4.best_command == "CHOOSE 2"


def test_debug_intent_attack_and_headbutt_pv_coordination() -> None:
    """1T目の intent='DEBUG' 攻撃見落とし修正と Headbutt PV -> GRID 連携の回帰テスト。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=1)

    # 1. intent="DEBUG" でも move_base_damage=8, 7 が入っていれば攻撃として認識し、無防備ENDしないこと
    debug_intent_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1, "floor": 4, "ascension_level": 20,
            "current_hp": 75, "max_hp": 75, "gold": 120,
            "room_type": "MonsterRoom", "screen_type": "NONE",
            "keys": {}, "deck": [],
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [
                {"id": "LiquidMemories", "name": "記憶の液体", "can_use": True, "requires_target": False},
            ],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 75, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [
                    {"id": "Cleave", "name": "なぎ払い", "upgrades": 0, "cost": 1},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                ],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "FuzzyLouseDefensive", "name": "寄生虫", "current_hp": 1, "max_hp": 1,
                        "block": 0, "is_gone": False, "half_dead": False,
                        "intent": "DEBUG", "move_base_damage": 8, "move_adjusted_damage": 8, "move_hits": 1,
                        "powers": [{"id": "Curl Up", "amount": 10}],
                    },
                    {
                        "id": "FuzzyLouseDefensive", "name": "寄生虫", "current_hp": 1, "max_hp": 1,
                        "block": 0, "is_gone": False, "half_dead": False,
                        "intent": "DEBUG", "move_base_damage": 7, "move_adjusted_damage": 7, "move_hits": 1,
                        "powers": [{"id": "Curl Up", "amount": 9}],
                    },
                ],
            },
        },
    }
    parsed_s, _ = parse_comm_message(debug_intent_msg)
    assert parsed_s["battle"]["total_incoming_damage"] == 15
    adv_d = advisor.advise(debug_intent_msg)
    assert adv_d.best_command != "END"

    # 2. C++ PV に { HEADBUTT (0) } (discard_pile[0] = Defend_R) が入った直後の GRID で Defend を計画通り選ぶこと
    from spire_ai.bridge.comm_advisor import AdviceCandidate
    fake_msg = {
        "game_state": {
            "combat_state": {
                "discard_pile": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "type": "SKILL", "rarity": "BASIC"},
                    {"id": "Anger", "name": "怒り", "upgrades": 0, "type": "ATTACK", "rarity": "COMMON"},
                ]
            }
        }
    }
    advisor._capture_planned_combat_pick(
        {"floor_num": 10},
        fake_msg,
        AdviceCandidate(
            rank=1, action_index=0, command="PLAY 1 0", label="Play Headbutt",
            score=100.0, reason="test",
            pv=["{ use card (0) (Headbutt,0,1,1) -> (0) LAGAVULIN }", "{ HEADBUTT (0)  }"],
        ),
    )
    grid_msg = {
        "in_game": True, "ready_for_command": True, "available_commands": ["choose"],
        "game_state": {
            "act": 1, "floor": 10, "ascension_level": 20, "current_hp": 50, "max_hp": 75, "gold": 100,
            "room_type": "MonsterRoomElite", "screen_type": "GRID",
            "choice_list": ["防御", "怒り"],
            "screen_state": {
                "for_upgrade": False, "for_purge": False, "for_transform": False,
                "num_cards": 1, "confirm_up": False,
                "cards": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "type": "SKILL", "rarity": "BASIC"},
                    {"id": "Anger", "name": "怒り", "upgrades": 0, "type": "ATTACK", "rarity": "COMMON"},
                ],
            },
            "combat_state": {"turn": 4, "player": {"current_hp": 50, "max_hp": 75, "energy": 1, "block": 6, "powers": []}, "hand": [], "monsters": []},
            "keys": {}, "deck": [], "relics": [], "potions": [],
        },
    }
    adv_grid = advisor.advise(grid_msg)
    assert adv_grid.best_command == "CHOOSE 0"  # Anger ではなく計画通り Defend を回収
    assert "C++先読み計画通り" in adv_grid.candidates[0].reason


def test_astrolabe_multi_select_grid_no_toggle_loop() -> None:
    """アストロラーベ（全フラグFalse・num_cards=3）でStrikeを3枚重複なく選びCONFIRMできること。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True)
    cards = [
        {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "uuid": "u-s1", "type": "ATTACK", "rarity": "BASIC"},
        {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "uuid": "u-s2", "type": "ATTACK", "rarity": "BASIC"},
        {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "uuid": "u-s3", "type": "ATTACK", "rarity": "BASIC"},
        {"id": "Bash", "name": "強打+", "upgrades": 1, "uuid": "u-b1", "type": "ATTACK", "rarity": "BASIC"},
        {"id": "Shockwave", "name": "衝撃波", "upgrades": 0, "uuid": "u-sw1", "type": "SKILL", "rarity": "UNCOMMON"},
    ]

    def _make_astro_msg(selected: list[dict], avail: list[str]) -> dict:
        return {
            "in_game": True, "ready_for_command": True, "available_commands": avail,
            "game_state": {
                "act": 1, "floor": 17, "ascension_level": 20, "current_hp": 70, "max_hp": 75, "gold": 100,
                "room_type": "TreasureRoomBoss", "screen_type": "GRID",
                "choice_list": [c["name"] for c in cards],
                "screen_state": {
                    "cards": cards,
                    "selected_cards": selected,
                    "for_upgrade": False,
                    "for_purge": False,
                    "for_transform": False,
                    "any_number": False,
                    "confirm_up": ("confirm" in avail),
                    "num_cards": 3,
                },
                "keys": {}, "deck": cards,
                "relics": [{"id": "Astrolabe", "name": "アストロラーベ", "counter": -1}],
                "potions": [],
            },
        }

    # 0枚選択 -> TRANSFORM 判定で Shockwave ではなく Strike#0 (CHOOSE 0) を選択
    adv0 = advisor.advise(_make_astro_msg([], ["choose"]))
    assert adv0.state["card_select"]["select_type"] == "TRANSFORM"
    assert adv0.best_command == "CHOOSE 0"

    # 1枚選択済み (u-s1) -> トグル解除せず未選択の Strike#1 (CHOOSE 1) を選択
    adv1 = advisor.advise(_make_astro_msg([cards[0]], ["choose"]))
    assert adv1.best_command == "CHOOSE 1"

    # 2枚選択済み (u-s1, u-s2) -> 未選択の Strike#2 (CHOOSE 2) を選択
    adv2 = advisor.advise(_make_astro_msg([cards[0], cards[1]], ["choose"]))
    assert adv2.best_command == "CHOOSE 2"

    # 3枚選択完了後 (confirm 出現) -> CONFIRM を選択
    adv3 = advisor.advise(_make_astro_msg([cards[0], cards[1], cards[2]], ["choose", "confirm"]))
    assert adv3.best_command == "CONFIRM"


def test_cpp_search_flex_before_attacks_and_headbutt() -> None:
    """0コストのFlex+とHeadbutt等の攻撃カードが手札にある際、攻撃より先にFlex+を優先できること。"""
    # シナリオ 1: Headbutt(9) + Strike(6) + Flex+(+4) vs HP23 の敵 -> Flex+先行のみ確定リーサル(13+10=23)
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=1)
    lethal_flex_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1, "floor": 5, "ascension_level": 20, "current_hp": 50, "max_hp": 75, "gold": 100,
            "room_type": "MonsterRoom", "screen_type": "NONE", "keys": {}, "deck": [], "relics": [], "potions": [],
            "combat_state": {
                "turn": 2,
                "player": {"current_hp": 50, "max_hp": 75, "energy": 2, "block": 0, "powers": []},
                "hand": [
                    {"id": "Headbutt", "name": "ヘッドバット", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Flex", "name": "フレックス+", "upgrades": 1, "cost": 0, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                ],
                "discard_pile": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                    {"id": "Cleave", "name": "なぎ払い", "upgrades": 0, "cost": 1},
                    {"id": "Bash", "name": "強打", "upgrades": 0, "cost": 2},
                    {"id": "Anger", "name": "怒り", "upgrades": 0, "cost": 0},
                    {"id": "Shrug It Off", "name": "受け流し", "upgrades": 0, "cost": 1},
                ],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "JawWorm", "name": "ジョーワーム", "current_hp": 23, "max_hp": 44, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK",
                        "move_base_damage": 12, "move_adjusted_damage": 12, "move_hits": 1, "powers": [],
                    }
                ],
            },
        },
    }
    adv1 = advisor.advise(lethal_flex_msg)
    assert adv1.best_command == "PLAY 3"
    assert adv1.candidates[0].win_rate == 1.0

    # シナリオ 2: F18 ビャード×3 + 捨て札8枚(Reaper含む) の分岐が多い盤面でも、攻撃カード(Headbutt/Cleave)をFlex+より先に打たないこと
    byrd_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 2, "floor": 18, "ascension_level": 20, "current_hp": 65, "max_hp": 75, "gold": 120,
            "room_type": "MonsterRoom", "screen_type": "NONE", "keys": {}, "deck": [],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド"}], "potions": [],
            "combat_state": {
                "turn": 3,
                "player": {"current_hp": 65, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Headbutt", "name": "ヘッドバット", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Disarm", "name": "武装解除", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "SKILL"},
                    {"id": "Flex", "name": "フレックス+", "upgrades": 1, "cost": 0, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Cleave", "name": "なぎ払い", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "ATTACK"},
                ],
                "draw_pile": [
                    {"id": "AscendersBane", "name": "アセンダーの災厄", "upgrades": 0, "cost": -2},
                    {"id": "Battle Trance", "name": "戦闘トランス", "upgrades": 0, "cost": 0},
                    {"id": "Shrug It Off", "name": "受け流し", "upgrades": 0, "cost": 1},
                    {"id": "Anger", "name": "怒り", "upgrades": 0, "cost": 0},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                ],
                "discard_pile": [
                    {"id": "Cleave", "name": "なぎ払い", "upgrades": 0, "cost": 1},
                    {"id": "Twin Strike", "name": "ツインストライク+", "upgrades": 1, "cost": 1},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Reaper", "name": "死神", "upgrades": 0, "cost": 2},
                    {"id": "Ghostly Armor", "name": "霊体の鎧+", "upgrades": 1, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                    {"id": "Bash", "name": "強打+", "upgrades": 1, "cost": 2},
                ],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Byrd", "name": "ビャード", "current_hp": 22, "max_hp": 31, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK",
                        "move_base_damage": 10, "move_adjusted_damage": 10, "move_hits": 1,
                        "powers": [{"id": "Vulnerable", "amount": 2}, {"id": "Flight", "amount": 4}],
                    },
                    {
                        "id": "Byrd", "name": "ビャード", "current_hp": 23, "max_hp": 31, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "BUFF",
                        "move_base_damage": -1, "move_adjusted_damage": -1, "move_hits": 1,
                        "powers": [{"id": "Vulnerable", "amount": 2}, {"id": "Flight", "amount": 4}],
                    },
                    {
                        "id": "Byrd", "name": "ビャード", "current_hp": 24, "max_hp": 31, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK",
                        "move_base_damage": 0, "move_adjusted_damage": 0, "move_hits": 6,
                        "powers": [{"id": "Vulnerable", "amount": 2}, {"id": "Flight", "amount": 4}],
                    },
                ],
            },
        },
    }
    for _ in range(5):
        adv2 = advisor.advise(byrd_msg)
        # 1位が攻撃カード（PLAY 1 ...=Headbutt / PLAY 5=Cleave）にならないこと
        assert not adv2.best_command.startswith("PLAY 1 ")
        assert adv2.best_command != "PLAY 5"


def test_combat_potion_card_reward_does_not_skip_post_combat_reward() -> None:
    """戦闘中ポーション(AttackPotion等)のCARD_REWARDでスキップせず獲得し、戦闘後のカード報酬も開けること。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True)

    # 1. F27 戦闘中 AttackPotion による一時 CARD_REWARD（room_phase=COMBAT）
    combat_potion_reward_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "skip"],
        "game_state": {
            "act": 2, "floor": 27, "ascension_level": 20, "current_hp": 65, "max_hp": 75, "gold": 120,
            "room_type": "MonsterRoom", "room_phase": "COMBAT", "screen_type": "CARD_REWARD",
            "choice_list": ["アッパーカット", "霊魂切断", "ボディスラム"],
            "screen_state": {
                "bowl_available": False,
                "skip_available": True,
                "cards": [
                    {"id": "Uppercut", "name": "アッパーカット", "upgrades": 0, "cost": 2, "type": "ATTACK", "rarity": "UNCOMMON"},
                    {"id": "Sever Soul", "name": "霊魂切断", "upgrades": 0, "cost": 2, "type": "ATTACK", "rarity": "UNCOMMON"},
                    {"id": "Body Slam", "name": "ボディスラム", "upgrades": 0, "cost": 1, "type": "ATTACK", "rarity": "COMMON"},
                ],
            },
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 65, "max_hp": 75, "energy": 1, "block": 0, "powers": []},
                "hand": [],
                "monsters": [],
            },
            "keys": {}, "deck": [{"id": "Strike_R", "name": "ストライク", "upgrades": 0}] * 25,
            "relics": [], "potions": [],
        },
    }
    adv_pot = advisor.advise(combat_potion_reward_msg)
    assert adv_pot.state["is_combat_card_reward"] is True
    assert adv_pot.best_command == "CHOOSE 0"  # スキップせず 0コスト即戦力の Uppercut を獲得

    # 2. 同じ F27 の戦闘終了後 COMBAT_REWARD（カード報酬が 2 個ある Prayer Wheel 相当）
    post_combat_two_cards = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "proceed"],
        "game_state": {
            "act": 2, "floor": 27, "ascension_level": 20, "current_hp": 65, "max_hp": 75, "gold": 135,
            "room_type": "MonsterRoom", "room_phase": "COMPLETE", "screen_type": "COMBAT_REWARD",
            "choice_list": ["card", "card"],
            "screen_state": {"rewards": [{"reward_type": "CARD"}, {"reward_type": "CARD"}]},
            "keys": {}, "deck": [{"id": "Strike_R", "name": "ストライク", "upgrades": 0}] * 25,
            "relics": [], "potions": [],
        },
    }
    adv_open1 = advisor.advise(post_combat_two_cards)
    assert adv_open1.best_command == "CHOOSE 0"  # 1つ目のカード報酬を開く

    # 3. 本物の戦闘後 CARD_REWARD（room_phase=COMPLETE）で微妙カードばかり -> SKIP
    normal_skip_reward = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "skip"],
        "game_state": {
            "act": 2, "floor": 27, "ascension_level": 20, "current_hp": 65, "max_hp": 75, "gold": 135,
            "room_type": "MonsterRoom", "room_phase": "COMPLETE", "screen_type": "CARD_REWARD",
            "choice_list": ["クラッシュ", "ワイルドストライク", "激突"],
            "screen_state": {
                "bowl_available": False,
                "skip_available": True,
                "cards": [
                    {"id": "Clash", "name": "クラッシュ", "upgrades": 0, "cost": 0, "type": "ATTACK", "rarity": "COMMON"},
                    {"id": "Wild Strike", "name": "ワイルドストライク", "upgrades": 0, "cost": 1, "type": "ATTACK", "rarity": "COMMON"},
                    {"id": "Searing Blow", "name": "灼熱の一撃", "upgrades": 0, "cost": 2, "type": "ATTACK", "rarity": "UNCOMMON"},
                ],
            },
            "keys": {}, "deck": [{"id": "Strike_R", "name": "ストライク", "upgrades": 0}] * 25,
            "relics": [], "potions": [],
        },
    }
    adv_skip1 = advisor.advise(normal_skip_reward)
    assert adv_skip1.state["is_combat_card_reward"] is False
    assert adv_skip1.best_command == "SKIP"

    # 4. COMBAT_REWARD に戻ると 1つ目(CHOOSE 0)はスキップ済みなので 2つ目(CHOOSE 1)を開く
    adv_open2 = advisor.advise(post_combat_two_cards)
    assert adv_open2.best_command == "CHOOSE 1"

    # 5. 2つ目も SKIP すると、戻った COMBAT_REWARD で無限ループせず PROCEED を選ぶ
    adv_skip2 = advisor.advise(normal_skip_reward)
    assert adv_skip2.best_command == "SKIP"
    adv_done = advisor.advise(post_combat_two_cards)
    assert adv_done.best_command == "PROCEED"


def test_autoplay_delay_event_effect_guard_and_web_api() -> None:
    """イベント遷移時のエフェクト完了最低待機と、Web API からのウェイト変更・待機キャンセルを検証する。"""
    def _dummy_advice(raw_screen: str) -> OracleAdvice:
        return OracleAdvice(
            mode="STEAM_COMM", in_game=True, in_battle=(raw_screen == "NONE"),
            screen_state=raw_screen, act=2, floor_num=31, cur_hp=40, max_hp=40,
            gold=100, ascension=20, keys={"red": False, "green": False, "blue": False},
            deck_size=24, relic_count=10, win_prob=None, expected_floor=None,
            battle_hp_ratio=None, best_command="CHOOSE 0", best_action_index=0,
            headline="test", candidates=[], state={"raw_screen_type": raw_screen},
        )

    # 通常戦闘はユーザー指定ウェイトそのまま
    assert compute_autoplay_delay_sec(_dummy_advice("NONE"), 0, "NONE") == 0.0
    assert compute_autoplay_delay_sec(_dummy_advice("NONE"), 1500, "NONE") == 1.5

    # イベント結果直後（EVENT -> EVENT, EVENT -> MAP）は 0ms 指定でも最低 1.5s 確保
    assert compute_autoplay_delay_sec(_dummy_advice("EVENT"), 0, "EVENT") == EVENT_EFFECT_MIN_DELAY_SEC
    assert compute_autoplay_delay_sec(_dummy_advice("MAP"), 0, "EVENT") == EVENT_EFFECT_MIN_DELAY_SEC
    assert compute_autoplay_delay_sec(_dummy_advice("EVENT"), 2500, "EVENT") == 2.5

    # Web API (/api/autoplay) で enabled を変えずに delay_ms だけリアルタイム更新できること
    shared = CommSharedState(has_nn=False, autoplay=False, autoplay_delay_ms=0)
    shared.update_advice(_dummy_advice("NONE"))
    router = AdvisorRouter(comm_state=shared)

    status, _, raw = router.handle_post("/api/autoplay", {"delay_ms": 1500})
    assert status == 200
    payload = json.loads(raw.decode("utf-8"))
    assert payload["meta"]["autoplay"] is False
    assert payload["meta"]["autoplay_delay_ms"] == 1500

    # 待機中に autoplay=False に切り替えると即座に中断して False を返すこと
    shared.set_autoplay(enabled=True)
    shared.update_advice(_dummy_advice("EVENT"))
    ver = shared.get_state_version()

    def _cancel_soon() -> None:
        time.sleep(0.08)
        shared.set_autoplay(enabled=False)

    t = threading.Thread(target=_cancel_soon, daemon=True)
    t.start()
    t0 = time.monotonic()
    ok = shared.wait_for_autoplay_send(ver, delay_sec=1.5)
    elapsed = time.monotonic() - t0
    t.join(timeout=1.0)
    assert ok is False
    assert elapsed < 0.6


def test_cpp_search_flex_dominance_boss_lookahead_and_enrage_exception() -> None:
    """ボス戦2ターン先読みでもFlex+が攻撃カードに逆転されず、逆にGremlin Nob(Enrage)では例外扱いされること。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=8, search_lookahead=2)

    # 1. ボス戦(Champ, lookahead=2): Flex+ と Twin Strike / Cleave / Headbutt があるとき攻撃カードが Flex+ を抜かないこと
    champ_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 2, "floor": 33, "ascension_level": 20, "current_hp": 40, "max_hp": 40, "gold": 100,
            "room_type": "MonsterRoomBoss", "screen_type": "NONE", "keys": {}, "deck": [],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド"}], "potions": [],
            "combat_state": {
                "turn": 5,
                "player": {
                    "current_hp": 40, "max_hp": 40, "energy": 2, "block": 9,
                    "powers": [{"id": "Strength", "amount": 4}, {"id": "Weakened", "amount": 2}],
                },
                "hand": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Cleave", "name": "なぎ払い", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "ATTACK"},
                    {"id": "Headbutt", "name": "ヘッドバット", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Flex", "name": "フレックス+", "upgrades": 1, "cost": 0, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Twin Strike", "name": "ツインストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                ],
                "draw_pile": [
                    {"id": "Anger", "name": "怒り", "upgrades": 0, "cost": 0},
                    {"id": "Shrug It Off", "name": "受け流し", "upgrades": 0, "cost": 1},
                    {"id": "Spot Weakness", "name": "弱点発見+", "upgrades": 1, "cost": 1},
                ],
                "discard_pile": [
                    {"id": "Battle Trance", "name": "バトルトランス+", "upgrades": 1, "cost": 0},
                    {"id": "Reaper", "name": "死神+", "upgrades": 1, "cost": 2},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                ],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Champ", "name": "チャンプ", "current_hp": 339, "max_hp": 440, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK_DEBUFF",
                        "move_base_damage": 9, "move_adjusted_damage": 9, "move_hits": 1, "powers": [],
                    }
                ],
            },
        },
    }
    for _ in range(4):
        adv = advisor.advise(champ_msg)
        # 攻撃カード(PLAY 2=Cleave, PLAY 3 0=Headbutt, PLAY 5 0=Twin Strike)が1位にならないこと
        assert adv.best_command not in ("PLAY 2", "PLAY 3 0", "PLAY 5 0")

    # 2. 例外盤面: Gremlin Nob (Enrage 3) に対し残りHP70・手札 Flex(未強化+2) + Strike(6) のみでは
    #    Enrage で敵筋力+3 を与えてしまうため、Flex 強制にならず Strike 先行も許容されること
    nob_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1, "floor": 7, "ascension_level": 20, "current_hp": 70, "max_hp": 75, "gold": 100,
            "room_type": "MonsterRoomElite", "screen_type": "NONE", "keys": {}, "deck": [], "relics": [], "potions": [],
            "combat_state": {
                "turn": 2,
                "player": {"current_hp": 70, "max_hp": 75, "energy": 1, "block": 0, "powers": []},
                "hand": [
                    {"id": "Flex", "name": "フレックス", "upgrades": 0, "cost": 0, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                ],
                "draw_pile": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                ],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "GremlinNob", "name": "グレムリンノブ", "current_hp": 70, "max_hp": 85, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK",
                        "move_base_damage": 16, "move_adjusted_damage": 16, "move_hits": 1,
                        "powers": [{"id": "Anger", "amount": 3}],
                    }
                ],
            },
        },
    }
    adv_nob = advisor.advise(nob_msg)
    assert adv_nob.best_command == "PLAY 2 0"  # Enrage 誘発を避けて Strike のみ実行


def test_overlay_markers_and_separate_battle_macro_delays() -> None:
    """透過オーバーレイの印座標生成・戦闘/非戦闘ウェイト分離・オーバーレイON/OFF連携を検証する。"""
    def _mk_advice(
        raw_screen: str,
        in_battle: bool,
        best_cmd: str,
        cands: list[AdviceCandidate],
        extra_state: dict | None = None,
    ) -> OracleAdvice:
        st = {"raw_screen_type": raw_screen}
        if extra_state:
            st.update(extra_state)
        return OracleAdvice(
            mode="STEAM_COMM", in_game=True, in_battle=in_battle,
            screen_state=raw_screen, act=2, floor_num=25, cur_hp=60, max_hp=75,
            gold=150, ascension=20, keys={"red": False, "green": False, "blue": False},
            deck_size=20, relic_count=8, win_prob=None, expected_floor=None,
            battle_hp_ratio=None, best_command=best_cmd, best_action_index=0,
            headline="test", candidates=cands, state=st,
        )

    # 1. 戦闘中: PLAY 2 1 -> 手札枠 + 敵ターゲット枠の 2 つが生成される
    battle_adv = _mk_advice(
        "NONE", True, "PLAY 2 1",
        [AdviceCandidate(rank=1, action_index=0, command="PLAY 2 1", label="Play 強打+ -> ビャード", score=100.0, reason="期待残HP 60.0")],
        extra_state={
            "battle": {
                "hand": [{"name": "Strike"}, {"name": "Bash"}, {"name": "Defend"}],
                "monsters": [{"idx": 0, "alive": True}, {"idx": 1, "alive": True}],
            }
        },
    )
    ov_battle = compute_overlay_markers(battle_adv, is_autoplay=True, delay_sec=0.4)
    assert ov_battle is not None
    assert len(ov_battle.boxes) == 2
    assert "▼ [2]" in ov_battle.boxes[0].tag
    assert "TARGET" in ov_battle.boxes[1].tag
    assert "0.4s後" in ov_battle.title

    # 2. カード報酬 (3択): CHOOSE 1 -> 中央カードに枠が生成される
    card_adv = _mk_advice(
        "CARD_REWARD", False, "CHOOSE 1",
        [
            AdviceCandidate(rank=1, action_index=1, command="CHOOSE 1", label="Pick Card: Shockwave (衝撃波)", score=84.0, reason="NN勝率 +1.2%"),
            AdviceCandidate(rank=2, action_index=0, command="CHOOSE 0", label="Pick Card: Strike", score=40.0, reason=""),
            AdviceCandidate(rank=3, action_index=2, command="CHOOSE 2", label="Pick Card: Defend", score=40.0, reason=""),
        ],
    )
    ov_card = compute_overlay_markers(card_adv, is_autoplay=True, delay_sec=1.2)
    assert ov_card is not None
    assert len(ov_card.boxes) == 1
    assert 0.40 <= (ov_card.boxes[0].x1 + ov_card.boxes[0].x2) / 2.0 <= 0.60

    # 3. マップ画面: 横列ガイド＋縦ガイド線＋予測マス枠が生成される
    map_adv = _mk_advice(
        "MAP", False, "CHOOSE 0",
        [AdviceCandidate(rank=1, action_index=0, command="CHOOSE 0", label="Map (5,4) ELITE", score=95.0, reason="DP先読み")],
    )
    ov_map = compute_overlay_markers(map_adv, is_autoplay=True, delay_sec=1.2)
    assert ov_map is not None
    assert "右端" in ov_map.title and "列 6/7" in ov_map.title
    assert len(ov_map.lines) == 1
    assert len(ov_map.boxes) == 1

    # 3b. 右の敵撃破後に左の敵(idx=0)だけ残った場合も元の左スロット座標(x<0.70)を維持すること
    left_rem_adv = _mk_advice(
        "NONE", True, "PLAY 1 0",
        [AdviceCandidate(rank=1, action_index=0, command="PLAY 1 0", label="Play ストライク -> スライムS", score=100.0, reason="")],
        extra_state={
            "battle": {
                "hand": [{"name": "Strike"}],
                "monsters": [{"idx": 0, "alive": True}, {"idx": 1, "alive": False}],
            }
        },
    )
    ov_left = compute_overlay_markers(left_rem_adv)
    assert ov_left is not None and len(ov_left.boxes) == 2
    assert (ov_left.boxes[1].x1 + ov_left.boxes[1].x2) / 2.0 < 0.70

    # 3c. Neow(左寄せ) vs 通常イベント(右寄せ・ロック行あり)
    neow_adv = _mk_advice(
        "EVENT", False, "CHOOSE 0",
        [AdviceCandidate(rank=1, action_index=0, command="CHOOSE 0", label="Event Option #0: 話す", score=50.0, reason="")],
        extra_state={"cur_room": "NeowRoom", "event_id": "Neow Event", "event_options": [{"choice_index": 0, "disabled": False}]},
    )
    ov_neow = compute_overlay_markers(neow_adv)
    assert ov_neow is not None and ov_neow.boxes[0].x1 < 0.15

    idol_adv = _mk_advice(
        "EVENT", False, "CHOOSE 0",
        [AdviceCandidate(rank=1, action_index=0, command="CHOOSE 0", label="Event Option #0: 取る", score=50.0, reason="")],
        extra_state={
            "cur_room": "EventRoom",
            "event_id": "Golden Idol",
            "event_options": [{"choice_index": None, "disabled": True}, {"choice_index": 0, "disabled": False}],
        },
    )
    ov_idol = compute_overlay_markers(idol_adv)
    assert ov_idol is not None and ov_idol.boxes[0].x1 > 0.40

    # 3d. ショップ画面（カード除去・レリック購入・立ち去る）の枠が生成されること
    shop_purge_adv = _mk_advice(
        "SHOP_SCREEN", False, "CHOOSE 0",
        [AdviceCandidate(rank=1, action_index=0, command="CHOOSE 0", label="Remove Card (75g)", score=120.0, reason="呪い削除")],
        extra_state={"shop_slots": {"CHOOSE 0": {"kind": "purge", "slot": 0}, "CHOOSE 7": {"kind": "relic", "slot": 0}}},
    )
    ov_purge = compute_overlay_markers(shop_purge_adv)
    assert ov_purge is not None and len(ov_purge.boxes) == 1 and ov_purge.boxes[0].x1 >= 0.74

    ov_relic = compute_overlay_markers(shop_purge_adv, command="CHOOSE 7")
    assert ov_relic is not None and len(ov_relic.boxes) == 1 and 0.48 <= ov_relic.boxes[0].x1 <= 0.56

    ov_leave = compute_overlay_markers(shop_purge_adv, command="LEAVE")
    assert ov_leave is not None and len(ov_leave.boxes) == 1 and ov_leave.boxes[0].x1 < 0.05

    # 4. 戦闘ウェイト(0ms) と 非戦闘ウェイト(1200ms) が独立して機能する
    assert compute_autoplay_delay_sec(battle_adv, 0, "NONE", macro_delay_ms=1200) == 0.0
    assert compute_autoplay_delay_sec(card_adv, 0, "COMBAT_REWARD", macro_delay_ms=1200) == 1.2
    assert compute_autoplay_delay_sec(map_adv, 0, "EVENT", macro_delay_ms=600) == EVENT_EFFECT_MIN_DELAY_SEC

    # 5. /api/autoplay で macro_delay_ms と overlay_enabled を更新できコールバックが発火する
    toggled: list[bool] = []
    shared = CommSharedState(
        has_nn=False,
        autoplay=False,
        autoplay_delay_ms=0,
        macro_delay_ms=1200,
        overlay_enabled=True,
        on_overlay_toggle=toggled.append,
    )
    router = AdvisorRouter(comm_state=shared)
    status, _, raw = router.handle_post("/api/autoplay", {"macro_delay_ms": 2000, "overlay_enabled": False})
    assert status == 200
    payload = json.loads(raw.decode("utf-8"))
    assert payload["meta"]["macro_delay_ms"] == 2000
    assert payload["meta"]["overlay_enabled"] is False
    assert toggled == [False]


def test_cpp_search_prefers_killing_attacker_over_horizon_victory_bonus() -> None:
    """勝利ボーナスのホライゾン効果で攻撃敵を放置せず、攻撃してくる敵0(HP22)を確実に撃破すること。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=8, search_lookahead=1)
    fungi_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1, "floor": 13, "ascension_level": 20, "current_hp": 47, "max_hp": 75, "gold": 150,
            "room_type": "MonsterRoom", "screen_type": "NONE", "keys": {}, "deck": [],
            "relics": [{"id": "Burning Blood", "name": "バーニングブラッド"}], "potions": [],
            "combat_state": {
                "turn": 3,
                "player": {"current_hp": 47, "max_hp": 75, "energy": 3, "block": 0, "powers": [{"id": "Vulnerable", "amount": 1}]},
                "hand": [
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Bash", "name": "強打+", "upgrades": 1, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Hemokinesis", "name": "ヘモキネシス", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Barricade", "name": "バリケード", "upgrades": 0, "cost": 3, "is_playable": True, "has_target": False, "type": "POWER"},
                ],
                "draw_pile": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                    {"id": "Shrug It Off", "name": "受け流し", "upgrades": 0, "cost": 1},
                    {"id": "Anger", "name": "怒り+", "upgrades": 1, "cost": 0},
                ],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "FungiBeast", "name": "キノコビースト", "current_hp": 22, "max_hp": 28, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK",
                        "move_base_damage": 11, "move_adjusted_damage": 16, "move_hits": 1,
                        "powers": [{"id": "Spore Cloud", "amount": 2}, {"id": "Strength", "amount": 5}],
                    },
                    {
                        "id": "FungiBeast", "name": "キノコビースト", "current_hp": 28, "max_hp": 28, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "BUFF",
                        "move_base_damage": -1, "move_adjusted_damage": -1, "move_hits": 1,
                        "powers": [{"id": "Spore Cloud", "amount": 2}],
                    },
                ],
            },
        },
    }
    adv = advisor.advise(fungi_msg)
    # 攻撃16の敵0を撃破する手（Bash+->敵0 または Hemokinesis->敵0）を必ず1位に選ぶこと
    assert adv.best_command in ("PLAY 3 0", "PLAY 4 0")


def test_comm_battle_neural_reranking_with_afterstates() -> None:
    """実機戦闘スナップショットでも C++ 1手後盤面生成 + SpireOracleNet 再ランキングが動作すること。"""
    model = SpireOracleNet(OracleModelConfig())
    evaluator = OracleEvaluator(model=model, device="cpu")
    advisor = CommAdvisor(evaluator=evaluator, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=1, nn_battle_bonus=25.0)

    battle_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 1, "floor": 4, "ascension_level": 20, "current_hp": 60, "max_hp": 75, "gold": 100,
            "room_type": "MonsterRoom", "screen_type": "NONE", "keys": {},
            "deck": [{"id": "Strike_R", "name": "Strike", "upgrades": 0}] * 5,
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [],
            "combat_state": {
                "turn": 1,
                "player": {"current_hp": 60, "max_hp": 75, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Bash", "name": "強打", "upgrades": 0, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [
                    {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1},
                ],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "JawWorm", "name": "ジョーワーム", "current_hp": 42, "max_hp": 44, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "ATTACK",
                        "move_base_damage": 12, "move_adjusted_damage": 12, "move_hits": 1, "powers": [],
                    }
                ],
            },
        },
    }
    adv = advisor.advise(battle_msg)
    assert adv.in_battle is True
    assert len(adv.candidates) >= 2
    assert "[C++先読み" in adv.candidates[0].reason
    assert any("NN終了HP" in c.reason for c in adv.candidates[:5])


def test_structured_neow_and_events_sim_and_real() -> None:
    """Sim(C++)とReal(CommunicationMod)の両方でネオー・イベントが構造化され、NN Afterstateと汎用評価が機能すること。"""
    from spire_ai.afterstate import build_sim_macro_afterstate
    from spire_ai.env import SpireEnvironment

    # 1. C++ Sim Floor 0 (Neow): 4択が構造化出力され、ラベルが具体化されていること
    env = SpireEnvironment(character="IRONCLAD", seed=4019, ascension=20)
    st = env.get_state()
    acts = env.get_legal_actions()
    assert st["screen_state"] == "EVENT_SCREEN"
    assert st["event"]["event_key"] == "NEOW"
    assert len(st["event"]["options"]) == 4
    assert all(a.label.startswith("Neow #") for a in acts)
    # 少なくとも1つの決定論的選択肢（100g / Remove / Upgrade / MaxHP / Lament 等）または構造化辞書が存在すること
    det_afters = [build_sim_macro_afterstate(st, a) for a in acts]
    assert len(det_afters) == 4

    model = SpireOracleNet(OracleModelConfig())
    evaluator = OracleEvaluator(model=model, device="cpu")
    advisor = CommAdvisor(evaluator=evaluator, target_heart=True, use_cpp_search=True)

    base_deck = (
        [{"id": "AscendersBane", "name": "Ascender's Bane", "upgrades": 0}]
        + [{"id": "Strike_R", "name": "Strike", "upgrades": 0}] * 4
        + [{"id": "Defend_R", "name": "Defend", "upgrades": 0}] * 4
        + [{"id": "Bash", "name": "Bash", "upgrades": 0}]
    )

    # 2. A20 霊廟 (The Mausoleum): Omamori 無しなら確定 Writhe を回避(CHOOSE 1)、Omamori 有りなら開封(CHOOSE 0)
    mausoleum_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose"],
        "game_state": {
            "act": 2, "floor": 21, "ascension_level": 20, "current_hp": 62, "max_hp": 75, "gold": 150,
            "room_type": "EventRoom", "screen_type": "EVENT",
            "choice_list": ["棺を開ける", "立ち去る"],
            "screen_state": {
                "event_id": "The Mausoleum",
                "options": [
                    {"choice_index": 0, "disabled": False, "text": "[棺を開ける] レリックを1つ得る。 #r100% : #r呪われる - #r苦悶 。"},
                    {"choice_index": 1, "disabled": False, "text": "[立ち去る] 何もしない。"},
                ],
            },
            "keys": {},
            "deck": base_deck,
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [],
        },
    }
    adv_m_no_oma = advisor.advise(mausoleum_msg)
    assert adv_m_no_oma.best_command == "CHOOSE 1"

    mausoleum_msg["game_state"]["relics"].append({"id": "Omamori", "name": "お守り", "counter": 2})
    adv_m_with_oma = advisor.advise(mausoleum_msg)
    assert adv_m_with_oma.best_command == "CHOOSE 0"

    # 3. 仮面強盗団 (Masked Bandits): HP十分 & 224G 所持なら全額没収(CHOOSE 0)ではなく戦闘(CHOOSE 1)を選ぶこと
    bandits_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose"],
        "game_state": {
            "act": 2, "floor": 25, "ascension_level": 20, "current_hp": 75, "max_hp": 75, "gold": 224,
            "room_type": "EventRoom", "screen_type": "EVENT",
            "choice_list": ["支払う", "戦う！"],
            "screen_state": {
                "event_id": "Masked Bandits",
                "options": [
                    {"choice_index": 0, "disabled": False, "text": "[支払う] #r所持金をすべて失う 。"},
                    {"choice_index": 1, "disabled": False, "text": "[戦う！]"},
                ],
            },
            "keys": {},
            "deck": base_deck,
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [],
        },
    }
    adv_bandits = advisor.advise(bandits_msg)
    assert adv_bandits.best_command == "CHOOSE 1"

    # 4. 古代の記述 (Back to Basics): 未強化初期札が8枚残っていれば全強化(CHOOSE 1)を選び、NN Afterstateが評価されること
    ancient_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose"],
        "game_state": {
            "act": 2, "floor": 19, "ascension_level": 20, "current_hp": 65, "max_hp": 75, "gold": 120,
            "room_type": "EventRoom", "screen_type": "EVENT",
            "choice_list": ["優雅", "質素"],
            "screen_state": {
                "event_id": "Back to Basics",
                "options": [
                    {"choice_index": 0, "disabled": False, "text": "[優雅] カードを1枚削除する。"},
                    {"choice_index": 1, "disabled": False, "text": "[質素] #gすべてのストライクと防御をアップグレードする 。"},
                ],
            },
            "keys": {},
            "deck": base_deck,
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [],
        },
    }
    adv_ancient = advisor.advise(ancient_msg)
    assert adv_ancient.best_command == "CHOOSE 1"
    assert "NN勝率" in adv_ancient.candidates[0].reason

    # 5. 物知りな頭蓋骨 (Knowing Skull): 低HP時は反復自傷せず退出(CHOOSE 3)を選ぶこと
    skull_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose"],
        "game_state": {
            "act": 2, "floor": 22, "ascension_level": 20, "current_hp": 29, "max_hp": 75, "gold": 180,
            "room_type": "EventRoom", "screen_type": "EVENT",
            "choice_list": ["富？", "成功？", "元気付け？", "どうやって出る？"],
            "screen_state": {
                "event_id": "Knowing Skull",
                "options": [
                    {"choice_index": 0, "disabled": False, "text": "[富？] 90ゴールドを得る。HPを8失う。"},
                    {"choice_index": 1, "disabled": False, "text": "[成功？] 無色カードを1枚得る。HPを7失う。"},
                    {"choice_index": 2, "disabled": False, "text": "[元気付け？] ポーションを1つ得る。HPを7失う。"},
                    {"choice_index": 3, "disabled": False, "text": "[どうやって出る？] HPを6失う。"},
                ],
            },
            "keys": {},
            "deck": base_deck,
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [],
        },
    }
    adv_skull = advisor.advise(skull_msg)
    assert adv_skull.best_command == "CHOOSE 3"


def test_zero_energy_whirlwind_pruning_and_pyramid_wound_handling() -> None:
    """エナジー0でのXコスト空撃ちが除外され、Runic Pyramid所持時にTrue Grit+がWound廃棄を優先すること。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=1)

    msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "end"],
        "game_state": {
            "act": 4, "floor": 56, "ascension_level": 20, "current_hp": 45, "max_hp": 80, "gold": 50,
            "room_type": "MonsterRoomBoss", "screen_type": "NONE", "keys": {},
            "deck": [],
            "relics": [{"id": "Runic Pyramid", "name": "Runic Pyramid", "counter": -1}],
            "potions": [],
            "combat_state": {
                "turn": 3,
                "player": {
                    "current_hp": 45, "max_hp": 80, "energy": 0, "block": 10,
                    "powers": [{"id": "Corruption", "amount": 1}],
                },
                "hand": [
                    {"id": "Defend_R", "name": "防御+", "upgrades": 1, "cost": 0, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Wound", "name": "負傷", "upgrades": 0, "cost": -2, "is_playable": False, "has_target": False, "type": "STATUS"},
                    {"id": "True Grit", "name": "不屈の闘志+", "upgrades": 1, "cost": 0, "is_playable": True, "has_target": False, "type": "SKILL"},
                    {"id": "Whirlwind", "name": "旋風刃", "upgrades": 0, "cost": -1, "is_playable": True, "has_target": False, "type": "ATTACK"},
                ],
                "draw_pile": [{"id": "Strike_R", "name": "Strike", "upgrades": 0, "cost": 1}] * 5,
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "CorruptHeart", "name": "腐敗の心臓", "current_hp": 500, "max_hp": 800, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "BUFF", "move_base_damage": -1, "move_hits": 0,
                        "powers": [{"id": "Invincible", "amount": 200}],
                    }
                ],
            },
        },
    }
    adv = advisor.advise(msg)
    # エナジー0のWhirlwind(PLAY 4)は候補から除外されていること
    assert all(c.command != "PLAY 4" for c in adv.candidates)
    # True Grit+ (PLAY 3) を使って手札のWoundを掃除しつつブロックを得る読み筋にEXHAUST_ONE (1)が含まれること
    top_tg = next(c for c in adv.candidates if c.command == "PLAY 3")
    assert any("EXHAUST_ONE (1)" in step for step in top_tg.pv)


def test_act4_shop_ascenders_bane_and_heart_demon_form_preservation() -> None:
    """A20ショップでAscender's Baneを呪い削除暴走せず、心臓戦でFiend FireがDemon Form+を丸焼きにせず、E=0でFlex Potionを空飲みしないこと。"""
    advisor = CommAdvisor(evaluator=None, target_heart=True, use_cpp_search=True, search_det=4, search_lookahead=2)

    # 1. Act 4 最終ショップ: Ascender's Bane しか無いデッキで 120g 削除より切り札ポーション補充を優先すること
    shop_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["choose", "leave"],
        "game_state": {
            "act": 4, "floor": 54, "ascension_level": 20, "current_hp": 80, "max_hp": 85, "gold": 150,
            "room_type": "ShopRoom", "screen_type": "SHOP_SCREEN",
            "choice_list": ["purge", "筋力ポーション"],
            "screen_state": {
                "purge_cost": 120,
                "cards": [],
                "relics": [],
                "potions": [{"id": "Strength Potion", "name": "筋力ポーション", "price": 55}],
            },
            "keys": {"ruby": True, "emerald": True, "sapphire": True},
            "deck": [
                {"id": "AscendersBane", "name": "Ascender's Bane", "upgrades": 0, "type": "CURSE"},
                {"id": "Defend_R", "name": "Defend", "upgrades": 0, "type": "SKILL"},
            ],
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [{"id": "Potion Slot", "name": "Potion Slot"}],
        },
    }
    adv_shop = advisor.advise(shop_msg)
    assert adv_shop.best_command == "CHOOSE 1"  # purge(CHOOSE 0)ではなくStrength Potion(CHOOSE 1)を買う

    # 2. 心臓戦バフターン(In=0, E=3): Fiend Fireで手札のDemon Form+を焼き捨てず、Demon Form+を展開すること
    heart_msg = {
        "in_game": True,
        "ready_for_command": True,
        "available_commands": ["play", "potion", "end"],
        "game_state": {
            "act": 4, "floor": 56, "ascension_level": 20, "current_hp": 75, "max_hp": 80, "gold": 20,
            "room_type": "MonsterRoomBoss", "screen_type": "NONE", "keys": {},
            "deck": [],
            "relics": [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}],
            "potions": [
                {"id": "SteroidPotion", "name": "フレックスポーション", "can_use": True, "requires_target": False},
            ],
            "combat_state": {
                "turn": 3,
                "player": {"current_hp": 75, "max_hp": 80, "energy": 3, "block": 10, "powers": []},
                "hand": [
                    {"id": "Fiend Fire", "name": "悪魔の炎", "upgrades": 1, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
                    {"id": "Demon Form", "name": "悪魔化+", "upgrades": 1, "cost": 3, "is_playable": True, "has_target": False, "type": "POWER"},
                    {"id": "Defend_R", "name": "防御", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
                ],
                "draw_pile": [
                    {"id": "Impervious", "name": "Impervious+", "upgrades": 1, "cost": 2},
                    {"id": "Shrug It Off", "name": "Shrug+", "upgrades": 1, "cost": 1},
                ] * 3,
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "CorruptHeart", "name": "腐敗の心臓", "current_hp": 720, "max_hp": 800, "block": 0,
                        "is_gone": False, "half_dead": False, "intent": "BUFF", "move_base_damage": -1, "move_hits": 0,
                        "powers": [{"id": "Invincible", "amount": 200}, {"id": "BeatOfDeath", "amount": 2}],
                    }
                ],
            },
        },
    }
    adv_heart = advisor.advise(heart_msg)
    assert adv_heart.best_command == "PLAY 2"  # Fiend Fire(PLAY 1 0)でDemon Form+を焼かずPLAY 2で場に出す

    # 3. エナジー0で使用可能攻撃が無いとき、Flex Potion (POTION use 0) を空飲みしないこと
    heart_msg["game_state"]["combat_state"]["player"]["energy"] = 0
    heart_msg["game_state"]["combat_state"]["hand"] = [
        {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": False, "has_target": True, "type": "ATTACK"},
    ]
    adv_no_atk = advisor.advise(heart_msg)
    assert adv_no_atk.best_command == "END"

    # 4. Hex + Medical Kit 所持時に効果のない Dazed 空撃ち無限ループをせず、また高筋力バフ時も瀕死の敵にトドメを刺すこと
    hex_msg = json.loads(json.dumps(heart_msg))
    hex_msg["game_state"]["act"] = 2
    hex_msg["game_state"]["floor"] = 28
    hex_msg["game_state"]["room_type"] = "MonsterRoom"
    hex_msg["game_state"]["relics"] = [{"id": "Medical Kit", "name": "Medical Kit", "counter": -1}]
    hex_msg["game_state"]["potions"] = []
    hex_msg["game_state"]["combat_state"]["player"] = {
        "current_hp": 50, "max_hp": 80, "energy": 1, "block": 20,
        "powers": [{"id": "Hex", "amount": 1}, {"id": "Demon Form", "amount": 3}, {"id": "Strength", "amount": 18}],
    }
    hex_msg["game_state"]["combat_state"]["hand"] = [
        {"id": "Dazed", "name": "めまい", "upgrades": 0, "cost": -2, "is_playable": True, "has_target": False, "type": "STATUS"},
        {"id": "Strike_R", "name": "ストライク", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
    ]
    hex_msg["game_state"]["combat_state"]["monsters"] = [
        {
            "id": "Chosen", "name": "選ばれし者", "current_hp": 10, "max_hp": 98, "block": 0,
            "is_gone": False, "half_dead": False, "intent": "DEBUFF", "move_base_damage": -1, "move_hits": 0,
            "powers": [],
        }
    ]
    adv_hex = advisor.advise(hex_msg)
    assert all(c.command != "PLAY 1" for c in adv_hex.candidates)  # Hex中の無意味なDazed(PLAY 1)は除外
    assert adv_hex.best_command == "PLAY 2 0"  # Demon Form筋力ファーミングせず確実にリーサル(PLAY 2 0)を取る

    # 5. Awakened One 第1形態(Unawakened/Curiosity所持, HP 1)に対して第2形態出現を嫌がってトドメを拒否せず撃破すること
    awk_msg = json.loads(json.dumps(hex_msg))
    awk_msg["game_state"]["act"] = 3
    awk_msg["game_state"]["floor"] = 50
    awk_msg["game_state"]["room_type"] = "MonsterRoomBoss"
    awk_msg["game_state"]["relics"] = []
    awk_msg["game_state"]["combat_state"]["player"] = {
        "current_hp": 50, "max_hp": 80, "energy": 1, "block": 20, "powers": [{"id": "Strength", "amount": 4}],
    }
    awk_msg["game_state"]["combat_state"]["hand"] = [
        {"id": "Defend_R", "name": "防御+", "upgrades": 1, "cost": 1, "is_playable": True, "has_target": False, "type": "SKILL"},
        {"id": "Twin Strike", "name": "ツインストライク+", "upgrades": 1, "cost": 1, "is_playable": True, "has_target": True, "type": "ATTACK"},
    ]
    awk_msg["game_state"]["combat_state"]["draw_pile"] = [
        {"id": "Impervious", "name": "Impervious+", "upgrades": 1, "cost": 2},
        {"id": "Shrug It Off", "name": "Shrug+", "upgrades": 1, "cost": 1},
    ] * 4
    awk_msg["game_state"]["combat_state"]["monsters"] = [
        {
            "id": "AwakenedOne", "name": "目覚めし者", "current_hp": 1, "max_hp": 300, "block": 0,
            "is_gone": False, "half_dead": False, "intent": "ATTACK", "move_base_damage": 20, "move_hits": 1,
            "powers": [{"id": "Unawakened", "amount": 1}, {"id": "Curiosity", "amount": 1}, {"id": "Regeneration", "amount": 10}],
        }
    ]
    adv_awk = advisor.advise(awk_msg)
    assert adv_awk.best_command == "PLAY 2 0"  # 第1形態HP 1を確実に倒して形態移行させる

    # 6. 心臓が既にバフ済み(Strength +4 > 0)のバフターンでも、Disarmを過小評価せずBeat of Death(2)を越えてプレイすること
    disarm_heart = json.loads(json.dumps(heart_msg))
    disarm_heart["game_state"]["combat_state"]["player"] = {
        "current_hp": 57, "max_hp": 80, "energy": 1, "block": 0, "powers": [],
    }
    disarm_heart["game_state"]["combat_state"]["hand"] = [
        {"id": "Disarm", "name": "武装解除", "upgrades": 0, "cost": 1, "is_playable": True, "has_target": True, "type": "SKILL"},
    ]
    disarm_heart["game_state"]["combat_state"]["monsters"][0]["powers"] = [
        {"id": "Invincible", "amount": 200},
        {"id": "BeatOfDeath", "amount": 2},
        {"id": "Strength", "amount": 4},
    ]
    adv_disarm = advisor.advise(disarm_heart)
    assert adv_disarm.best_command == "PLAY 1 0"  # ENDでパスせずDisarmで心臓の正の筋力を削る

    # 7. Slime Boss 分裂閾値直前(HP 79/150, In=0)で分裂後のHP倍増錯覚に怯えてENDパスせず、しっかり深く削って分裂させること
    slime_msg = json.loads(json.dumps(awk_msg))
    slime_msg["game_state"]["act"] = 1
    slime_msg["game_state"]["floor"] = 16
    slime_msg["game_state"]["combat_state"]["player"] = {
        "current_hp": 40, "max_hp": 80, "energy": 2, "block": 0, "powers": [{"id": "Strength", "amount": 2}],
    }
    slime_msg["game_state"]["combat_state"]["hand"] = [
        {"id": "Carnage", "name": "大虐殺+", "upgrades": 1, "cost": 2, "is_playable": True, "has_target": True, "type": "ATTACK"},
    ]
    slime_msg["game_state"]["combat_state"]["monsters"] = [
        {
            "id": "SlimeBoss", "name": "スライムボス", "current_hp": 79, "max_hp": 150, "block": 0,
            "is_gone": False, "half_dead": False, "intent": "UNKNOWN", "move_base_damage": -1, "move_hits": 0,
            "powers": [],
        }
    ]
    adv_slime = advisor.advise(slime_msg)
    assert adv_slime.best_command == "PLAY 1 0"  # 分裂を怖がってENDせずCarnage+(30ダメージ->HP49分裂)を叩き込む









