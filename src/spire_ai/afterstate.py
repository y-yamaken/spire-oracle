"""Sim（C++ 環境）と Real（CommunicationMod）で共通の決定論的マクロ Afterstate 構築モジュール。

未来の未観測乱数（次マスの敵編成・ランダムイベント結果・ランダム変化先カード等）を一切覗き見せず、
プレイヤーの選択によって確定する状態変化（デッキ・レリック・ポーション・HP・ゴールド・鍵・マップ位置）
のみを状態辞書に反映する。これにより Sim-to-Real ギャップと異種画面比較ノイズを排除する。
"""

from __future__ import annotations

import copy
from typing import Any

from spire_ai.env import LegalAction
from spire_ai.macro import CARD_BASE_SCORE, UPGRADE_PRIORITY

CURSE_NAMES = {
    "Ascender's Bane",
    "Clumsy",
    "Decay",
    "Doubt",
    "Injury",
    "Normality",
    "Pain",
    "Parasite",
    "Regret",
    "Shame",
    "Writhe",
}


def _pop_worst_removable_card(deck: list[dict[str, Any]]) -> None:
    """ショップ削除や Toke の決定論的見積もりとして、最優先削除対象カード 1 枚をデッキから除く。"""
    for i, dc in enumerate(deck):
        name = str(dc.get("name", ""))
        if name != "Ascender's Bane" and (name in CURSE_NAMES or int(dc.get("type", -1)) == 3):
            deck.pop(i)
            return
    for target in ("Strike", "Defend"):
        for i, dc in enumerate(deck):
            if str(dc.get("name", "")).rstrip("+") == target and not dc.get("upgraded", False):
                deck.pop(i)
                return
    for target in ("Strike", "Defend"):
        for i, dc in enumerate(deck):
            if str(dc.get("name", "")).rstrip("+") == target:
                deck.pop(i)
                return


def _upgrade_best_deck_card(deck: list[dict[str, Any]]) -> None:
    """焚き火の Smith 見積もりとして、デッキ内の最優先未強化カード 1 枚を強化状態にする。"""
    best_idx = -1
    best_prio = -1.0
    for i, dc in enumerate(deck):
        if dc.get("upgraded", False):
            continue
        cname = str(dc.get("name", "")).rstrip("+")
        if cname in CURSE_NAMES or int(dc.get("type", -1)) in (3, 4):
            continue
        prio = float(UPGRADE_PRIORITY.get(cname, CARD_BASE_SCORE.get(cname, 40.0)))
        if prio > best_prio:
            best_prio = prio
            best_idx = i
    if best_idx >= 0:
        deck[best_idx]["upgraded"] = True
        deck[best_idx]["upgrade_count"] = int(deck[best_idx].get("upgrade_count", 0)) + 1


def build_sim_macro_afterstate(
    state: dict[str, Any],
    action: LegalAction,
    allow_map_afterstate: bool = False,
) -> dict[str, Any] | None:
    """C++ シミュレータの非戦闘合法手に対する決定論的 Afterstate を返す。

    ランダム結果を含む画面（EVENT_SCREEN, TRANSFORM 等）や、
    allow_map_afterstate=False 時の MAP_SCREEN では None を返し、
    呼び出し側でヒューリスティック／DP に委ねる。
    """
    screen = str(state.get("screen_state", ""))
    lbl = action.label
    idx1 = int(action.bits & 0xFF)
    idx2 = int((action.bits >> 8) & 0xFF)

    # 1. 報酬画面（カード選択・鍵/レリック選択）
    if screen == "REWARDS":
        rewards = state.get("rewards", {})
        if lbl.startswith("Pick Card:"):
            sim_s = copy.deepcopy(state)
            card_groups = rewards.get("card_rewards", [])
            if 0 <= idx1 < len(card_groups) and 0 <= idx2 < len(card_groups[idx1]):
                c = dict(card_groups[idx1][idx2])
                c.setdefault("upgrade_count", 1 if c.get("upgraded") else 0)
                c.setdefault("type", 0)
                c.setdefault("rarity", 1)
                sim_s["deck"].append(c)
                return sim_s
            return None
        if lbl.startswith("Take Relic:"):
            relic_objs = rewards.get("relic_objs", [])
            if 0 <= idx1 < len(relic_objs):
                sim_s = copy.deepcopy(state)
                ro = dict(relic_objs[idx1])
                ro.setdefault("data", 0)
                sim_s["relics"].append(ro)
                return sim_s
            return None
        if lbl.startswith("Take Key"):
            sim_s = copy.deepcopy(state)
            if "Sapphire" in lbl or rewards.get("sapphire_key"):
                sim_s.setdefault("keys", {})["blue"] = True
            else:
                sim_s.setdefault("keys", {})["green"] = True
            return sim_s
        if lbl.startswith("Take Potion:"):
            potion_objs = rewards.get("potion_objs", [])
            cap = int(state.get("potion_capacity", 3))
            if len(state.get("potions", [])) < cap and 0 <= idx1 < len(potion_objs):
                sim_s = copy.deepcopy(state)
                po = dict(potion_objs[idx1])
                po["slot"] = len(sim_s["potions"])
                sim_s["potions"].append(po)
                return sim_s
            return None
        if lbl.startswith("Proceed"):
            return state
        return None

    # 2. 休憩（焚き火）
    if screen == "REST_ROOM":
        if lbl.startswith("Rest"):
            sim_s = copy.deepcopy(state)
            max_hp = max(1, int(sim_s.get("max_hp", 80)))
            bonus = 15 if any(r.get("name") == "Regal Pillow" for r in sim_s.get("relics", [])) else 0
            heal = max(1, int(max_hp * 0.30)) + bonus
            sim_s["cur_hp"] = min(max_hp, int(sim_s.get("cur_hp", 0)) + heal)
            return sim_s
        if lbl.startswith("Smith"):
            sim_s = copy.deepcopy(state)
            _upgrade_best_deck_card(sim_s["deck"])
            return sim_s
        if lbl.startswith("Recall"):
            sim_s = copy.deepcopy(state)
            sim_s.setdefault("keys", {})["red"] = True
            return sim_s
        if lbl.startswith("Toke"):
            sim_s = copy.deepcopy(state)
            _pop_worst_removable_card(sim_s["deck"])
            return sim_s
        return None

    # 3. ボスレリック報酬
    if screen == "BOSS_RELIC_REWARDS":
        if lbl.startswith("Boss Relic:"):
            for br in state.get("boss_relics", []):
                if int(br.get("idx", -1)) == idx1:
                    sim_s = copy.deepcopy(state)
                    sim_s["relics"].append({"id": int(br["id"]), "name": str(br["name"]), "data": 0})
                    return sim_s
            return None
        if lbl.startswith("Skip"):
            return state
        return None

    # 4. ショップ
    if screen == "SHOP_ROOM":
        shop = state.get("shop", {})
        if lbl.startswith("Buy Card:"):
            for sc in shop.get("cards", []):
                if int(sc.get("idx", -1)) == idx1:
                    sim_s = copy.deepcopy(state)
                    sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - int(sc.get("price", 0)))
                    sim_s["deck"].append(
                        {
                            "id": int(sc.get("id", 0)),
                            "name": str(sc.get("name", "")),
                            "upgraded": bool(sc.get("upgraded", False)),
                            "upgrade_count": 1 if sc.get("upgraded") else 0,
                            "type": int(sc.get("type", 0)),
                            "rarity": int(sc.get("rarity", 0)),
                        }
                    )
                    return sim_s
            return None
        if lbl.startswith("Buy Relic:"):
            for sr in shop.get("relics", []):
                if int(sr.get("idx", -1)) == idx1:
                    sim_s = copy.deepcopy(state)
                    sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - int(sr.get("price", 0)))
                    sim_s["relics"].append({"id": int(sr.get("id", 0)), "name": str(sr.get("name", "")), "data": 0})
                    return sim_s
            return None
        if lbl.startswith("Buy Potion:"):
            cap = int(state.get("potion_capacity", 3))
            if len(state.get("potions", [])) >= cap:
                return None
            for sp in shop.get("potions", []):
                if int(sp.get("idx", -1)) == idx1:
                    sim_s = copy.deepcopy(state)
                    sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - int(sp.get("price", 0)))
                    sim_s["potions"].append(
                        {"slot": len(sim_s["potions"]), "id": int(sp.get("id", 0)), "name": str(sp.get("name", ""))}
                    )
                    return sim_s
            return None
        if lbl.startswith("Remove Card"):
            sim_s = copy.deepcopy(state)
            sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - int(shop.get("remove_cost", 75)))
            _pop_worst_removable_card(sim_s["deck"])
            return sim_s
        if lbl.startswith("Leave Shop") or lbl.startswith("Proceed"):
            return state
        return None

    # 5. カード選択画面（強化・削除・複製・獲得のみ決定論的、ランダム変化 TRANSFORM は除外）
    if screen == "CARD_SELECT":
        cs = state.get("card_select", {})
        stype = str(cs.get("select_type", ""))
        cards = cs.get("cards", [])
        if not (0 <= idx1 < len(cards)) or cards[idx1].get("already_selected", False):
            return None
        target = cards[idx1]
        tid = int(target.get("id", -1))
        tname = str(target.get("name", ""))
        tupg = bool(target.get("upgraded", False))

        if stype == "UPGRADE":
            sim_s = copy.deepcopy(state)
            for dc in sim_s["deck"]:
                if (int(dc.get("id", -2)) == tid or dc.get("name") == tname) and not dc.get("upgraded", False):
                    dc["upgraded"] = True
                    dc["upgrade_count"] = int(dc.get("upgrade_count", 0)) + 1
                    break
            return sim_s
        if stype == "REMOVE":
            sim_s = copy.deepcopy(state)
            for i, dc in enumerate(sim_s["deck"]):
                if (int(dc.get("id", -2)) == tid or dc.get("name") == tname) and bool(dc.get("upgraded", False)) == tupg:
                    sim_s["deck"].pop(i)
                    break
            return sim_s
        if stype in ("DUPLICATE", "OBTAIN"):
            sim_s = copy.deepcopy(state)
            sim_s["deck"].append(
                {
                    "id": tid if tid >= 0 else 0,
                    "name": tname,
                    "upgraded": tupg,
                    "upgrade_count": 1 if tupg else 0,
                    "type": int(target.get("type", 0)),
                    "rarity": int(target.get("rarity", 0)),
                }
            )
            return sim_s
        return None

    # 6. マップ画面（StateEncoder v3 のマップ構造特徴量が有効な場合にルート比較可能）
    if screen == "MAP_SCREEN" and allow_map_afterstate:
        mp = state.get("map")
        if not mp:
            return None
        cur_y = int(mp.get("cur_y", -1))
        next_y = cur_y + 1
        rows = mp.get("rows", [])
        if 0 <= next_y < len(rows) and 0 <= idx1 < len(rows[next_y]):
            sim_s = copy.deepcopy(state)
            sim_s["map"]["cur_x"] = idx1
            sim_s["map"]["cur_y"] = next_y
            sim_s["floor_num"] = int(sim_s.get("floor_num", 0)) + 1
            sim_s["cur_room"] = str(rows[next_y][idx1].get("room", "MONSTER"))
            return sim_s
        return None

    return None
