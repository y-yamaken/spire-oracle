"""Sim（C++ 環境）と Real（CommunicationMod）で共通の決定論的マクロ Afterstate 構築モジュール。

未来の未観測乱数（次マスの敵編成・ランダムイベント結果・ランダム変化先カード等）を一切覗き見せず、
プレイヤーの選択によって確定する状態変化（デッキ・レリック・ポーション・HP・ゴールド・鍵・マップ位置）
のみを状態辞書に反映する。これにより Sim-to-Real ギャップと異種画面比較ノイズを排除する。
"""

from __future__ import annotations

import copy
import re
from typing import Any

from spire_ai import spire_core
from spire_ai.env import LegalAction
from spire_ai.macro import CARD_BASE_SCORE, UPGRADE_PRIORITY

CURSE_NAMES = {
    "Ascender's Bane",
    "Clumsy",
    "Curse of the Bell",
    "Decay",
    "Doubt",
    "Injury",
    "Necronomicurse",
    "Normality",
    "Pain",
    "Parasite",
    "Pride",
    "Regret",
    "Shame",
    "Writhe",
}

UNREMOVABLE_CURSES = {"Ascender's Bane", "Curse of the Bell", "Necronomicurse"}


def _make_card_dict(name: str, upgraded: bool = False, card_type: int = 0, rarity: int = 1) -> dict[str, Any]:
    cid = -1
    if hasattr(spire_core, "resolve_card_id"):
        cid = int(spire_core.resolve_card_id(name))
    if name in CURSE_NAMES:
        card_type = 3
        rarity = 4
    return {
        "id": max(0, cid),
        "name": name,
        "upgraded": upgraded,
        "upgrade_count": 1 if upgraded else 0,
        "type": card_type,
        "rarity": rarity,
    }


def _make_relic_dict(name: str, data: int = 0) -> dict[str, Any]:
    rid = -1
    if hasattr(spire_core, "resolve_relic_id"):
        rid = int(spire_core.resolve_relic_id(name))
    return {
        "id": max(0, rid),
        "name": name,
        "data": data,
    }


def _pop_worst_removable_card(deck: list[dict[str, Any]]) -> None:
    """ショップ削除・イベント削除の決定論的見積もりとして、最優先削除対象カード 1 枚をデッキから除く。"""
    for i, dc in enumerate(deck):
        name = str(dc.get("name", ""))
        if name not in UNREMOVABLE_CURSES and (name in CURSE_NAMES or int(dc.get("type", -1)) == 3):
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
    if deck:
        worst_idx = min(
            range(len(deck)),
            key=lambda idx: float(CARD_BASE_SCORE.get(str(deck[idx].get("name", "")).rstrip("+"), 50.0)),
        )
        if str(deck[worst_idx].get("name", "")) not in UNREMOVABLE_CURSES:
            deck.pop(worst_idx)


def _upgrade_best_deck_card(deck: list[dict[str, Any]]) -> None:
    """焚き火の Smith・イベント強化の見積もりとして、デッキ内の最優先未強化カード 1 枚を強化状態にする。"""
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


def _duplicate_best_deck_card(deck: list[dict[str, Any]]) -> None:
    """Duplicator イベントの見積もりとして、デッキ内の最高価値カード 1 枚を複製する。"""
    best_idx = -1
    best_sc = -1.0
    for i, dc in enumerate(deck):
        cname = str(dc.get("name", "")).rstrip("+")
        if cname in CURSE_NAMES or int(dc.get("type", -1)) in (3, 4):
            continue
        sc = float(CARD_BASE_SCORE.get(cname, 45.0)) + (8.0 if dc.get("upgraded", False) else 0.0)
        if sc > best_sc:
            best_sc = sc
            best_idx = i
    if best_idx >= 0:
        deck.append(copy.deepcopy(deck[best_idx]))


def _has_relic_name(relics: list[dict[str, Any]], target: str) -> bool:
    low = target.lower().replace("'", "").replace(" ", "")
    for r in relics:
        rn = str(r.get("name", "")).lower().replace("'", "").replace(" ", "")
        cn = str(r.get("canonical_name", "")).lower().replace("'", "").replace(" ", "")
        if rn == low or cn == low:
            return True
    return False


def _consume_omamori_if_curse(relics: list[dict[str, Any]]) -> bool:
    """Omamori の残りチャージがあれば 1 消費して呪い無効化 (True) を返す。"""
    for r in relics:
        rn = str(r.get("name", "")).lower()
        cn = str(r.get("canonical_name", "")).lower()
        if "omamori" in rn or "omamori" in cn or "お守り" in rn:
            charges = int(r.get("data", 0))
            if charges > 0:
                r["data"] = charges - 1
                return True
    return False


def is_deterministic_event_option(opt: dict[str, Any]) -> bool:
    """未確定のランダム報酬・ランダム変化・戦闘を含まず、Afterstate で損得を完全表現できる選択肢か判定する。"""
    if float(opt.get("random_relic_prob", 0.0)) > 0.0:
        return False
    if float(opt.get("random_curse_prob", 0.0)) > 0.0:
        return False
    if int(opt.get("card_reward_count", 0)) > 0:
        return False
    if int(opt.get("potion_reward_count", 0)) > 0:
        return False
    if int(opt.get("transform_count", 0)) > 0:
        return False
    if bool(opt.get("starts_combat", False)):
        return False
    if bool(opt.get("is_portal_to_boss", False)):
        return False
    return True


def apply_event_option_afterstate(
    state: dict[str, Any],
    opt: dict[str, Any],
) -> dict[str, Any] | None:
    """構造化されたイベント選択肢辞書 opt から決定論的 Afterstate を構築する（Sim / Real 共通）。"""
    if not is_deterministic_event_option(opt):
        return None

    # 何も変化しない Leave は元の state をそのまま返す
    if (
        bool(opt.get("is_leave", False))
        and int(opt.get("hp_delta", 0)) == 0
        and int(opt.get("max_hp_delta", 0)) == 0
        and int(opt.get("gold_delta", 0)) == 0
        and not opt.get("add_cards")
        and opt.get("add_relic") is None
    ):
        return state

    sim_s = copy.deepcopy(state)
    deck: list[dict[str, Any]] = sim_s.setdefault("deck", [])
    relics: list[dict[str, Any]] = sim_s.setdefault("relics", [])
    potions: list[dict[str, Any]] = sim_s.setdefault("potions", [])

    # 1. Max HP & HP 更新
    max_hp = max(1, int(sim_s.get("max_hp", 75)) + int(opt.get("max_hp_delta", 0)))
    sim_s["max_hp"] = max_hp
    cur_hp = int(sim_s.get("cur_hp", 1)) + int(opt.get("hp_delta", 0))
    sim_s["cur_hp"] = max(0, min(max_hp, cur_hp))

    # 2. Gold 更新
    gold_delta = int(opt.get("gold_delta", 0))
    if gold_delta > 0 and _has_relic_name(relics, "Ectoplasm"):
        gold_delta = 0
    sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) + gold_delta)
    if gold_delta > 0 and _has_relic_name(relics, "Bloody Idol") and not _has_relic_name(relics, "Mark of the Bloom"):
        sim_s["cur_hp"] = min(max_hp, sim_s["cur_hp"] + 5)

    # 3. レリック喪失・獲得
    lose_rid = int(opt.get("lose_relic_id", -1))
    if lose_rid >= 0:
        for i, r in enumerate(relics):
            if int(r.get("id", -2)) == lose_rid:
                relics.pop(i)
                break

    lose_pot_slot = int(opt.get("lose_potion_slot", -1))
    if lose_pot_slot >= 0:
        sim_s["potions"] = [p for p in potions if int(p.get("slot", -1)) != lose_pot_slot]

    add_rel = opt.get("add_relic")
    if isinstance(add_rel, dict):
        relics.append(dict(add_rel))

    # 4. デッキ削除・一括更新
    rm_deck_idx = int(opt.get("remove_deck_idx", -1))
    if 0 <= rm_deck_idx < len(deck):
        deck.pop(rm_deck_idx)

    if bool(opt.get("remove_all_curses", False)):
        sim_s["deck"] = [
            c for c in deck
            if str(c.get("name", "")) in UNREMOVABLE_CURSES
            or (str(c.get("name", "")) not in CURSE_NAMES and int(c.get("type", 0)) != 3)
        ]
        deck = sim_s["deck"]

    if bool(opt.get("remove_all_strikes", False)):
        sim_s["deck"] = [c for c in deck if str(c.get("name", "")).rstrip("+") != "Strike"]
        deck = sim_s["deck"]

    for _ in range(int(opt.get("remove_count", 0))):
        _pop_worst_removable_card(deck)

    if bool(opt.get("upgrade_all_starters", False)):
        for c in deck:
            base = str(c.get("name", "")).rstrip("+")
            if base in ("Strike", "Defend") and not c.get("upgraded", False):
                c["upgraded"] = True
                c["upgrade_count"] = 1

    if bool(opt.get("upgrade_all_cards", False)):
        for c in deck:
            cname = str(c.get("name", "")).rstrip("+")
            if not c.get("upgraded", False) and cname not in CURSE_NAMES and int(c.get("type", 0)) not in (3, 4):
                c["upgraded"] = True
                c["upgrade_count"] = 1

    for _ in range(int(opt.get("upgrade_count", 0))):
        _upgrade_best_deck_card(deck)

    for _ in range(int(opt.get("duplicate_count", 0))):
        _duplicate_best_deck_card(deck)

    # 5. 確定カード・呪い獲得（Omamori / Darkstone Periapt / Egg 対応）
    has_molten = _has_relic_name(relics, "Molten Egg")
    has_toxic = _has_relic_name(relics, "Toxic Egg")
    has_frozen = _has_relic_name(relics, "Frozen Egg")
    has_periapt = _has_relic_name(relics, "Darkstone Periapt")

    for raw_c in opt.get("add_cards") or []:
        c = dict(raw_c)
        cname = str(c.get("name", ""))
        ctype = int(c.get("type", 0))
        is_curse = cname in CURSE_NAMES or ctype == 3
        if is_curse:
            if _consume_omamori_if_curse(relics):
                continue
            if has_periapt:
                sim_s["max_hp"] += 6
                if not _has_relic_name(relics, "Mark of the Bloom"):
                    sim_s["cur_hp"] = min(sim_s["max_hp"], sim_s["cur_hp"] + 6)
        else:
            if (ctype == 0 and has_molten) or (ctype == 1 and has_toxic) or (ctype == 2 and has_frozen):
                c["upgraded"] = True
                c["upgrade_count"] = max(1, int(c.get("upgrade_count", 0)))
        deck.append(c)

    return sim_s


_CURSE_NAME_MAP: dict[str, str] = {
    "doubt": "Doubt",
    "疑念": "Doubt",
    "writhe": "Writhe",
    "苦悶": "Writhe",
    "pain": "Pain",
    "痛み": "Pain",
    "regret": "Regret",
    "後悔": "Regret",
    "shame": "Shame",
    "恥": "Shame",
    "decay": "Decay",
    "腐敗": "Decay",
    "injury": "Injury",
    "怪我": "Injury",
    "normality": "Normality",
    "凡庸": "Normality",
    "parasite": "Parasite",
    "寄生": "Parasite",
}


def parse_real_event_option_spec(
    state: dict[str, Any],
    option_idx: int,
    raw_choice: str,
) -> dict[str, Any]:
    """CommunicationMod 実機イベントの選択肢テキスト（英語・日本語両対応）から共通 EventOptionSpec 辞書を構築する。"""
    txt = str(raw_choice or "").strip()
    low = txt.lower()
    ev_id = str(state.get("event_id", "")).strip().lower()
    cur_hp = int(state.get("cur_hp", 75))
    max_hp = max(1, int(state.get("max_hp", 75)))
    gold = int(state.get("gold", 0))

    spec: dict[str, Any] = {
        "option_idx": option_idx,
        "label": txt,
        "hp_delta": 0,
        "max_hp_delta": 0,
        "gold_delta": 0,
        "add_cards": [],
        "remove_deck_idx": -1,
        "remove_count": 0,
        "remove_all_strikes": False,
        "remove_all_curses": False,
        "upgrade_count": 0,
        "upgrade_random": False,
        "upgrade_all_starters": False,
        "upgrade_all_cards": False,
        "duplicate_count": 0,
        "transform_count": 0,
        "add_relic": None,
        "lose_relic_id": -1,
        "lose_potion_slot": -1,
        "random_relic_prob": 0.0,
        "random_relic_tier": "",
        "random_curse_prob": 0.0,
        "card_reward_count": 0,
        "card_reward_rare": False,
        "card_reward_colorless": False,
        "potion_reward_count": 0,
        "starts_combat": False,
        "combat_risk": "",
        "is_portal_to_boss": False,
        "is_repeatable": ("knowing skull" in ev_id or "scrap ooze" in ev_id or "dead adventurer" in ev_id),
        "is_leave": False,
    }

    # 立ち去る・無視・拒否判定
    if any(
        kw in low
        for kw in (
            "leave", "ignore", "refuse", "disagree", "escape", "cowardice",
            "立ち去る", "無視", "拒否", "断る", "逃げる", "何もしない", "立ち去", "どうやって出",
        )
    ):
        spec["is_leave"] = True
        spec["is_repeatable"] = False

    # Max HP 変化抽出
    m_max_plus = re.search(r"(?:max\s*hp|最大hp)\s*[+＋]\s*(\d+)%", low)
    if m_max_plus:
        gain = int(max_hp * (int(m_max_plus.group(1)) / 100.0))
        spec["max_hp_delta"] += gain
        spec["hp_delta"] += gain
    else:
        m_max_p2 = re.search(r"(?:gain|increase|\+|＋)\s*(\d+)\s*(?:max\s*hp|最大hp)|(?:max\s*hp|最大hp)を?\s*[+＋]?\s*(\d+)\s*(?:増加|得る)", low)
        if m_max_p2:
            val = int(m_max_p2.group(1) or m_max_p2.group(2))
            spec["max_hp_delta"] += val
            spec["hp_delta"] += val

    m_max_minus_pct = re.search(r"(?:max\s*hp|最大hp)\s*[-－]\s*(\d+)%", low)
    if m_max_minus_pct:
        loss = int(max_hp * (int(m_max_minus_pct.group(1)) / 100.0))
        spec["max_hp_delta"] -= loss
    else:
        m_max_m2 = re.search(r"(?:lose|-|－)\s*(\d+)\s*(?:max\s*hp|最大hp)|(?:max\s*hp|最大hp)を?\s*(\d+)\s*失う", low)
        if m_max_m2:
            val = int(m_max_m2.group(1) or m_max_m2.group(2))
            spec["max_hp_delta"] -= val

    # HP 回復・ダメージ抽出
    if "heal all" in low or "heal to full" in low or "hpを全回復" in low or "すべて回復" in low:
        spec["hp_delta"] += max(0, (max_hp + spec["max_hp_delta"]) - cur_hp)
    else:
        m_heal = re.search(r"heal\s*(\d+)\s*hp|hpを?\s*(\d+)\s*回復", low)
        if m_heal:
            val = int(m_heal.group(1) or m_heal.group(2))
            spec["hp_delta"] += min(val, max(0, max_hp + spec["max_hp_delta"] - cur_hp))

    m_dmg_pct = re.search(r"take\s*(\d+)%\s*hp|hpの?\s*(\d+)%.*ダメージ", low)
    if m_dmg_pct:
        pct = int(m_dmg_pct.group(1) or m_dmg_pct.group(2))
        spec["hp_delta"] -= int(cur_hp * (pct / 100.0))
    else:
        m_dmg = re.search(r"(?:lose|take)\s*(\d+)\s*(?:hp|damage)|hpを?\s*(\d+)\s*失う|(\d+)\s*ダメージを受ける", low)
        if m_dmg and "max hp" not in m_dmg.group(0) and "最大hp" not in m_dmg.group(0):
            val = int(m_dmg.group(1) or m_dmg.group(2) or m_dmg.group(3))
            spec["hp_delta"] -= val

    # Gold 変化抽出
    if "lose all gold" in low or "lose all of your gold" in low or "ゴールドをすべて失う" in low or "所持金をすべて失う" in low:
        spec["gold_delta"] -= gold
    else:
        m_g_lose = re.search(r"(?:lose|offer|give|pay|bet)\s*(\d+)\s*(?:gold|g\b)|(\d+)\s*ゴールドを?(?:失う|支払う|渡す|賭ける)", low)
        if m_g_lose:
            spec["gold_delta"] -= int(m_g_lose.group(1) or m_g_lose.group(2))
        m_g_gain = re.search(r"(?:gain|obtain|receive)\s*(\d+)\s*(?:gold|g\b)|(\d+)\s*ゴールドを?(?:得る|獲得)", low)
        if m_g_gain:
            spec["gold_delta"] += int(m_g_gain.group(1) or m_g_gain.group(2))

    # カード削除・強化・変化・複製
    if "remove all curses" in low or "呪いをすべて削除" in low or "呪いをすべて取り除く" in low:
        spec["remove_all_curses"] = True
    elif "remove two" in low or "remove 2" in low or "2枚削除" in low or "カードを2枚削除" in low:
        spec["remove_count"] = 2
    elif "remove a card" in low or "remove 1" in low or "カードを1枚削除" in low or "カード1枚を削除" in low:
        spec["remove_count"] = 1

    if "upgrade all strikes and defends" in low or ("ストライク" in low and "防御" in low and "アップグレード" in low):
        spec["upgrade_all_starters"] = True
    elif "upgrade all cards" in low or "すべてのカードをアップグレード" in low:
        spec["upgrade_all_cards"] = True
    elif "upgrade 2" in low or "2枚のランダムなカードをアップグレード" in low or "ランダムなカード2枚をアップグレード" in low:
        spec["upgrade_count"] = 2
        spec["upgrade_random"] = True
    elif "upgrade a card" in low or "upgrade 1" in low or "カードを1枚アップグレード" in low:
        spec["upgrade_count"] = 1

    if "transform two" in low or "transform 2" in low or "2枚変化" in low or "カードを2枚変化" in low:
        spec["transform_count"] = 2
    elif "transform a card" in low or "transform 1" in low or "カードを1枚変化" in low:
        spec["transform_count"] = 1

    if "duplicate a card" in low or "カードを1枚複製" in low:
        spec["duplicate_count"] = 1

    # 呪い・特殊カード・レリック・報酬・戦闘・ポータル
    found_specific_curse = False
    for kw, cname in _CURSE_NAME_MAP.items():
        if kw in low:
            cnt = 2 if ("2 normality" in low or "凡庸を2枚" in low) and cname == "Normality" else 1
            if "50%" in low:
                spec["random_curse_prob"] = 0.5
            else:
                for _ in range(cnt):
                    spec["add_cards"].append(_make_card_dict(cname, card_type=3, rarity=4))
            found_specific_curse = True
            break
    if not found_specific_curse and ("obtain a curse" in low or "become cursed" in low or "呪いを獲得" in low or "呪われる" in low):
        spec["random_curse_prob"] = 1.0

    if "j.a.x" in low:
        spec["add_cards"].append(_make_card_dict("J.A.X.", card_type=1, rarity=4))
    if "apparition" in low or "幽体化" in low:
        cnt = 3 if int(state.get("ascension", 0)) >= 15 else 5
        for _ in range(cnt):
            spec["add_cards"].append(_make_card_dict("Apparition", card_type=1, rarity=4))
    if "bite" in low or "噛みつき" in low:
        spec["remove_all_strikes"] = True
        for _ in range(5):
            spec["add_cards"].append(_make_card_dict("Bite", card_type=0, rarity=4))
    if "ritual dagger" in low or "儀式の短剣" in low:
        spec["add_cards"].append(_make_card_dict("Ritual Dagger", card_type=0, rarity=4))
    if "madness" in low or "狂気" in low:
        for _ in range(2):
            spec["add_cards"].append(_make_card_dict("Madness", card_type=1, rarity=1))

    if "mutagenic strength" in low or "突然変異性筋力" in low:
        spec["add_relic"] = _make_relic_dict("Mutagenic Strength")
    elif "warped tongs" in low or "歪んだトング" in low:
        spec["add_relic"] = _make_relic_dict("Warped Tongs")
    elif "bloody idol" in low or "血塗られた偶像" in low:
        spec["add_relic"] = _make_relic_dict("Bloody Idol")
    elif "golden idol" in low and ("obtain" in low or "獲得" in low or "手に入れる" in low):
        spec["add_relic"] = _make_relic_dict("Golden Idol")
    elif "neow's lament" in low or "ネオーの哀歌" in low:
        spec["add_relic"] = _make_relic_dict("Neows Lament", data=3)
    elif "mark of the bloom" in low or "回復できなくなる" in low or "no longer heal" in low:
        spec["add_relic"] = _make_relic_dict("Mark Of The Bloom")
    elif "n'loth's gift" in low or "ヌロスの贈り物" in low:
        spec["add_relic"] = _make_relic_dict("Nloths Gift")
    elif "red mask" in low and ("obtain" in low or "獲得" in low):
        spec["add_relic"] = _make_relic_dict("Red Mask")

    if "lose your starter relic" in low or "初期レリックを失う" in low:
        for r in state.get("relics", []):
            if "burning blood" in str(r.get("name", "")).lower() or "burning blood" in str(r.get("canonical_name", "")).lower():
                spec["lose_relic_id"] = int(r.get("id", -1))
                break

    if spec["add_relic"] is None and ("relic" in low or "レリック" in low):
        m_prob = re.search(r"(\d+)%", low)
        prob = float(m_prob.group(1)) / 100.0 if m_prob else 1.0
        spec["random_relic_prob"] = prob
        if "boss" in low or "ボス" in low:
            spec["random_relic_tier"] = "BOSS"
        elif "rare" in low or "レア" in low:
            spec["random_relic_tier"] = "RARE"
        elif "common" in low or "ノーマル" in low:
            spec["random_relic_tier"] = "COMMON"
        else:
            spec["random_relic_tier"] = "ANY"

    if "choose a rare" in low or "random rare card" in low or "レアカードを" in low:
        spec["card_reward_count"] = 1
        spec["card_reward_rare"] = True
        spec["card_reward_colorless"] = ("colorless" in low or "無色" in low)
    elif "choose a card" in low or "colorless card" in low or "カードを選択" in low or "無色カード" in low or "choose 1 of 20" in low:
        spec["card_reward_count"] = 2 if "20" in low else 1
        spec["card_reward_colorless"] = ("colorless" in low or "無色" in low)

    if "three potions" in low or "3 potions" in low or "ポーションを3" in low:
        spec["potion_reward_count"] = 3
    elif "2 potions" in low or "ポーションを2" in low:
        spec["potion_reward_count"] = 2
    elif "potion" in low or "ポーション" in low:
        if "lose" not in low and "失う" not in low:
            spec["potion_reward_count"] = 1

    if any(kw in low for kw in ("fight", "anger the mushrooms", "open sphere", "戦う", "戦闘")):
        spec["starts_combat"] = True
        spec["combat_risk"] = "BOSS" if "boss" in low or "ボス" in low else ("ELITE" if "elite" in low or "sphere" in low else "NORMAL")
        if "masked bandits" in ev_id:
            spec["add_relic"] = _make_relic_dict("Red Mask")
            spec["gold_delta"] += 30
            spec["card_reward_count"] = 1

    if "immediately travel to the boss" in low or "ボスへ直行" in low or "secret portal" in ev_id and option_idx == 0 and not spec["is_leave"]:
        spec["is_portal_to_boss"] = True

    return spec


def build_sim_macro_afterstate(
    state: dict[str, Any],
    action: LegalAction,
    allow_map_afterstate: bool = False,
) -> dict[str, Any] | None:
    """C++ シミュレータの非戦闘合法手に対する決定論的 Afterstate を返す。"""
    screen = str(state.get("screen_state", ""))
    lbl = action.label
    idx1 = int(action.bits & 0xFF)
    idx2 = int((action.bits >> 8) & 0xFF)

    # 0. ネオー＆イベント画面（構造化デルタから決定論的選択肢のみ Afterstate 化）
    if screen == "EVENT_SCREEN":
        ev_info = state.get("event", {})
        for opt in ev_info.get("options") or []:
            if int(opt.get("action_index", -1)) == action.index or int(opt.get("option_idx", -1)) == idx1:
                return apply_event_option_afterstate(state, opt)
        return None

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
                    "rarity": int(target.get("rarity", 1)),
                }
            )
            return sim_s
        return None

    # 6. マップ移動（allow_map_afterstate=True のときのみ座標進行を反映）
    if screen == "MAP_SCREEN" and allow_map_afterstate:
        mp = state.get("map")
        if isinstance(mp, dict) and int(mp.get("cur_y", -1)) < 14:
            ny = int(mp.get("cur_y", -1)) + 1
            nx = idx1
            rows = mp.get("rows", [])
            if 0 <= ny < len(rows) and 0 <= nx < len(rows[ny]):
                sim_s = copy.deepcopy(state)
                sim_s["map"]["cur_x"] = nx
                sim_s["map"]["cur_y"] = ny
                sim_s["floor_num"] = int(sim_s.get("floor_num", 0)) + 1
                sim_s["cur_room"] = str(rows[ny][nx].get("room", "MONSTER"))
                return sim_s
        return None

    return None
