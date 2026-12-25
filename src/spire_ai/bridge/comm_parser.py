"""Steam 版 Slay the Spire CommunicationMod JSON メッセージのパーサー。

CommunicationMod が標準入力に送る JSON を、Spire Oracle 共通の状態辞書と
実行可能なコマンドリスト（PLAY / END / POTION / CHOOSE / PROCEED / SKIP 等）へ変換する。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any

from spire_ai import spire_core
from spire_ai.nn.encoder import CARD_VOCAB_SIZE, MONSTER_VOCAB_SIZE, RELIC_VOCAB_SIZE


@dataclass(frozen=True)
class CommAction:
    """CommunicationMod へ送信可能な 1 つの行動候補。"""

    index: int
    command: str
    kind: str
    label: str
    meta: dict[str, Any]


def _stable_id(name: str, vocab_size: int) -> int:
    """未知カード・Mod カード用の決定的フォールバック ID を生成する。"""
    clean = name.rstrip("+").strip().lower()
    if not clean:
        return 0
    digest = hashlib.blake2b(clean.encode("utf-8", errors="replace"), digest_size=4).digest()
    return 1 + (int.from_bytes(digest, "little") % max(1, vocab_size - 1))


def resolve_card_vocab_id(card_obj: dict[str, Any], canon_name: str | None = None) -> int:
    """CommunicationMod カード辞書を学習時と同一の sts::CardId 整数値へ解決する。"""
    candidates = [
        str(card_obj.get("id", "")).strip(),
        str(card_obj.get("name", "")).strip(),
        canon_name or "",
    ]
    for raw in candidates:
        if not raw:
            continue
        cid = int(spire_core.resolve_card_id(raw))
        if 0 <= cid < CARD_VOCAB_SIZE:
            return cid
    fallback = canon_name or str(card_obj.get("id") or card_obj.get("name") or "")
    return _stable_id(fallback, CARD_VOCAB_SIZE)


def resolve_relic_vocab_id(relic_obj: dict[str, Any]) -> int:
    """CommunicationMod レリック辞書を学習時と同一の sts::RelicId 整数値へ解決する。"""
    for key in ("id", "name"):
        raw = str(relic_obj.get(key, "")).strip()
        if not raw:
            continue
        rid = int(spire_core.resolve_relic_id(raw))
        if 0 <= rid < RELIC_VOCAB_SIZE:
            return rid
    fallback = str(relic_obj.get("id") or relic_obj.get("name") or "")
    return _stable_id(fallback, RELIC_VOCAB_SIZE)


def resolve_monster_vocab_id(raw_id: str, fallback_name: str = "") -> int:
    """CommunicationMod モンスター／ボス ID を学習時と同一の sts::MonsterId 整数値へ解決する。"""
    for raw in (raw_id.strip(), fallback_name.strip()):
        if not raw:
            continue
        mid = int(spire_core.resolve_monster_id(raw))
        if 0 <= mid < MONSTER_VOCAB_SIZE:
            return mid
    return _stable_id(raw_id or fallback_name, MONSTER_VOCAB_SIZE)


def resolve_potion_vocab_id(raw_id: str, fallback_name: str = "") -> int:
    """CommunicationMod ポーション ID を学習時と同一の sts::Potion 整数値へ解決する。"""
    if hasattr(spire_core, "resolve_potion_id"):
        for raw in (raw_id.strip(), fallback_name.strip()):
            if not raw:
                continue
            pid = int(spire_core.resolve_potion_id(raw))
            if 0 < pid < 64:
                return pid
    return _stable_id(raw_id or fallback_name, 64)


def resolve_boss_vocab_id(act_boss: str) -> int:
    """CommunicationMod の act_boss 名を学習時と同一の sts::MonsterEncounter 整数値へ解決する。"""
    clean = act_boss.strip()
    if not clean:
        return 0
    if hasattr(spire_core, "resolve_boss_id"):
        bid = int(spire_core.resolve_boss_id(clean))
        if bid > 0:
            return bid
    return resolve_monster_vocab_id(clean)


def _build_encoded_card_dict(card_obj: dict[str, Any]) -> dict[str, Any]:
    """CommunicationMod カード辞書を encoder.py / macro.py 共通の公式 ID 付き辞書へ変換する。"""
    disp_name = str(card_obj.get("name", "Unknown"))
    canon_name = _canonical_card_name(card_obj)
    upgrades = int(card_obj.get("upgrades", 0))
    return {
        "id": resolve_card_vocab_id(card_obj, canon_name),
        "raw_id": str(card_obj.get("id", "")).strip(),
        "name": canon_name,
        "display_name": disp_name.rstrip("+"),
        "upgraded": upgrades > 0 or disp_name.endswith("+"),
        "upgrade_count": upgrades,
        "type": {"ATTACK": 0, "SKILL": 1, "POWER": 2, "CURSE": 3, "STATUS": 4}.get(
            str(card_obj.get("type", "")).upper(), 0
        ),
        "rarity": {"COMMON": 0, "UNCOMMON": 1, "RARE": 2, "BASIC": 3}.get(
            str(card_obj.get("rarity", "")).upper(), 0
        ),
    }


# CommunicationMod の内部カード ID を Spire Oracle の標準英語名へ正規化
_CARD_ID_ALIAS: dict[str, str] = {
    "Strike_R": "Strike",
    "Strike_G": "Strike",
    "Strike_B": "Strike",
    "Strike_P": "Strike",
    "Defend_R": "Defend",
    "Defend_G": "Defend",
    "Defend_B": "Defend",
    "Defend_P": "Defend",
    "AscendersBane": "Ascender's Bane",
    "Blood for Blood": "Blood for Blood",
    "Feel No Pain": "Feel No Pain",
    "Dark Embrace": "Dark Embrace",
    "Shrug It Off": "Shrug It Off",
    "Pommel Strike": "Pommel Strike",
    "Battle Trance": "Battle Trance",
    "Flame Barrier": "Flame Barrier",
    "True Grit": "True Grit",
    "Power Through": "Power Through",
    "Second Wind": "Second Wind",
    "Spot Weakness": "Spot Weakness",
    "Demon Form": "Demon Form",
    "Burning Pact": "Burning Pact",
    "Fiend Fire": "Fiend Fire",
    "Body Slam": "Body Slam",
    "Limit Break": "Limit Break",
    "Double Tap": "Double Tap",
    "Twin Strike": "Twin Strike",
    "Sword Boomerang": "Sword Boomerang",
    "Heavy Blade": "Heavy Blade",
    "Iron Wave": "Iron Wave",
    "Ghostly Armor": "Ghostly Armor",
    "Fire Breathing": "Fire Breathing",
    "Perfected Strike": "Perfected Strike",
    "Wild Strike": "Wild Strike",
    "Reckless Charge": "Reckless Charge",
    "Infernal Blade": "Infernal Blade",
    "Dual Wield": "Dual Wield",
    "Sever Soul": "Sever Soul",
    "Searing Blow": "Searing Blow",
    "Seeing Red": "See Red",
}


_MAP_SYMBOL_TO_ROOM: dict[str, str] = {
    "M": "MONSTER",
    "E": "ELITE",
    "R": "REST",
    "$": "SHOP",
    "?": "EVENT",
    "T": "TREASURE",
    "B": "BOSS",
}


def _parse_map_state(
    gs: dict[str, Any],
    screen_state_obj: dict[str, Any],
) -> dict[str, Any] | None:
    """CommunicationMod の game_state['map'] を Spire Oracle の 15x7 マップ構造へ変換する。"""
    raw_map = gs.get("map")
    if not isinstance(raw_map, list) or not raw_map:
        return None

    rows: list[list[dict[str, Any]]] = [
        [
            {"x": x, "y": y, "room": "NONE", "is_burning": False, "edges": []}
            for x in range(7)
        ]
        for y in range(15)
    ]

    burning_x = -1
    burning_y = -1
    for node in raw_map:
        if not isinstance(node, dict):
            continue
        x = int(node.get("x", -1))
        y = int(node.get("y", -1))
        if not (0 <= x < 7 and 0 <= y < 15):
            continue
        sym = str(node.get("symbol", "")).upper()
        room = _MAP_SYMBOL_TO_ROOM.get(sym, "NONE")
        is_burn = bool(node.get("has_emerald_key", False) or node.get("is_burning", False))
        if is_burn:
            burning_x, burning_y = x, y
        edges: list[int] = []
        for ch in node.get("children") or []:
            if isinstance(ch, dict):
                cx = int(ch.get("x", -1))
                if 0 <= cx < 7:
                    edges.append(cx)
        rows[y][x] = {
            "x": x,
            "y": y,
            "room": room,
            "is_burning": is_burn,
            "edges": edges,
        }

    cur_node = screen_state_obj.get("current_node")
    if isinstance(cur_node, dict) and cur_node.get("y") is not None:
        cur_x = int(cur_node.get("x", -1))
        cur_y = int(cur_node.get("y", -1))
    else:
        cur_x, cur_y = -1, -1

    # Act 開始直後（next_nodes が y=0）なら cur_y = -1 に揃える
    next_nodes = screen_state_obj.get("next_nodes") or []
    if next_nodes and isinstance(next_nodes[0], dict):
        first_ny = int(next_nodes[0].get("y", 0))
        if first_ny == 0:
            cur_y = -1
        elif cur_y < 0:
            cur_y = first_ny - 1

    if screen_state_obj.get("boss_available"):
        cur_y = 14

    return {
        "cur_x": cur_x,
        "cur_y": cur_y,
        "burning_elite_x": burning_x,
        "burning_elite_y": burning_y,
        "rows": rows,
    }


def _extract_map_next_x(
    screen_state_obj: dict[str, Any],
    idx: int,
    raw_choice: str,
) -> tuple[int, int, str]:
    """MAP 選択肢 idx の移動先 (x, y, room) を取得する。"""
    next_nodes = screen_state_obj.get("next_nodes") or []
    if idx < len(next_nodes) and isinstance(next_nodes[idx], dict):
        nd = next_nodes[idx]
        nx = int(nd.get("x", idx))
        ny = int(nd.get("y", 0))
        room = _MAP_SYMBOL_TO_ROOM.get(str(nd.get("symbol", "")).upper(), "MONSTER")
        return nx, ny, room
    # フォールバック: "x=4" 形式の文字列から抽出
    if raw_choice.lower().startswith("x="):
        try:
            return int(raw_choice.split("=", 1)[1]), 0, "MONSTER"
        except ValueError:
            pass
    return idx, 0, "BOSS" if "boss" in raw_choice.lower() else "MONSTER"


def _canonical_card_name(card_obj: dict[str, Any]) -> str:
    """日本語版クライアントでも内部 ID から標準英語カード名を復元する。"""
    cid = str(card_obj.get("id", "")).strip()
    if cid:
        if cid in _CARD_ID_ALIAS:
            return _CARD_ID_ALIAS[cid]
        # Suffix (_R 等) を除去
        if len(cid) > 2 and cid[-2] == "_":
            return cid[:-2]
        return cid
    return str(card_obj.get("name", "Unknown")).rstrip("+").strip()


def _power_amount(powers: list[dict[str, Any]], power_id: str) -> int:
    for p in powers:
        if str(p.get("id", "")).lower() == power_id.lower() or str(p.get("name", "")).lower() == power_id.lower():
            return int(p.get("amount", 0))
    return 0


def _map_screen_type(screen_type: str, in_battle: bool) -> str:
    if in_battle and screen_type in ("NONE", ""):
        return "BATTLE"
    mapping = {
        "EVENT": "EVENT_SCREEN",
        "COMBAT_REWARD": "REWARDS",
        "CARD_REWARD": "REWARDS",
        "BOSS_REWARD": "BOSS_RELIC_REWARDS",
        "GRID": "CARD_SELECT",
        "HAND_SELECT": "CARD_SELECT",
        "MAP": "MAP_SCREEN",
        "CHEST": "TREASURE_ROOM",
        "REST": "REST_ROOM",
        "SHOP_ROOM": "SHOP_ROOM",
        "SHOP_SCREEN": "SHOP_ROOM",
    }
    return mapping.get(screen_type.upper(), "BATTLE" if in_battle else "INVALID")


def parse_comm_message(msg: dict[str, Any]) -> tuple[dict[str, Any], list[CommAction]]:
    """CommunicationMod の 1 メッセージを (Spire Oracle 状態辞書, 候補コマンド一覧) に変換する。"""
    in_game = bool(msg.get("in_game", False))
    avail = [str(c).lower() for c in msg.get("available_commands", [])]
    gs = msg.get("game_state") or {}

    if not in_game or not gs:
        empty_state = {
            "done": False,
            "outcome": "UNDECIDED",
            "in_game": False,
            "in_battle": False,
            "screen_state": "MAIN_MENU",
            "act": 0,
            "floor_num": 0,
            "ascension": 0,
            "cur_hp": 0,
            "max_hp": 1,
            "gold": 0,
            "keys": {"red": False, "green": False, "blue": False},
            "deck": [],
            "relics": [],
            "potions": [],
            "potion_capacity": 3,
        }
        return empty_state, []

    screen_type = str(gs.get("screen_type", "NONE")).upper()
    room_phase = str(gs.get("room_phase", "")).upper()
    screen_state_obj = gs.get("screen_state") or {}
    combat = gs.get("combat_state")
    in_battle = bool(combat) and screen_type in ("NONE", "", "HAND_SELECT")
    is_combat_card_reward = (screen_type == "CARD_REWARD") and (room_phase == "COMBAT" or bool(combat))
    mapped_screen = _map_screen_type(screen_type, in_battle)

    # デッキ・レリック・ポーション変換（すべて学習時と同一の sts::* 公式 enum ID を使用）
    deck_list: list[dict[str, Any]] = [_build_encoded_card_dict(c) for c in gs.get("deck", [])]

    relic_list: list[dict[str, Any]] = []
    for r in gs.get("relics", []):
        rid_str = str(r.get("id", r.get("name", "Unknown")))
        rname = str(r.get("name", rid_str))
        relic_list.append(
            {
                "id": resolve_relic_vocab_id(r),
                "name": rname,
                "canonical_name": rid_str,
                "data": int(r.get("counter", 0)),
            }
        )

    potion_list: list[dict[str, Any]] = []
    raw_potions = gs.get("potions", [])
    for idx, p in enumerate(raw_potions):
        pid = str(p.get("id", ""))
        pname = str(p.get("name", pid))
        if pid == "Potion Slot" or pname == "Potion Slot":
            continue
        potion_list.append(
            {
                "slot": idx,
                "id": resolve_potion_vocab_id(pid, pname),
                "raw_id": pid,
                "name": pname,
                "can_use": bool(p.get("can_use", False)),
                "requires_target": bool(p.get("requires_target", False)),
            }
        )

    keys_raw = gs.get("keys") or {}
    state: dict[str, Any] = {
        "done": screen_type in ("GAME_OVER", "COMPLETE"),
        "outcome": "VICTORY" if screen_type == "COMPLETE" else ("LOSS" if screen_type == "GAME_OVER" else "UNDECIDED"),
        "in_game": True,
        "in_battle": in_battle,
        "screen_state": mapped_screen,
        "raw_screen_type": screen_type,
        "room_phase": room_phase,
        "is_combat_card_reward": is_combat_card_reward,
        "event_id": str(screen_state_obj.get("event_id", "")) if screen_type == "EVENT" else "",
        "event_options": [
            {
                "choice_index": opt.get("choice_index"),
                "disabled": bool(opt.get("disabled", False)),
                "text": str(opt.get("text", opt.get("label", ""))),
            }
            for opt in (screen_state_obj.get("options") or [])
            if isinstance(opt, dict)
        ] if screen_type == "EVENT" else [],
        "act": int(gs.get("act", 1)),
        "floor_num": int(gs.get("floor", 0)),
        "ascension": int(gs.get("ascension_level", 0)),
        "cur_hp": int(gs.get("current_hp", 0)),
        "max_hp": max(1, int(gs.get("max_hp", 80))),
        "gold": int(gs.get("gold", 0)),
        "boss_id": resolve_boss_vocab_id(str(gs.get("act_boss", ""))),
        "cur_room": str(gs.get("room_type", "")),
        "keys": {
            "red": bool(keys_raw.get("ruby", False)),
            "green": bool(keys_raw.get("emerald", False)),
            "blue": bool(keys_raw.get("sapphire", False)),
        },
        "deck": deck_list,
        "relics": relic_list,
        "potions": potion_list,
        "potion_capacity": max(1, len(raw_potions)) if raw_potions else 3,
    }

    actions: list[CommAction] = []

    if in_battle and combat:
        player = combat.get("player") or {}
        p_powers = player.get("powers") or []
        hand_raw = combat.get("hand") or []
        monsters_raw = combat.get("monsters") or []

        hand_list = []
        for hc in hand_raw:
            hname = str(hc.get("name", "Unknown"))
            canon_hname = _canonical_card_name(hc)
            upgrades = int(hc.get("upgrades", 0))
            hand_list.append(
                {
                    "id": resolve_card_vocab_id(hc, canon_hname),
                    "name": canon_hname,
                    "display_name": hname.rstrip("+"),
                    "upgraded": upgrades > 0 or hname.endswith("+"),
                    "cost": int(hc.get("cost", 1)),
                    "cost_for_turn": int(hc.get("cost", 1)),
                    "free_to_play_once": int(hc.get("cost", 1)) == 0,
                    "is_playable": bool(hc.get("is_playable", False)),
                    "has_target": bool(hc.get("has_target", False)),
                    "type": str(hc.get("type", "")).upper(),
                }
            )

        monster_list = []
        total_incoming = 0
        for midx, m in enumerate(monsters_raw):
            mid_str = str(m.get("id", ""))
            mname = str(m.get("name", mid_str or "Monster"))
            is_gone = bool(m.get("is_gone", False))
            half_dead = bool(m.get("half_dead", False))
            cur_hp = int(m.get("current_hp", 0))
            alive = (not is_gone) and cur_hp > 0
            intent = str(m.get("intent", "NONE")).upper()
            raw_base_dmg = int(m.get("move_base_damage", -1))
            raw_adj_dmg = int(m.get("move_adjusted_damage", -1))
            # CommunicationMod は戦闘 1 ターン目直後に intent="DEBUG" で move_base_damage を送ることがある
            is_attacking = ("ATTACK" in intent) or (
                intent == "DEBUG" and (raw_base_dmg > 0 or raw_adj_dmg > 0)
            )
            if is_attacking:
                dmg = raw_adj_dmg if raw_adj_dmg > 0 else max(0, raw_base_dmg)
            else:
                dmg = 0
            hits = max(1, int(m.get("move_hits", 1))) if is_attacking and dmg > 0 else 0
            if alive and not half_dead and is_attacking and dmg > 0:
                total_incoming += dmg * hits

            mpowers = m.get("powers") or []
            monster_list.append(
                {
                    "idx": midx,
                    "id": resolve_monster_vocab_id(mid_str, mname),
                    "name": mname,
                    "cur_hp": cur_hp,
                    "max_hp": max(1, int(m.get("max_hp", max(1, cur_hp)))),
                    "block": int(m.get("block", 0)),
                    "alive": alive,
                    "targetable": alive and not half_dead,
                    "strength": _power_amount(mpowers, "Strength"),
                    "vulnerable": _power_amount(mpowers, "Vulnerable"),
                    "weak": _power_amount(mpowers, "Weak"),
                    "artifact": _power_amount(mpowers, "Artifact"),
                    "enrage": _power_amount(mpowers, "Anger") + _power_amount(mpowers, "Enrage"),
                    "is_attacking": is_attacking,
                    "intent_damage": dmg,
                    "intent_hits": hits,
                }
            )

        state["cur_hp"] = int(player.get("current_hp", state["cur_hp"]))
        state["max_hp"] = max(1, int(player.get("max_hp", state["max_hp"])))
        state["battle"] = {
            "turn": int(combat.get("turn", 1)),
            "encounter_id": 0,
            "is_elite": "ELITE" in state["cur_room"].upper(),
            "is_boss": "BOSS" in state["cur_room"].upper(),
            "is_heart": any("Heart" in m["name"] for m in monster_list),
            "energy": int(player.get("energy", 0)),
            "energy_per_turn": 3,
            "block": int(player.get("block", 0)),
            "strength": _power_amount(p_powers, "Strength"),
            "dexterity": _power_amount(p_powers, "Dexterity"),
            "artifact": _power_amount(p_powers, "Artifact"),
            "vulnerable": _power_amount(p_powers, "Vulnerable"),
            "weak": _power_amount(p_powers, "Weak"),
            "frail": _power_amount(p_powers, "Frail"),
            "cards_played_this_turn": int(combat.get("cards_discarded_this_turn", 0)),
            "hand": hand_list,
            "draw_pile": [_build_encoded_card_dict(c) for c in (combat.get("draw_pile") or []) if isinstance(c, dict)],
            "discard_pile": [_build_encoded_card_dict(c) for c in (combat.get("discard_pile") or []) if isinstance(c, dict)],
            "exhaust_pile": [_build_encoded_card_dict(c) for c in (combat.get("exhaust_pile") or []) if isinstance(c, dict)],
            "draw_pile_size": len(combat.get("draw_pile") or []),
            "discard_pile_size": len(combat.get("discard_pile") or []),
            "exhaust_pile_size": len(combat.get("exhaust_pile") or []),
            "active_powers": [
                {
                    "id": resolve_card_vocab_id({"name": cname}, cname),
                    "name": cname,
                    "amount": amt,
                }
                for cname, amt in (
                    ("Corruption", 1 if _power_amount(p_powers, "Corruption") > 0 or any("corruption" in str(pw.get("id", "")).lower() for pw in p_powers if isinstance(pw, dict)) else 0),
                    ("Barricade", 1 if _power_amount(p_powers, "Barricade") > 0 or any("barricade" in str(pw.get("id", "")).lower() for pw in p_powers if isinstance(pw, dict)) else 0),
                    ("Feel No Pain", _power_amount(p_powers, "Feel No Pain")),
                    ("Dark Embrace", _power_amount(p_powers, "Dark Embrace")),
                    ("Demon Form", _power_amount(p_powers, "Demon Form")),
                    ("Metallicize", _power_amount(p_powers, "Metallicize") + _power_amount(p_powers, "Plated Armor")),
                    ("Evolve", _power_amount(p_powers, "Evolve")),
                    ("Fire Breathing", _power_amount(p_powers, "Fire Breathing")),
                    ("Juggernaut", _power_amount(p_powers, "Juggernaut")),
                    ("Rupture", _power_amount(p_powers, "Rupture")),
                    ("Brutality", _power_amount(p_powers, "Brutality")),
                    ("Combust", _power_amount(p_powers, "Combust")),
                    ("Buffer", _power_amount(p_powers, "Buffer")),
                )
                if amt > 0
            ],
            "monsters": monster_list,
            "total_incoming_damage": total_incoming,
        }

        # 戦闘コマンド列挙
        if screen_type == "HAND_SELECT":
            choices = gs.get("choice_list") or []
            hs_cards = screen_state_obj.get("hand") or hand_raw
            hs_selected = screen_state_obj.get("selected") or []
            state["hand_select"] = {
                "selected_count": len(hs_selected),
                "max_cards": int(screen_state_obj.get("max_cards", len(choices))),
                "can_pick_zero": bool(screen_state_obj.get("can_pick_zero", False)),
            }
            for idx, ch in enumerate(choices):
                card_meta: dict[str, Any] = {"choice_index": idx, "card_name": str(ch)}
                if idx < len(hs_cards) and isinstance(hs_cards[idx], dict):
                    hc_obj = hs_cards[idx]
                    card_meta["canonical_name"] = _canonical_card_name(hc_obj)
                    card_meta["card_type"] = str(hc_obj.get("type", "")).upper()
                    card_meta["ethereal"] = bool(hc_obj.get("ethereal", False))
                actions.append(
                    CommAction(
                        index=len(actions),
                        command=f"CHOOSE {idx}",
                        kind="HAND_SELECT",
                        label=f"手札選択: {ch}",
                        meta=card_meta,
                    )
                )
            if "confirm" in avail:
                actions.append(
                    CommAction(len(actions), "CONFIRM", "CONFIRM", "選択確定 (CONFIRM)", {})
                )
        else:
            if "play" in avail:
                targetable = [m for m in monster_list if m["targetable"]]
                for h_i, hc in enumerate(hand_list):
                    if not hc["is_playable"]:
                        continue
                    card_disp = hc.get("display_name", hc["name"]) + ("+" if hc["upgraded"] else "")
                    if hc["has_target"] and targetable:
                        for m in targetable:
                            actions.append(
                                CommAction(
                                    index=len(actions),
                                    command=f"PLAY {h_i + 1} {m['idx']}",
                                    kind="CARD",
                                    label=f"Play {card_disp} -> {m['name']} (HP {m['cur_hp']})",
                                    meta={"hand_idx": h_i, "card": hc, "target": m},
                                )
                            )
                    else:
                        actions.append(
                            CommAction(
                                index=len(actions),
                                command=f"PLAY {h_i + 1}",
                                kind="CARD",
                                label=f"Play {card_disp}",
                                meta={"hand_idx": h_i, "card": hc, "target": None},
                            )
                        )

            if "potion" in avail:
                targetable = [m for m in monster_list if m["targetable"]]
                for p in potion_list:
                    if not p["can_use"]:
                        continue
                    if p["requires_target"] and targetable:
                        for m in targetable:
                            actions.append(
                                CommAction(
                                    index=len(actions),
                                    command=f"POTION use {p['slot']} {m['idx']}",
                                    kind="POTION",
                                    label=f"Use Potion: {p['name']} -> {m['name']}",
                                    meta={"potion": p, "target": m},
                                )
                            )
                    else:
                        actions.append(
                            CommAction(
                                index=len(actions),
                                command=f"POTION use {p['slot']}",
                                kind="POTION",
                                label=f"Use Potion: {p['name']}",
                                meta={"potion": p, "target": None},
                            )
                        )

            if "end" in avail:
                actions.append(CommAction(len(actions), "END", "END_TURN", "End Turn", {}))
    else:
        # 非戦闘画面の追加メタ情報（MAP = 全体マップ DP 用 / GRID = 鍛冶・削除・変化）
        if screen_type == "MAP":
            parsed_map = _parse_map_state(gs, screen_state_obj)
            if parsed_map is not None:
                state["map"] = parsed_map

        if screen_type == "GRID":
            grid_cards = screen_state_obj.get("cards") or []
            selected_cards = screen_state_obj.get("selected_cards") or []
            selected_uuids = {
                str(sc.get("uuid"))
                for sc in selected_cards
                if isinstance(sc, dict) and sc.get("uuid")
            }
            num_cards = int(screen_state_obj.get("num_cards", 1))
            has_astrolabe = any(r.get("canonical_name") == "Astrolabe" for r in relic_list)
            has_upgraded_in_grid = any(
                int(gc.get("upgrades", 0)) > 0 for gc in grid_cards if isinstance(gc, dict)
            )

            if screen_state_obj.get("for_upgrade"):
                sel_type = "UPGRADE"
            elif screen_state_obj.get("for_purge"):
                sel_type = "REMOVE"
            elif screen_state_obj.get("for_transform"):
                sel_type = "TRANSFORM"
            elif combat:
                # 戦闘中の GRID（Headbutt / Hologram / Exhume / Liquid Memories 等）は鍛冶ではなく戦闘用ピック
                sel_type = "COMBAT_PICK"
            elif (has_astrolabe and num_cards == 3) or has_upgraded_in_grid:
                # アストロラーベ等は全フラグ False で開くため、強化済みカード混在やレリックから TRANSFORM と判定
                sel_type = "TRANSFORM"
            else:
                sel_type = "UPGRADE"

            cs_cards = []
            for gc in grid_cards:
                enc = _build_encoded_card_dict(gc)
                gc_uuid = str(gc.get("uuid", "")) if isinstance(gc, dict) else ""
                enc["already_selected"] = bool(gc_uuid and gc_uuid in selected_uuids)
                cs_cards.append(enc)
            state["card_select"] = {
                "select_type": sel_type,
                "to_select_count": num_cards,
                "selected_count": len(selected_cards),
                "confirm_up": bool(screen_state_obj.get("confirm_up", False)),
                "cards": cs_cards,
            }

        # 非戦闘画面コマンド列挙
        choices = gs.get("choice_list") or []
        if "choose" in avail and choices:
            for idx, ch in enumerate(choices):
                ch_str = str(ch)
                label = _format_non_combat_choice(screen_type, screen_state_obj, idx, ch_str)
                meta: dict[str, Any] = {"choice_index": idx, "raw_choice": ch_str}
                if screen_type == "EVENT":
                    raw_opts = [
                        o for o in (screen_state_obj.get("options") or [])
                        if isinstance(o, dict) and not bool(o.get("disabled", False))
                    ]
                    matched_opt = None
                    for o in raw_opts:
                        if o.get("choice_index") == idx:
                            matched_opt = o
                            break
                    if matched_opt is None and idx < len(raw_opts):
                        matched_opt = raw_opts[idx]
                    opt_text = str(matched_opt.get("text", "")).strip() if matched_opt else ""
                    # Slay the Spire の色タグ (#g, #r, #y, #b, #p) を除去して可読＆パース容易にする
                    clean_opt_text = re.sub(r"#[grybp]", "", opt_text).strip()
                    combined_txt = f"{ch_str} {clean_opt_text}".strip() if clean_opt_text else ch_str
                    if clean_opt_text and clean_opt_text.lower() != ch_str.lower():
                        label = f"Event Option #{idx}: {clean_opt_text}"
                    from spire_ai.afterstate import parse_real_event_option_spec
                    ev_spec = parse_real_event_option_spec(state, idx, combined_txt)
                    ev_spec["action_index"] = len(actions)
                    meta["event_spec"] = ev_spec
                    ev_dict = state.setdefault(
                        "event",
                        {
                            "event_key": str(screen_state_obj.get("event_id", "")),
                            "event_name": str(screen_state_obj.get("event_name", screen_state_obj.get("event_id", ""))),
                            "options": [],
                        },
                    )
                    ev_dict["options"].append(ev_spec)
                elif screen_type == "MAP":
                    nx, ny, room = _extract_map_next_x(screen_state_obj, idx, ch_str)
                    meta["next_x"] = nx
                    meta["next_y"] = ny
                    meta["room"] = room
                    if room == "BOSS":
                        label = "Move to Boss"
                    else:
                        label = f"Map ({nx},{ny}) {room}"
                elif screen_type == "CARD_REWARD":
                    reward_cards = screen_state_obj.get("cards") or []
                    if idx < len(reward_cards) and isinstance(reward_cards[idx], dict):
                        meta["card_obj"] = _build_encoded_card_dict(reward_cards[idx])
                        meta["card_cost"] = int(reward_cards[idx].get("cost", 1))
                elif screen_type == "BOSS_REWARD":
                    boss_relics = screen_state_obj.get("relics") or []
                    if idx < len(boss_relics) and isinstance(boss_relics[idx], dict):
                        br = boss_relics[idx]
                        meta["relic_obj"] = {
                            "id": resolve_relic_vocab_id(br),
                            "name": str(br.get("name", br.get("id", ch_str))),
                            "canonical_name": str(br.get("id", br.get("name", ch_str))),
                            "data": int(br.get("counter", 0)),
                        }
                elif screen_type == "GRID":
                    grid_cards = screen_state_obj.get("cards") or []
                    cs_list = state.get("card_select", {}).get("cards") or []
                    if idx < len(cs_list):
                        meta["card_obj"] = cs_list[idx]
                        meta["already_selected"] = bool(cs_list[idx].get("already_selected", False))
                        meta["select_type"] = state.get("card_select", {}).get("select_type", "UPGRADE")
                    elif idx < len(grid_cards) and isinstance(grid_cards[idx], dict):
                        meta["card_obj"] = _build_encoded_card_dict(grid_cards[idx])
                        meta["already_selected"] = False
                        meta["select_type"] = state.get("card_select", {}).get("select_type", "UPGRADE")
                elif screen_type == "SHOP_SCREEN":
                    low = ch_str.lower()
                    shop_slots = state.setdefault("shop_slots", {})
                    if "purge" in low:
                        meta["shop_kind"] = "purge"
                        meta["price"] = int(screen_state_obj.get("purge_cost", 75))
                        shop_slots[f"CHOOSE {idx}"] = {"kind": "purge", "slot": 0}
                    else:
                        for c_i, sc in enumerate(screen_state_obj.get("cards") or []):
                            if str(sc.get("name", "")).lower() == low or str(sc.get("id", "")).lower() == low:
                                meta["shop_kind"] = "card"
                                meta["price"] = int(sc.get("price", 0))
                                meta["card_obj"] = _build_encoded_card_dict(sc)
                                shop_slots[f"CHOOSE {idx}"] = {"kind": "card", "slot": c_i}
                                break
                        if "shop_kind" not in meta:
                            for r_i, sr in enumerate(screen_state_obj.get("relics") or []):
                                if str(sr.get("name", "")).lower() == low or str(sr.get("id", "")).lower() == low:
                                    meta["shop_kind"] = "relic"
                                    meta["price"] = int(sr.get("price", 0))
                                    meta["relic_obj"] = {
                                        "id": resolve_relic_vocab_id(sr),
                                        "name": str(sr.get("name", sr.get("id", ch_str))),
                                        "canonical_name": str(sr.get("id", sr.get("name", ch_str))),
                                        "data": int(sr.get("counter", 0)),
                                    }
                                    shop_slots[f"CHOOSE {idx}"] = {"kind": "relic", "slot": r_i}
                                    break
                        if "shop_kind" not in meta:
                            for p_i, sp in enumerate(screen_state_obj.get("potions") or []):
                                if str(sp.get("name", "")).lower() == low or str(sp.get("id", "")).lower() == low:
                                    meta["shop_kind"] = "potion"
                                    meta["price"] = int(sp.get("price", 0))
                                    sp_id = str(sp.get("id", ""))
                                    sp_name = str(sp.get("name", sp_id or ch_str))
                                    meta["potion_obj"] = {
                                        "id": resolve_potion_vocab_id(sp_id, sp_name),
                                        "raw_id": sp_id,
                                        "name": sp_name,
                                    }
                                    shop_slots[f"CHOOSE {idx}"] = {"kind": "potion", "slot": p_i}
                                    break
                actions.append(
                    CommAction(
                        index=len(actions),
                        command=f"CHOOSE {idx}",
                        kind=mapped_screen,
                        label=label,
                        meta=meta,
                    )
                )

        # CONFIRM / PROCEED / SKIP / LEAVE / CANCEL は同時出現し得るため独立 if で全て列挙
        if "confirm" in avail:
            actions.append(CommAction(len(actions), "CONFIRM", mapped_screen, "Confirm", {}))
        if "proceed" in avail:
            actions.append(CommAction(len(actions), "PROCEED", mapped_screen, "Proceed / Continue", {}))
        if "skip" in avail:
            actions.append(CommAction(len(actions), "SKIP", mapped_screen, "Proceed / Skip", {}))
        if "leave" in avail:
            actions.append(CommAction(len(actions), "LEAVE", mapped_screen, "Leave Shop", {}))
        if "cancel" in avail:
            cancel_lbl = "Leave Shop" if screen_type == "SHOP_SCREEN" else "Cancel"
            actions.append(CommAction(len(actions), "CANCEL", mapped_screen, cancel_lbl, {}))

    return state, actions


def build_battle_snapshot(msg: dict[str, Any]) -> dict[str, Any] | None:
    """CommunicationMod の生 JSON から C++ search_battle_snapshot() 用の辞書を構築する。"""
    gs = msg.get("game_state") or {}
    combat = gs.get("combat_state")
    screen_type = str(gs.get("screen_type", "NONE")).upper()
    if not combat or screen_type not in ("NONE", ""):
        return None

    player = combat.get("player") or {}
    monsters_raw = combat.get("monsters") or []
    room_type = str(gs.get("room_type", "")).upper()

    def _conv_cards(raw_list: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        out = []
        for c in raw_list or []:
            cost = int(c.get("cost", 1))
            out.append(
                {
                    "id": str(c.get("id", c.get("name", ""))),
                    "upgrades": int(c.get("upgrades", 0)),
                    "cost": cost,
                    "cost_for_turn": cost,
                    "free_to_play_once": (cost == 0),
                    "misc": int(c.get("misc", 0)),
                }
            )
        return out

    def _conv_powers(raw_list: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        return [
            {"id": str(p.get("id", p.get("name", ""))), "amount": int(p.get("amount", 0))}
            for p in (raw_list or [])
        ]

    monsters = []
    is_heart = False
    for m in monsters_raw:
        mid = str(m.get("id", m.get("name", "")))
        if mid == "CorruptHeart":
            is_heart = True
        is_gone = bool(m.get("is_gone", False))
        half_dead = bool(m.get("half_dead", False))
        cur_hp = int(m.get("current_hp", 0))
        alive = (not is_gone) and cur_hp > 0
        intent = str(m.get("intent", "NONE")).upper()
        raw_base_dmg = int(m.get("move_base_damage", -1))
        raw_adj_dmg = int(m.get("move_adjusted_damage", -1))
        # CommunicationMod は戦闘 1 ターン目直後に intent="DEBUG" で実ダメージ値を送ることがある
        is_attacking = ("ATTACK" in intent) or (
            intent == "DEBUG" and (raw_base_dmg > 0 or raw_adj_dmg > 0)
        )
        base_dmg = (raw_base_dmg if raw_base_dmg > 0 else max(0, raw_adj_dmg)) if is_attacking else 0
        hits = max(1, int(m.get("move_hits", 1))) if is_attacking and base_dmg > 0 else 1
        powers_conv = _conv_powers(m.get("powers"))
        snap_intent = intent
        if intent == "DEBUG":
            if is_attacking and base_dmg > 0:
                snap_intent = "ATTACK"
            elif mid == "Lagavulin" and any(pw["id"] == "Metallicize" for pw in powers_conv):
                snap_intent = "SLEEP"
            else:
                snap_intent = "UNKNOWN"
        monsters.append(
            {
                "id": mid,
                "cur_hp": cur_hp,
                "max_hp": max(1, int(m.get("max_hp", max(1, cur_hp)))),
                "block": int(m.get("block", 0)),
                "alive": alive,
                "half_dead": half_dead,
                "is_attacking": is_attacking and base_dmg > 0,
                "move_base_damage": base_dmg,
                "move_hits": hits,
                "intent": snap_intent,
                "powers": powers_conv,
            }
        )

    relic_ids: list[str] = []
    relic_counters: dict[str, int] = {}
    for r in (gs.get("relics") or []):
        rid = str(r.get("id", r.get("name", "")))
        relic_ids.append(rid)
        cnt = r.get("counter")
        if cnt is not None:
            try:
                cnt_i = int(cnt)
                if cnt_i >= 0:
                    relic_counters[rid] = cnt_i
            except (TypeError, ValueError):
                pass
    potion_ids = [str(p.get("id", "Potion Slot")) for p in (gs.get("potions") or [])]

    return {
        "ascension": int(gs.get("ascension_level", 0)),
        "floor_num": int(gs.get("floor", 1)),
        "turn": int(combat.get("turn", 1)),
        "is_elite": "ELITE" in room_type,
        "is_boss": "BOSS" in room_type,
        "is_heart": is_heart,
        "cur_hp": int(player.get("current_hp", gs.get("current_hp", 80))),
        "max_hp": max(1, int(player.get("max_hp", gs.get("max_hp", 80)))),
        "gold": int(gs.get("gold", 0)),
        "energy": int(player.get("energy", 0)),
        "energy_per_turn": 3,
        "block": int(player.get("block", 0)),
        "player_powers": _conv_powers(player.get("powers")),
        "relic_ids": relic_ids,
        "relic_counters": relic_counters,
        "potion_ids": potion_ids,
        "hand": _conv_cards(combat.get("hand")),
        "draw_pile": _conv_cards(combat.get("draw_pile")),
        "discard_pile": _conv_cards(combat.get("discard_pile")),
        "exhaust_pile": _conv_cards(combat.get("exhaust_pile")),
        "monsters": monsters,
    }


def _format_non_combat_choice(
    screen_type: str,
    screen_state_obj: dict[str, Any],
    idx: int,
    raw_choice: str,
) -> str:
    if screen_type == "CARD_REWARD":
        cards = screen_state_obj.get("cards") or []
        if idx < len(cards):
            c = cards[idx]
            canon = _canonical_card_name(c)
            disp = str(c.get("name", canon))
            up = "+" if int(c.get("upgrades", 0)) > 0 and not canon.endswith("+") else ""
            if disp.rstrip("+") != canon:
                return f"Pick Card: {canon}{up} ({disp})"
            return f"Pick Card: {canon}{up}"
        return f"Pick Card: {raw_choice}"
    if screen_type == "BOSS_REWARD":
        relics = screen_state_obj.get("relics") or []
        if idx < len(relics):
            r = relics[idx]
            rid = str(r.get("id", r.get("name", raw_choice)))
            rdisp = str(r.get("name", rid))
            if rdisp != rid:
                return f"Boss Relic: {rid} ({rdisp})"
            return f"Boss Relic: {rid}"
        return f"Boss Relic: {raw_choice}"
    if screen_type == "REST":
        mapping = {
            "rest": "Rest (Heal)",
            "smith": "Smith (Upgrade)",
            "recall": "Recall (Ruby Key)",
            "lift": "Lift (Girya)",
            "dig": "Dig (Shovel)",
            "toke": "Toke (Peace Pipe)",
        }
        return mapping.get(raw_choice.lower(), f"Rest: {raw_choice}")
    if screen_type == "COMBAT_REWARD":
        low = raw_choice.lower()
        if "gold" in low:
            return f"Take Gold ({raw_choice})"
        if "card" in low:
            return f"Open Card Reward ({raw_choice})"
        if "relic" in low:
            return f"Take Relic: {raw_choice}"
        if "potion" in low:
            return f"Take Potion: {raw_choice}"
        if "key" in low:
            return f"Take Key ({raw_choice})"
        return f"Reward: {raw_choice}"
    if screen_type == "SHOP_ROOM":
        if "shop" in raw_choice.lower():
            return "Enter Shop"
        return f"Shop Room: {raw_choice}"
    if screen_type == "SHOP_SCREEN":
        low = raw_choice.lower()
        if "purge" in low:
            cost = screen_state_obj.get("purge_cost", 75)
            return f"Remove Card ({cost}g)"
        for c in screen_state_obj.get("cards") or []:
            if str(c.get("name", "")).lower() == low or str(c.get("id", "")).lower() == low:
                canon = _canonical_card_name(c)
                disp = str(c.get("name", canon))
                price = c.get("price", 0)
                up = "+" if int(c.get("upgrades", 0)) > 0 and not canon.endswith("+") else ""
                return f"Buy Card: {canon}{up} ({price}g)" if disp.rstrip("+") == canon else f"Buy Card: {canon}{up} [{disp}] ({price}g)"
        for r in screen_state_obj.get("relics") or []:
            if str(r.get("name", "")).lower() == low or str(r.get("id", "")).lower() == low:
                return f"Buy Relic: {r.get('name', raw_choice)} ({r.get('price', 0)}g)"
        for p in screen_state_obj.get("potions") or []:
            if str(p.get("name", "")).lower() == low or str(p.get("id", "")).lower() == low:
                return f"Buy Potion: {p.get('name', raw_choice)} ({p.get('price', 0)}g)"
        return f"Shop Choice: {raw_choice}"
    if screen_type == "MAP":
        return f"Map Node: {raw_choice}"
    if screen_type == "EVENT":
        return f"Event Option #{idx}: {raw_choice}"
    if screen_type == "GRID":
        cards = screen_state_obj.get("cards") or []
        if idx < len(cards):
            c = cards[idx]
            canon = _canonical_card_name(c)
            disp = str(c.get("name", canon))
            up = "+" if int(c.get("upgrades", 0)) > 0 and not canon.endswith("+") else ""
            if disp.rstrip("+") != canon:
                return f"Select Card: {canon}{up} ({disp})"
            return f"Select Card: {canon}{up}"
        return f"Select Card: {raw_choice}"
    if screen_type == "CHEST":
        return "Open Chest" if "open" in raw_choice.lower() else raw_choice
    return f"Choose [{idx}]: {raw_choice}"
