"""実機 CommunicationMod 状態辞書 + CommAction から公開 Pointer フレーム (118 トークン) を構築する変換器。

本番実機プレイ (`CommAdvisor`) でも未公開の山札順や未来乱数を一切参照せず、
C++ `encodeEnvSlotFrame` と完全互換のトークン座標・特徴次元・Pointer リンクを生成する。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spire_ai.bridge.comm_parser import CommAction
from spire_ai.ppo.policy_net import (
    ACT_FEAT_DIM,
    CARD_FEAT_DIM,
    COND_DIM,
    GLOBAL_FEAT_DIM,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_MONSTERS,
    MAX_OPTIONS,
    MAX_POTIONS,
    MAX_RELICS,
    MONSTER_FEAT_DIM,
    OPTION_FEAT_DIM,
    POTION_FEAT_DIM,
    PRIV_DRAW_K,
    RELIC_FEAT_DIM,
    TOK_CARD_BASE,
    TOK_GLOBAL,
    TOK_MONSTER_BASE,
    TOK_OPTION_BASE,
    TOK_POTION_BASE,
    TOK_RELIC_BASE,
)

# C++ ActionVerbId と一致する定数
VERB_PLAY_CARD = 1
VERB_USE_POTION = 2
VERB_END_TURN = 3
VERB_COMBAT_SELECT = 4
VERB_MAP_MOVE = 5
VERB_REWARD_PICK_CARD = 6
VERB_REWARD_GOLD = 7
VERB_REWARD_RELIC = 8
VERB_REWARD_POTION = 9
VERB_REWARD_KEY = 10
VERB_SKIP_PROCEED = 11
VERB_BOSS_RELIC = 12
VERB_REST_ACTION = 13
VERB_SHOP_BUY_CARD = 14
VERB_SHOP_BUY_RELIC = 15
VERB_SHOP_BUY_POTION = 16
VERB_SHOP_REMOVE = 17
VERB_EVENT_OPTION = 18
VERB_DECK_SELECT = 19

ZONE_MASTER_DECK = 1
ZONE_HAND = 2
ZONE_DRAW = 3
ZONE_DISCARD = 4
ZONE_EXHAUST = 5
ZONE_ACTIVE_POWER = 6
ZONE_OFFER_CHOICE = 7


def _hypergeom_zero_prob(n_total: int, n_succ: int, draws: int = 5) -> float:
    if n_total <= 0 or draws <= 0:
        return 0.0
    if n_succ <= 0:
        return 1.0
    d = min(n_total, draws)
    if n_total - n_succ < d:
        return 0.0
    p = 1.0
    for i in range(d):
        p *= float(n_total - n_succ - i) / float(n_total - i)
    return float(max(0.0, min(1.0, p)))


def _hypergeom_at_least_two_prob(n_total: int, n_bad: int, draws: int = 5) -> float:
    if n_total <= 0 or n_bad < 2 or draws < 2:
        return 0.0
    d = min(n_total, draws)
    p0 = _hypergeom_zero_prob(n_total, n_bad, d)
    p1 = 0.0
    if n_total - n_bad >= d - 1:
        prod = float(d) * float(n_bad) / float(n_total)
        for i in range(d - 1):
            prod *= float(n_total - n_bad - i) / float(n_total - 1 - i)
        p1 = prod
    return float(max(0.0, min(1.0, 1.0 - p0 - p1)))


_BLOCK_CARD_NAMES = {
    "Defend",
    "Shrug It Off",
    "True Grit",
    "Armaments",
    "Iron Wave",
    "Ghostly Armor",
    "Flame Barrier",
    "Power Through",
    "Impervious",
    "Sentinel",
    "Second Wind",
    "Entrench",
    "Rage",
    "Panic Button",
    "Finesse",
    "Good Instincts",
}

_SETUP_PRODUCER_NAMES = {
    "Flex",
    "Inflame",
    "Spot Weakness",
    "Limit Break",
    "Demon Form",
    "Corruption",
    "Feel No Pain",
    "Dark Embrace",
    "Barricade",
    "Juggernaut",
    "Rupture",
    "Evolve",
    "Bash",
    "Shockwave",
    "Uppercut",
    "Thunderclap",
    "Intimidate",
    "Disarm",
    "Double Tap",
    "Battle Trance",
    "Offering",
    "Seeing Red",
    "Bloodletting",
    "Apotheosis",
}


_SCREEN_TO_ID = {
    "EVENT_SCREEN": 1,
    "REWARDS": 2,
    "BOSS_RELIC_REWARDS": 3,
    "CARD_SELECT": 4,
    "MAP_SCREEN": 5,
    "TREASURE_ROOM": 6,
    "REST_ROOM": 7,
    "SHOP_ROOM": 8,
    "BATTLE": 9,
}


def encode_comm_public_frame(
    state: dict[str, Any],
    actions: list[CommAction],
    target_heart: bool = True,
) -> dict[str, np.ndarray]:
    """CommunicationMod の状態辞書と合法手一覧をバッチ長 1 の公開 Pointer フレーム辞書へ変換する。"""
    cond = np.zeros((1, COND_DIM), dtype=np.int64)
    global_feats = np.zeros((1, GLOBAL_FEAT_DIM), dtype=np.float32)
    boss_id = np.zeros((1,), dtype=np.int64)
    card_ids = np.zeros((1, MAX_CARDS), dtype=np.int64)
    card_zones = np.zeros((1, MAX_CARDS), dtype=np.int64)
    card_feats = np.zeros((1, MAX_CARDS, CARD_FEAT_DIM), dtype=np.float32)
    card_mask = np.zeros((1, MAX_CARDS), dtype=bool)
    relic_ids = np.zeros((1, MAX_RELICS), dtype=np.int64)
    relic_feats = np.zeros((1, MAX_RELICS, RELIC_FEAT_DIM), dtype=np.float32)
    relic_mask = np.zeros((1, MAX_RELICS), dtype=bool)
    potion_ids = np.zeros((1, MAX_POTIONS), dtype=np.int64)
    potion_feats = np.zeros((1, MAX_POTIONS, POTION_FEAT_DIM), dtype=np.float32)
    potion_mask = np.zeros((1, MAX_POTIONS), dtype=bool)
    monster_ids = np.zeros((1, MAX_MONSTERS), dtype=np.int64)
    monster_feats = np.zeros((1, MAX_MONSTERS, MONSTER_FEAT_DIM), dtype=np.float32)
    monster_mask = np.zeros((1, MAX_MONSTERS), dtype=bool)
    option_feats = np.zeros((1, MAX_OPTIONS, OPTION_FEAT_DIM), dtype=np.float32)
    option_mask = np.zeros((1, MAX_OPTIONS), dtype=bool)
    act_verbs = np.zeros((1, MAX_ACTIONS), dtype=np.int64)
    act_src_tok = np.full((1, MAX_ACTIONS), -1, dtype=np.int64)
    act_dst_tok = np.full((1, MAX_ACTIONS), -1, dtype=np.int64)
    act_feats = np.zeros((1, MAX_ACTIONS, ACT_FEAT_DIM), dtype=np.float32)
    act_mask = np.zeros((1, MAX_ACTIONS), dtype=bool)
    # 実機推論では未公開山札順を物理的に -1 固定
    priv_draw_order = np.full((1, PRIV_DRAW_K), -1, dtype=np.int64)

    in_battle = bool(state.get("in_battle", False))
    screen_name = "BATTLE" if in_battle else str(state.get("screen_state", "INVALID"))
    scr_id = int(_SCREEN_TO_ID.get(screen_name, 0))
    asc = max(0, min(20, int(state.get("ascension", 20))))
    act_num = max(1, min(4, int(state.get("act", 1))))
    floor_num = int(state.get("floor_num", 0))

    cond[0] = [asc, act_num, scr_id, 1 if target_heart else 0]
    boss_id[0] = max(0, min(79, int(state.get("boss_id", 0))))

    cur_hp = float(state.get("cur_hp", 75))
    max_hp = float(max(1, int(state.get("max_hp", 75))))
    gold = float(state.get("gold", 99))

    deck = list(state.get("deck", []))
    relics = list(state.get("relics", []))
    potions = list(state.get("potions", []))
    pot_cap = max(1, int(state.get("potion_capacity", 2 if asc >= 11 else 3)))

    deck_copies: dict[int, int] = {}
    deck_upg_copies: dict[int, int] = {}
    n_deck = len(deck)
    n_atk = n_skl = n_pwr = n_junk = n_upg = n_blk = n_un_str = n_un_def = 0
    for dc in deck:
        cid = max(0, min(419, int(dc.get("id", 0))))
        deck_copies[cid] = deck_copies.get(cid, 0) + 1
        upg = bool(dc.get("upgraded", False))
        if upg:
            deck_upg_copies[cid] = deck_upg_copies.get(cid, 0) + 1
            n_upg += 1
        ct = int(dc.get("type", 0))
        if ct == 0:
            n_atk += 1
        elif ct == 1:
            n_skl += 1
        elif ct == 2:
            n_pwr += 1
        else:
            n_junk += 1
        cname = str(dc.get("name", "")).rstrip("+")
        if cname in _BLOCK_CARD_NAMES:
            n_blk += 1
        if cname == "Strike" and not upg:
            n_un_str += 1
        elif cname == "Defend" and not upg:
            n_un_def += 1

    keys = state.get("keys", {}) or {}
    shop_info = state.get("shop") or {}
    remove_cost = float(shop_info.get("remove_cost", 75))

    g = global_feats[0]
    g[0] = cur_hp / 100.0
    g[1] = max_hp / 100.0
    g[2] = cur_hp / max_hp
    g[3] = min(gold, 1000.0) / 400.0
    g[4] = float(act_num) / 4.0
    g[5] = float(floor_num) / 56.0
    g[6] = float(asc) / 20.0
    g[7] = 1.0 if in_battle else 0.0
    if 0 <= scr_id < 10:
        g[8 + scr_id] = 1.0
    g[18] = 1.0 if keys.get("red") else 0.0
    g[19] = 1.0 if keys.get("green") else 0.0
    g[20] = 1.0 if keys.get("blue") else 0.0
    g[21] = 1.0 if target_heart else 0.0
    g[22] = min(float(n_deck), 50.0) / 30.0
    g[23] = min(float(len(relics)), 30.0) / 15.0
    g[24] = float(len(potions)) / float(pot_cap)
    g[25] = float(max(0, pot_cap - len(potions))) / 5.0
    g[27] = max(-1.0, min(3.0, (gold - remove_cost) / 150.0))

    inv_d = 1.0 / float(max(1, n_deck))
    g[28] = float(n_atk) * inv_d
    g[29] = float(n_skl) * inv_d
    g[30] = float(n_pwr) * inv_d
    g[31] = min(float(n_junk), 10.0) / 5.0
    g[32] = float(n_upg) * inv_d
    g[33] = min(float(n_un_str), 6.0) / 5.0
    g[34] = min(float(n_un_def), 6.0) / 5.0
    g[35] = _hypergeom_zero_prob(n_deck, n_blk, 5)
    g[36] = _hypergeom_zero_prob(n_deck, n_atk, 5)
    g[37] = _hypergeom_at_least_two_prob(n_deck, n_junk + n_un_str + n_un_def, 5)
    g[38] = remove_cost / 150.0

    # Relics
    for i, r in enumerate(relics[:MAX_RELICS]):
        rid = max(0, min(219, int(r.get("id", 0))))
        relic_ids[0, i] = rid
        relic_mask[0, i] = True
        relic_feats[0, i, 0] = max(-1.0, min(3.0, float(r.get("data", 0)) / 10.0))

    # Potions
    for pd in potions:
        slot = int(pd.get("slot", 0))
        if 0 <= slot < MAX_POTIONS:
            pid = max(0, min(63, int(pd.get("id", 0))))
            if pid > 0:
                potion_ids[0, slot] = pid
                potion_mask[0, slot] = True
                potion_feats[0, slot, 1] = 1.0 if in_battle else 0.0
                potion_feats[0, slot, 3] = float(slot) / 4.0

    def _write_card(slot_idx: int, c_obj: dict[str, Any], zone: int, playable: bool = False) -> None:
        if slot_idx < 0 or slot_idx >= MAX_CARDS:
            return
        cid = max(0, min(419, int(c_obj.get("id", 0))))
        card_ids[0, slot_idx] = cid
        card_zones[0, slot_idx] = zone
        card_mask[0, slot_idx] = True
        cf = card_feats[0, slot_idx]
        upg = bool(c_obj.get("upgraded", False))
        cf[0] = 1.0 if upg else 0.0
        cost = int(c_obj.get("cost_for_turn", c_obj.get("cost", 1)))
        cf[1] = max(0.0, min(2.0, float(max(0, cost)) / 4.0))
        cf[2] = 1.0 if cost == -1 else 0.0
        cf[3] = 1.0 if playable else 0.0
        ct = int(c_obj.get("type", 0))
        if 0 <= ct <= 2:
            cf[4 + ct] = 1.0
        else:
            cf[7] = 1.0
        rar = int(c_obj.get("rarity", 0))
        cf[8] = 1.0 if rar == 2 else (0.67 if rar == 1 else (0.33 if rar == 0 else 0.0))
        cf[9] = min(float(deck_copies.get(cid, 0)), 6.0) / 4.0
        cf[10] = min(float(deck_upg_copies.get(cid, 0)), 6.0) / 4.0
        cname = str(c_obj.get("name", "")).rstrip("+")
        cf[11] = 1.0 if cname in ("Strike", "Defend") else 0.0
        cf[12] = 1.0 if cname in _SETUP_PRODUCER_NAMES else 0.0

    n_act = min(MAX_ACTIONS, len(actions))
    if in_battle:
        b = state.get("battle") or {}
        g[46] = min(float(b.get("turn", 1)), 20.0) / 10.0
        g[47] = min(float(b.get("energy", 3)), 10.0) / 4.0
        g[48] = min(float(b.get("energy_per_turn", 3)), 6.0) / 4.0
        g[49] = min(float(b.get("block", 0)), 150.0) / 40.0
        inc = float(b.get("total_incoming_damage", 0))
        g[50] = min(inc, 150.0) / 40.0
        g[51] = min(max(0.0, inc - float(b.get("block", 0))) / max(1.0, cur_hp), 2.5)
        g[54] = max(-2.0, min(4.0, float(b.get("strength", 0)) / 10.0))
        g[55] = max(-2.0, min(4.0, float(b.get("dexterity", 0)) / 10.0))

        monsters = list(b.get("monsters", []))
        alive_cnt = 0
        tot_ehp = 0.0
        for i, m in enumerate(monsters[:MAX_MONSTERS]):
            if not m.get("alive", True):
                continue
            alive_cnt += 1
            mhp = float(max(0, int(m.get("cur_hp", 0))))
            mmax = float(max(1, int(m.get("max_hp", 1))))
            tot_ehp += mhp
            monster_ids[0, i] = max(0, min(99, int(m.get("id", 0))))
            monster_mask[0, i] = True
            mf = monster_feats[0, i]
            mf[0] = mhp / mmax
            mf[1] = min(mhp, 900.0) / 300.0
            mf[2] = min(float(m.get("block", 0)), 150.0) / 50.0
            atk = bool(m.get("is_attacking", False))
            idmg = float(m.get("intent_damage", 0))
            ihits = float(m.get("intent_hits", 0))
            mf[3] = 1.0 if atk else 0.0
            mf[4] = min(idmg, 100.0) / 40.0
            mf[5] = min(ihits, 15.0) / 6.0
            mf[6] = min(idmg * max(1.0, ihits), 150.0) / 60.0
            mf[7] = max(-2.0, min(4.0, float(m.get("strength", 0)) / 10.0))
            mf[8] = min(float(m.get("vulnerable", 0)), 8.0) / 4.0
            mf[9] = min(float(m.get("weak", 0)), 8.0) / 4.0
            mf[10] = min(float(m.get("artifact", 0)), 5.0) / 3.0
        g[52] = float(alive_cnt) / 4.0
        g[53] = min(tot_ehp, 1000.0) / 300.0

        cursor = 0
        hand_tok: dict[int, int] = {}
        for hi, hc in enumerate(list(b.get("hand", []))[:10]):
            _write_card(cursor, hc, ZONE_HAND, playable=True)
            hand_tok[hi] = TOK_CARD_BASE + cursor
            cursor += 1

        # Draw pile はソート配置して順序リークを排除
        draw_cards = sorted(
            list(b.get("draw_pile", [])),
            key=lambda x: (int(x.get("id", 0)), int(bool(x.get("upgraded", False)))),
        )
        for dc in draw_cards:
            if cursor >= MAX_CARDS:
                break
            _write_card(cursor, dc, ZONE_DRAW, playable=False)
            cursor += 1
        for dc in list(b.get("discard_pile", [])):
            if cursor >= MAX_CARDS:
                break
            _write_card(cursor, dc, ZONE_DISCARD, playable=False)
            cursor += 1
        for dc in list(b.get("exhaust_pile", [])):
            if cursor >= MAX_CARDS:
                break
            _write_card(cursor, dc, ZONE_EXHAUST, playable=False)
            cursor += 1

        for ai in range(n_act):
            ca = actions[ai]
            act_mask[0, ai] = True
            meta = ca.meta or {}
            if ca.kind == "PLAY":
                act_verbs[0, ai] = VERB_PLAY_CARD
                h_idx = int(meta.get("card_index", 1)) - 1
                act_src_tok[0, ai] = hand_tok.get(h_idx, TOK_GLOBAL)
                t_idx = meta.get("target_index")
                if t_idx is not None and 0 <= int(t_idx) < MAX_MONSTERS and monster_mask[0, int(t_idx)]:
                    act_dst_tok[0, ai] = TOK_MONSTER_BASE + int(t_idx)
            elif ca.kind == "POTION":
                act_verbs[0, ai] = VERB_USE_POTION
                p_idx = int(meta.get("slot", 0))
                if 0 <= p_idx < MAX_POTIONS and potion_mask[0, p_idx]:
                    act_src_tok[0, ai] = TOK_POTION_BASE + p_idx
                t_idx = meta.get("target_index")
                if t_idx is not None and 0 <= int(t_idx) < MAX_MONSTERS and monster_mask[0, int(t_idx)]:
                    act_dst_tok[0, ai] = TOK_MONSTER_BASE + int(t_idx)
                act_feats[0, ai, 3] = 1.0
            elif ca.kind == "END":
                act_verbs[0, ai] = VERB_END_TURN
                act_src_tok[0, ai] = TOK_GLOBAL
                act_feats[0, ai, 4] = 1.0
            else:
                act_verbs[0, ai] = VERB_COMBAT_SELECT
                act_src_tok[0, ai] = TOK_GLOBAL
    else:
        cursor = 0
        for dc in deck[:52]:
            _write_card(cursor, dc, ZONE_MASTER_DECK, playable=False)
            cursor += 1
        opt_cursor = 0
        for ai in range(n_act):
            ca = actions[ai]
            act_mask[0, ai] = True
            meta = ca.meta or {}
            if screen_name == "MAP_SCREEN":
                act_verbs[0, ai] = VERB_MAP_MOVE
            elif screen_name == "REWARDS":
                act_verbs[0, ai] = VERB_SKIP_PROCEED if ca.kind in ("PROCEED", "SKIP") else VERB_REWARD_PICK_CARD
            elif screen_name == "BOSS_RELIC_REWARDS":
                act_verbs[0, ai] = VERB_SKIP_PROCEED if ca.kind in ("PROCEED", "SKIP") else VERB_BOSS_RELIC
            elif screen_name == "REST_ROOM":
                act_verbs[0, ai] = VERB_REST_ACTION
            elif screen_name == "SHOP_ROOM":
                act_verbs[0, ai] = VERB_SKIP_PROCEED if ca.kind in ("PROCEED", "SKIP", "LEAVE") else VERB_SHOP_BUY_CARD
            elif screen_name == "CARD_SELECT":
                act_verbs[0, ai] = VERB_DECK_SELECT
            elif screen_name == "EVENT_SCREEN":
                act_verbs[0, ai] = VERB_EVENT_OPTION
            else:
                act_verbs[0, ai] = VERB_SKIP_PROCEED

            card_meta = meta.get("card")
            if isinstance(card_meta, dict) and cursor < MAX_CARDS:
                _write_card(cursor, card_meta, ZONE_OFFER_CHOICE, playable=True)
                act_src_tok[0, ai] = TOK_CARD_BASE + cursor
                cursor += 1
            elif opt_cursor < MAX_OPTIONS:
                option_mask[0, opt_cursor] = True
                act_src_tok[0, ai] = TOK_OPTION_BASE + opt_cursor
                opt_cursor += 1
            else:
                act_src_tok[0, ai] = TOK_GLOBAL

    if n_act == 0:
        act_mask[0, 0] = True

    return {
        "cond": cond,
        "global_feats": global_feats,
        "boss_id": boss_id,
        "card_ids": card_ids,
        "card_zones": card_zones,
        "card_feats": card_feats,
        "card_mask": card_mask,
        "relic_ids": relic_ids,
        "relic_feats": relic_feats,
        "relic_mask": relic_mask,
        "potion_ids": potion_ids,
        "potion_feats": potion_feats,
        "potion_mask": potion_mask,
        "monster_ids": monster_ids,
        "monster_feats": monster_feats,
        "monster_mask": monster_mask,
        "option_feats": option_feats,
        "option_mask": option_mask,
        "act_verbs": act_verbs,
        "act_src_tok": act_src_tok,
        "act_dst_tok": act_dst_tok,
        "act_feats": act_feats,
        "act_mask": act_mask,
        "priv_draw_order": priv_draw_order,
    }
