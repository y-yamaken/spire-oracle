"""キャラクター非依存のセット／トークン型状態エンコーダ。

Slay the Spire の状態辞書（SpireEnvironment.get_state()）を、
Transformer に入力可能な固定形状の NumPy 配列群（グローバルトークン + カード列 + レリック列 + 敵列）
へ変換する。カード・レリック・敵は ID 埋め込みで表現するため、将来の他キャラ拡張にそのまま対応できる。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# 語彙サイズ（全4キャラ＋無色＋呪い／全レリック／全モンスターを網羅）
CARD_VOCAB_SIZE = 420
RELIC_VOCAB_SIZE = 220
MONSTER_VOCAB_SIZE = 100
SCREEN_VOCAB_SIZE = 12
ZONE_VOCAB_SIZE = 4  # 0=PAD, 1=DECK, 2=HAND

# トークン上限長
MAX_CARDS = 48
MAX_RELICS = 24
MAX_MONSTERS = 6

# 特徴次元数
GLOBAL_DIM = 32
CARD_FEAT_DIM = 6
RELIC_FEAT_DIM = 2
MONSTER_FEAT_DIM = 10

SCREEN_TO_ID: dict[str, int] = {
    "INVALID": 0,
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


@dataclass
class EncodedState:
    """1 盤面分のエンコード済みテンソル（NumPy 形式）。"""

    global_feats: np.ndarray   # (GLOBAL_DIM,) float32
    card_ids: np.ndarray       # (MAX_CARDS,) int64
    card_zones: np.ndarray     # (MAX_CARDS,) int64
    card_feats: np.ndarray     # (MAX_CARDS, CARD_FEAT_DIM) float32
    card_mask: np.ndarray      # (MAX_CARDS,) bool (True = 有効トークン)
    relic_ids: np.ndarray      # (MAX_RELICS,) int64
    relic_feats: np.ndarray    # (MAX_RELICS, RELIC_FEAT_DIM) float32
    relic_mask: np.ndarray     # (MAX_RELICS,) bool
    monster_ids: np.ndarray    # (MAX_MONSTERS,) int64
    monster_feats: np.ndarray  # (MAX_MONSTERS, MONSTER_FEAT_DIM) float32
    monster_mask: np.ndarray   # (MAX_MONSTERS,) bool


class StateEncoder:
    """SpireEnvironment.get_state() をトークン配列へ変換するエンコーダ。"""

    def encode(self, state: dict[str, Any]) -> EncodedState:
        g = np.zeros(GLOBAL_DIM, dtype=np.float32)

        cur_hp = float(state.get("cur_hp", 0))
        max_hp = max(1.0, float(state.get("max_hp", 80)))
        gold = float(state.get("gold", 0))
        act = float(state.get("act", 1))
        floor_num = float(state.get("floor_num", 0))
        asc = float(state.get("ascension", 0))
        in_battle = 1.0 if state.get("in_battle", False) else 0.0
        screen_id = float(SCREEN_TO_ID.get(str(state.get("screen_state", "INVALID")), 0))

        keys = state.get("keys", {})
        deck = state.get("deck", [])
        relics = state.get("relics", [])
        potions = state.get("potions", [])
        potion_cap = max(1.0, float(state.get("potion_capacity", 3)))

        g[0] = cur_hp / 120.0
        g[1] = max_hp / 120.0
        g[2] = cur_hp / max_hp
        g[3] = min(gold, 1000.0) / 500.0
        g[4] = act / 4.0
        g[5] = floor_num / 56.0
        g[6] = asc / 20.0
        g[7] = in_battle
        g[8] = screen_id / float(SCREEN_VOCAB_SIZE)
        g[9] = 1.0 if keys.get("red", False) else 0.0
        g[10] = 1.0 if keys.get("green", False) else 0.0
        g[11] = 1.0 if keys.get("blue", False) else 0.0
        g[12] = min(len(deck), 50) / 30.0
        g[13] = min(len(relics), 30) / 15.0
        g[14] = len(potions) / potion_cap
        g[15] = min(float(state.get("boss_id", 0)), 80.0) / 80.0

        # カード列（戦闘中は手札を先頭に配置し、残りをデッキカードで埋める）
        card_ids = np.zeros(MAX_CARDS, dtype=np.int64)
        card_zones = np.zeros(MAX_CARDS, dtype=np.int64)
        card_feats = np.zeros((MAX_CARDS, CARD_FEAT_DIM), dtype=np.float32)
        card_mask = np.zeros(MAX_CARDS, dtype=np.bool_)

        cursor = 0
        battle = state.get("battle") if in_battle > 0.5 else None
        if battle is not None:
            g[16] = min(float(battle.get("turn", 0)), 30.0) / 15.0
            g[17] = float(battle.get("energy", 0)) / 6.0
            g[18] = float(battle.get("energy_per_turn", 3)) / 5.0
            g[19] = min(float(battle.get("block", 0)), 100.0) / 40.0
            g[20] = np.clip(float(battle.get("strength", 0)) / 10.0, -2.0, 3.0)
            g[21] = np.clip(float(battle.get("dexterity", 0)) / 10.0, -2.0, 3.0)
            g[22] = min(float(battle.get("artifact", 0)), 5.0) / 5.0
            g[23] = min(float(battle.get("vulnerable", 0)), 5.0) / 5.0
            g[24] = min(float(battle.get("weak", 0)), 5.0) / 5.0
            g[25] = min(float(battle.get("frail", 0)), 5.0) / 5.0
            g[26] = min(float(battle.get("total_incoming_damage", 0)), 100.0) / 40.0
            g[27] = min(float(battle.get("draw_pile_size", 0)), 40.0) / 25.0
            g[28] = min(float(battle.get("discard_pile_size", 0)), 40.0) / 25.0
            g[29] = min(float(battle.get("exhaust_pile_size", 0)), 30.0) / 20.0
            g[30] = 1.0 if battle.get("is_elite", False) else 0.0
            g[31] = 1.0 if battle.get("is_boss", False) else 0.0

            for hc in battle.get("hand", []):
                if cursor >= MAX_CARDS:
                    break
                cid = int(hc.get("id", 0))
                card_ids[cursor] = cid if 0 <= cid < CARD_VOCAB_SIZE else 0
                card_zones[cursor] = 2  # HAND
                card_feats[cursor, 0] = 1.0 if hc.get("upgraded", False) else 0.0
                card_feats[cursor, 1] = np.clip(float(hc.get("cost_for_turn", 1)) / 4.0, -0.5, 2.0)
                card_feats[cursor, 2] = 1.0 if hc.get("free_to_play_once", False) else 0.0
                card_feats[cursor, 3] = 1.0  # in_hand flag
                card_mask[cursor] = True
                cursor += 1

        # マスターデッキのカードを追加（上限まで）
        for dc in deck:
            if cursor >= MAX_CARDS:
                break
            cid = int(dc.get("id", 0))
            card_ids[cursor] = cid if 0 <= cid < CARD_VOCAB_SIZE else 0
            card_zones[cursor] = 1  # DECK
            card_feats[cursor, 0] = 1.0 if dc.get("upgraded", False) else 0.0
            card_feats[cursor, 4] = float(dc.get("type", 0)) / 5.0
            card_feats[cursor, 5] = float(dc.get("rarity", 0)) / 6.0
            card_mask[cursor] = True
            cursor += 1

        # レリック列
        relic_ids = np.zeros(MAX_RELICS, dtype=np.int64)
        relic_feats = np.zeros((MAX_RELICS, RELIC_FEAT_DIM), dtype=np.float32)
        relic_mask = np.zeros(MAX_RELICS, dtype=np.bool_)
        for i, r in enumerate(relics[:MAX_RELICS]):
            rid = int(r.get("id", 0))
            relic_ids[i] = rid if 0 <= rid < RELIC_VOCAB_SIZE else 0
            relic_feats[i, 0] = 1.0
            relic_feats[i, 1] = np.clip(float(r.get("data", 0)) / 10.0, -1.0, 3.0)
            relic_mask[i] = True

        # 敵列（戦闘中のみ有効）
        monster_ids = np.zeros(MAX_MONSTERS, dtype=np.int64)
        monster_feats = np.zeros((MAX_MONSTERS, MONSTER_FEAT_DIM), dtype=np.float32)
        monster_mask = np.zeros(MAX_MONSTERS, dtype=np.bool_)
        if battle is not None:
            for i, m in enumerate(battle.get("monsters", [])[:MAX_MONSTERS]):
                mid = int(m.get("id", 0))
                monster_ids[i] = mid if 0 <= mid < MONSTER_VOCAB_SIZE else 0
                m_cur = float(m.get("cur_hp", 0))
                m_max = max(1.0, float(m.get("max_hp", 1)))
                monster_feats[i, 0] = min(m_cur, 800.0) / 150.0
                monster_feats[i, 1] = min(m_max, 800.0) / 150.0
                monster_feats[i, 2] = m_cur / m_max
                monster_feats[i, 3] = min(float(m.get("block", 0)), 100.0) / 40.0
                monster_feats[i, 4] = 1.0 if m.get("alive", False) else 0.0
                monster_feats[i, 5] = np.clip(float(m.get("strength", 0)) / 10.0, -2.0, 3.0)
                monster_feats[i, 6] = min(float(m.get("vulnerable", 0)), 5.0) / 5.0
                monster_feats[i, 7] = min(float(m.get("weak", 0)), 5.0) / 5.0
                monster_feats[i, 8] = min(float(m.get("intent_damage", 0)), 80.0) / 30.0
                monster_feats[i, 9] = min(float(m.get("intent_hits", 0)), 15.0) / 5.0
                monster_mask[i] = True

        return EncodedState(
            global_feats=g,
            card_ids=card_ids,
            card_zones=card_zones,
            card_feats=card_feats,
            card_mask=card_mask,
            relic_ids=relic_ids,
            relic_feats=relic_feats,
            relic_mask=relic_mask,
            monster_ids=monster_ids,
            monster_feats=monster_feats,
            monster_mask=monster_mask,
        )

    @staticmethod
    def collate(states: list[EncodedState]) -> dict[str, np.ndarray]:
        """複数の EncodedState をバッチ辞書にまとめる。"""
        return {
            "global_feats": np.stack([s.global_feats for s in states], axis=0),
            "card_ids": np.stack([s.card_ids for s in states], axis=0),
            "card_zones": np.stack([s.card_zones for s in states], axis=0),
            "card_feats": np.stack([s.card_feats for s in states], axis=0),
            "card_mask": np.stack([s.card_mask for s in states], axis=0),
            "relic_ids": np.stack([s.relic_ids for s in states], axis=0),
            "relic_feats": np.stack([s.relic_feats for s in states], axis=0),
            "relic_mask": np.stack([s.relic_mask for s in states], axis=0),
            "monster_ids": np.stack([s.monster_ids for s in states], axis=0),
            "monster_feats": np.stack([s.monster_feats for s in states], axis=0),
            "monster_mask": np.stack([s.monster_mask for s in states], axis=0),
        }
