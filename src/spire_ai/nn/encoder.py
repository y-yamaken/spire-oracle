"""キャラクター非依存のセット／トークン型状態エンコーダ（v2 互換 & v3 拡張対応）。

Slay the Spire の状態辞書（SpireEnvironment.get_state() / parse_comm_message()）を、
Transformer に入力可能な固定形状の NumPy 配列群へ変換する。

v3 での主な拡張:
- Boss ID トークン（待ち受けボスとのクロスアテンションで対ボス相性ピックを学習）
- Potion トークン列（最大 5 枠の所持ポーション種別 ID + Sacred Bark フラグ）
- 5 カードゾーン分離（MASTER_DECK / HAND / DRAW_PILE / DISCARD_PILE / EXHAUST_PILE, MAX_CARDS=64）
- 残りマップ構造・デッキ統計を含む 48 次元グローバル特徴（マップルート選択の NN 統合）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# 語彙サイズ（全4キャラ＋無色＋呪い／全レリック／全ポーション／全モンスター／全ボスを網羅）
CARD_VOCAB_SIZE = 420
RELIC_VOCAB_SIZE = 220
MONSTER_VOCAB_SIZE = 100
BOSS_VOCAB_SIZE = 80
POTION_VOCAB_SIZE = 64
SCREEN_VOCAB_SIZE = 12

# v2 / v3 ゾーン・トークン長・特徴次元定義
ZONE_VOCAB_SIZE = 4       # v2: 0=PAD, 1=DECK, 2=HAND
ZONE_VOCAB_SIZE_V3 = 6    # v3: 0=PAD, 1=MASTER_DECK, 2=HAND, 3=DRAW_PILE, 4=DISCARD_PILE, 5=EXHAUST_PILE

MAX_CARDS = 48            # v2 互換
MAX_CARDS_V3 = 64         # v3 拡張
MAX_RELICS = 24
MAX_POTIONS = 5
MAX_MONSTERS = 6

GLOBAL_DIM = 32           # v2 互換
GLOBAL_DIM_V3 = 48        # v3 拡張（デッキ構成統計 6 + 残りマップ構造 10 を追加）
CARD_FEAT_DIM = 6
RELIC_FEAT_DIM = 2
POTION_FEAT_DIM = 2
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

_ROOM_ONEHOT_INDEX: dict[str, int] = {
    "MONSTER": 0,
    "ELITE": 1,
    "REST": 2,
    "SHOP": 3,
    "EVENT": 4,
    "TREASURE": 5,
}


@dataclass
class EncodedState:
    """1 盤面分のエンコード済みテンソル（NumPy 形式、v2 / v3 両対応）。"""

    global_feats: np.ndarray              # (32 or 48,) float32
    card_ids: np.ndarray                  # (48 or 64,) int64
    card_zones: np.ndarray                # (48 or 64,) int64
    card_feats: np.ndarray                # (48 or 64, 6) float32
    card_mask: np.ndarray                 # (48 or 64,) bool (True = 有効トークン)
    relic_ids: np.ndarray                 # (24,) int64
    relic_feats: np.ndarray               # (24, 2) float32
    relic_mask: np.ndarray                # (24,) bool
    monster_ids: np.ndarray               # (6,) int64
    monster_feats: np.ndarray             # (6, 10) float32
    monster_mask: np.ndarray              # (6,) bool
    boss_id: np.ndarray | None = None     # () int64 スカラー (v3)
    potion_ids: np.ndarray | None = None  # (5,) int64 (v3)
    potion_feats: np.ndarray | None = None  # (5, 2) float32 (v3)
    potion_mask: np.ndarray | None = None   # (5,) bool (v3)


def _extract_map_features(state: dict[str, Any]) -> np.ndarray:
    """現在位置から Act ボスまでの残りマップ構造を 10 次元ベクトルに要約する。"""
    feats = np.zeros(10, dtype=np.float32)
    mp = state.get("map")
    if not isinstance(mp, dict):
        cur_room = str(state.get("cur_room", "")).upper()
        for key, idx in _ROOM_ONEHOT_INDEX.items():
            if key in cur_room:
                feats[idx] = 1.0
                break
        return feats

    rows = mp.get("rows")
    if not isinstance(rows, list) or not rows:
        return feats

    num_y = min(15, len(rows))
    cur_x = int(mp.get("cur_x", -1))
    cur_y = int(mp.get("cur_y", -1))

    max_y = -1
    for y in range(num_y):
        if any(rows[y][x].get("room", "NONE") != "NONE" for x in range(min(7, len(rows[y])))):
            max_y = y
    if max_y < 0:
        return feats

    # 各ノードからボスまでの最大エリート数・最大休憩数・最短休憩距離・炎エリート到達可否を逆順 DP
    dp_elites = [[0 for _ in range(7)] for _ in range(num_y)]
    dp_rests = [[0 for _ in range(7)] for _ in range(num_y)]
    dp_dist_rest = [[15 for _ in range(7)] for _ in range(num_y)]
    dp_burn = [[False for _ in range(7)] for _ in range(num_y)]

    for y in range(max_y, -1, -1):
        row = rows[y]
        for x in range(min(7, len(row))):
            node = row[x]
            rm = str(node.get("room", "NONE"))
            if rm == "NONE":
                continue
            is_e = 1 if rm == "ELITE" else 0
            is_r = 1 if rm == "REST" else 0
            is_b = bool(node.get("is_burning", False))
            if y == max_y:
                dp_elites[y][x] = is_e
                dp_rests[y][x] = is_r
                dp_dist_rest[y][x] = 0 if is_r else 1
                dp_burn[y][x] = is_b
            else:
                edges = [nx for nx in node.get("edges", []) if 0 <= int(nx) < 7]
                if edges:
                    dp_elites[y][x] = is_e + max(dp_elites[y + 1][int(nx)] for nx in edges)
                    dp_rests[y][x] = is_r + max(dp_rests[y + 1][int(nx)] for nx in edges)
                    dp_dist_rest[y][x] = 0 if is_r else min(15, 1 + min(dp_dist_rest[y + 1][int(nx)] for nx in edges))
                    dp_burn[y][x] = is_b or any(dp_burn[y + 1][int(nx)] for nx in edges)
                else:
                    dp_elites[y][x] = is_e
                    dp_rests[y][x] = is_r
                    dp_dist_rest[y][x] = 0 if is_r else 15
                    dp_burn[y][x] = is_b

    if 0 <= cur_y <= max_y and 0 <= cur_x < 7 and rows[cur_y][cur_x].get("room", "NONE") != "NONE":
        cnode = rows[cur_y][cur_x]
        crm = str(cnode.get("room", "NONE"))
        if crm in _ROOM_ONEHOT_INDEX:
            feats[_ROOM_ONEHOT_INDEX[crm]] = 1.0
        feats[6] = 1.0 if dp_burn[cur_y][cur_x] else 0.0
        feats[7] = min(dp_elites[cur_y][cur_x], 6) / 4.0
        feats[8] = min(dp_rests[cur_y][cur_x], 6) / 4.0
        feats[9] = min(dp_dist_rest[cur_y][cur_x], 15) / 15.0
    else:
        # Act 開始時 (cur_y == -1): y=0 の有効開始ノード全体を集約
        starts = [x for x in range(min(7, len(rows[0]))) if rows[0][x].get("room", "NONE") != "NONE"]
        if starts:
            feats[6] = 1.0 if any(dp_burn[0][x] for x in starts) else 0.0
            feats[7] = min(max(dp_elites[0][x] for x in starts), 6) / 4.0
            feats[8] = min(max(dp_rests[0][x] for x in starts), 6) / 4.0
            feats[9] = min(min(dp_dist_rest[0][x] for x in starts), 15) / 15.0

    return feats


class StateEncoder:
    """SpireEnvironment.get_state() をトークン配列へ変換するエンコーダ（version=2 or 3）。"""

    def __init__(self, version: int = 3, encode_active_powers: bool = False) -> None:
        if version not in (2, 3):
            raise ValueError(f"未対応の StateEncoder バージョンです: {version}")
        self.version = version
        self.encode_active_powers = encode_active_powers

    @property
    def supports_map_features(self) -> bool:
        return self.version >= 3

    def encode(self, state: dict[str, Any]) -> EncodedState:
        is_v3 = self.version >= 3
        g_dim = GLOBAL_DIM_V3 if is_v3 else GLOBAL_DIM
        max_cards = MAX_CARDS_V3 if is_v3 else MAX_CARDS

        g = np.zeros(g_dim, dtype=np.float32)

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
        raw_boss_id = int(state.get("boss_id", 0))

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
        g[15] = min(float(raw_boss_id), 80.0) / 80.0

        has_sacred_bark = any(
            str(r.get("name", "")) == "Sacred Bark" or str(r.get("canonical_name", "")) == "Sacred Bark"
            for r in relics
        )

        if is_v3:
            n_deck = max(1, len(deck))
            n_atk = sum(1 for c in deck if int(c.get("type", -1)) == 0)
            n_skl = sum(1 for c in deck if int(c.get("type", -1)) == 1)
            n_pwr = sum(1 for c in deck if int(c.get("type", -1)) == 2)
            n_bad = sum(1 for c in deck if int(c.get("type", -1)) in (3, 4))
            n_upg = sum(1 for c in deck if bool(c.get("upgraded", False)))
            g[32] = n_atk / n_deck
            g[33] = n_skl / n_deck
            g[34] = n_pwr / n_deck
            g[35] = min(n_bad, 10) / 5.0
            g[36] = n_upg / n_deck
            g[37] = 1.0 if has_sacred_bark else 0.0
            g[38:48] = _extract_map_features(state)

        # カード列
        card_ids = np.zeros(max_cards, dtype=np.int64)
        card_zones = np.zeros(max_cards, dtype=np.int64)
        card_feats = np.zeros((max_cards, CARD_FEAT_DIM), dtype=np.float32)
        card_mask = np.zeros(max_cards, dtype=np.bool_)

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
                if cursor >= max_cards:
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

            # v3 かつ山札・捨て札・廃棄リストが存在する場合は実戦ゾーン別にエンコード
            has_zone_lists = is_v3 and (
                "draw_pile" in battle or "discard_pile" in battle or "exhaust_pile" in battle
            )
            if has_zone_lists:
                for zone_id, key_name in ((3, "draw_pile"), (4, "discard_pile"), (5, "exhaust_pile")):
                    for zc in battle.get(key_name, []) or []:
                        if cursor >= max_cards:
                            break
                        cid = int(zc.get("id", 0))
                        card_ids[cursor] = cid if 0 <= cid < CARD_VOCAB_SIZE else 0
                        card_zones[cursor] = zone_id
                        card_feats[cursor, 0] = 1.0 if zc.get("upgraded", False) else 0.0
                        card_feats[cursor, 1] = np.clip(float(zc.get("cost_for_turn", zc.get("cost", 1))) / 4.0, -0.5, 2.0)
                        card_feats[cursor, 2] = 1.0 if zc.get("free_to_play_once", False) else 0.0
                        if isinstance(zc.get("type"), int):
                            card_feats[cursor, 4] = float(zc.get("type", 0)) / 5.0
                        if isinstance(zc.get("rarity"), int):
                            card_feats[cursor, 5] = float(zc.get("rarity", 0)) / 6.0
                        card_mask[cursor] = True
                        cursor += 1
                if self.encode_active_powers:
                    for ap in battle.get("active_powers", []) or []:
                        if cursor >= max_cards:
                            break
                        cid = int(ap.get("id", 0))
                        amt = float(ap.get("amount", 0))
                        if cid <= 0 or cid >= CARD_VOCAB_SIZE or amt <= 0.0:
                            continue
                        card_ids[cursor] = cid
                        card_zones[cursor] = 1  # 戦闘中の設置済み永続パワー (ACTIVE_POWER)
                        card_feats[cursor, 0] = 1.0
                        card_feats[cursor, 1] = np.clip(amt / 5.0, 0.0, 3.0)
                        card_feats[cursor, 4] = 2.0 / 5.0  # CardType::POWER = 2
                        card_feats[cursor, 5] = 0.5
                        card_mask[cursor] = True
                        cursor += 1
            else:
                for dc in deck:
                    if cursor >= max_cards:
                        break
                    cid = int(dc.get("id", 0))
                    card_ids[cursor] = cid if 0 <= cid < CARD_VOCAB_SIZE else 0
                    card_zones[cursor] = 1
                    card_feats[cursor, 0] = 1.0 if dc.get("upgraded", False) else 0.0
                    card_feats[cursor, 4] = float(dc.get("type", 0)) / 5.0
                    card_feats[cursor, 5] = float(dc.get("rarity", 0)) / 6.0
                    card_mask[cursor] = True
                    cursor += 1
        else:
            # 非戦闘時はマスターデッキをエンコード
            for dc in deck:
                if cursor >= max_cards:
                    break
                cid = int(dc.get("id", 0))
                card_ids[cursor] = cid if 0 <= cid < CARD_VOCAB_SIZE else 0
                card_zones[cursor] = 1  # MASTER_DECK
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

        if not is_v3:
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

        # v3 追加トークン: Boss ID + Potion 列
        boss_arr = np.asarray(raw_boss_id if 0 <= raw_boss_id < BOSS_VOCAB_SIZE else 0, dtype=np.int64)
        potion_ids = np.zeros(MAX_POTIONS, dtype=np.int64)
        potion_feats = np.zeros((MAX_POTIONS, POTION_FEAT_DIM), dtype=np.float32)
        potion_mask = np.zeros(MAX_POTIONS, dtype=np.bool_)
        bark_val = 1.0 if has_sacred_bark else 0.0
        for i, p in enumerate(potions[:MAX_POTIONS]):
            pid = int(p.get("id", 0))
            if pid <= 0:
                continue
            potion_ids[i] = pid if 0 <= pid < POTION_VOCAB_SIZE else 0
            potion_feats[i, 0] = 1.0
            potion_feats[i, 1] = bark_val
            potion_mask[i] = True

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
            boss_id=boss_arr,
            potion_ids=potion_ids,
            potion_feats=potion_feats,
            potion_mask=potion_mask,
        )

    @staticmethod
    def collate(states: list[EncodedState]) -> dict[str, np.ndarray]:
        """複数の EncodedState をバッチ辞書にまとめる（v2 / v3 自動判別）。"""
        out = {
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
        if states and states[0].boss_id is not None:
            out["boss_id"] = np.stack([s.boss_id for s in states], axis=0)  # type: ignore[arg-type]
            out["potion_ids"] = np.stack([s.potion_ids for s in states], axis=0)  # type: ignore[arg-type]
            out["potion_feats"] = np.stack([s.potion_feats for s in states], axis=0)  # type: ignore[arg-type]
            out["potion_mask"] = np.stack([s.potion_mask for s in states], axis=0)  # type: ignore[arg-type]
        return out
