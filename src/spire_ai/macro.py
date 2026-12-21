"""思考根拠付きマクロ戦略モジュール（Phase 1 ベースライン＆Phase 2 NN 比較対象）。

カードピック、マップルート（DP 先読み）、焚き火、ボスレリック、ショップ、
カード選択、イベントを「候補手ごとのスコア＋日本語理由」付きで決定する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spire_ai.env import LegalAction


@dataclass(frozen=True)
class MacroCandidate:
    """マクロ選択における 1 候補手の評価と理由。"""

    action_index: int
    label: str
    score: float
    reason: str


@dataclass(frozen=True)
class MacroDecision:
    """マクロ選択の最終決定と候補ランキング。"""

    chosen_index: int
    chosen_label: str
    reason: str
    candidates: tuple[MacroCandidate, ...]


# アイアンクラッド主要カードの基礎評価（A0〜A20H 定石ベース）
CARD_BASE_SCORE: dict[str, float] = {
    # S ティア（デッキの核・万能強カード）
    "Offering": 95.0,
    "Feed": 90.0,
    "Corruption": 92.0,
    "Feel No Pain": 88.0,
    "Dark Embrace": 88.0,
    "Impervious": 86.0,
    "Battle Trance": 84.0,
    "Shockwave": 82.0,
    "Reaper": 82.0,
    "Fiend Fire": 84.0,
    "Immolate": 84.0,
    "Apotheosis": 92.0,
    "Master of Strategy": 85.0,
    "Panic Button": 78.0,
    # A ティア（高効率防御・ドロー・スケーリング・フロントロード）
    "Shrug It Off": 76.0,
    "Pommel Strike": 75.0,
    "Flame Barrier": 76.0,
    "Disarm": 75.0,
    "Burning Pact": 74.0,
    "True Grit": 72.0,
    "Power Through": 73.0,
    "Second Wind": 74.0,
    "Spot Weakness": 72.0,
    "Inflame": 74.0,
    "Demon Form": 74.0,
    "Barricade": 72.0,
    "Whirlwind": 76.0,
    "Carnage": 72.0,
    "Uppercut": 72.0,
    "Headbutt": 68.0,
    "Anger": 66.0,
    "Armaments": 68.0,
    "Limit Break": 70.0,
    "Evolve": 68.0,
    "Metallicize": 66.0,
    "Bloodletting": 66.0,
    "See Red": 60.0,
    "Body Slam": 64.0,
    "Entrench": 62.0,
    "Double Tap": 64.0,
    "Exhume": 72.0,
    "Twin Strike": 62.0,
    "Hemokinesis": 72.0,
    "Blood for Blood": 68.0,
    "Bludgeon": 70.0,
    "Clothesline": 62.0,
    "Iron Wave": 58.0,
    "Sword Boomerang": 60.0,
    "Pummel": 60.0,
    "Heavy Blade": 58.0,
    "Dropkick": 60.0,
    "Rage": 60.0,
    "Ghostly Armor": 64.0,
    "Sentinel": 58.0,
    "Combust": 62.0,
    "Fire Breathing": 58.0,
    "Juggernaut": 56.0,
    "Brutality": 62.0,
    "Cleave": 60.0,
    "Perfected Strike": 56.0,
    "Rampage": 52.0,
    "Wild Strike": 50.0,
    "Reckless Charge": 52.0,
    "Flex": 54.0,
    "Warcry": 52.0,
    "Havoc": 54.0,
    "Intimidate": 58.0,
    "Thunderclap": 56.0,
    "Infernal Blade": 56.0,
    "Dual Wield": 56.0,
    "Rupture": 54.0,
    "Berserk": 52.0,
    "Sever Soul": 56.0,
    "Searing Blow": 35.0,
    "Clash": 30.0,
    # 初期カード
    "Bash": 55.0,
    "Defend": 22.0,
    "Strike": 15.0,
}

# 攻撃カード（Act 1 序盤のフロントロード評価用）
FRONTLOAD_ATTACKS = {
    "Immolate", "Carnage", "Hemokinesis", "Bludgeon", "Whirlwind", "Fiend Fire",
    "Uppercut", "Pommel Strike", "Twin Strike", "Anger", "Headbutt", "Clothesline",
    "Iron Wave", "Cleave", "Blood for Blood", "Perfected Strike", "Sword Boomerang",
    "Pummel", "Heavy Blade", "Feed", "Reaper", "Wild Strike", "Reckless Charge",
}

EXHAUST_CORE = {"Corruption", "Feel No Pain", "Dark Embrace"}
EXHAUST_SYNERGY = {
    "Feel No Pain", "Dark Embrace", "Corruption", "Second Wind", "Burning Pact",
    "True Grit", "Fiend Fire", "Power Through", "Sentinel", "Sever Soul", "Exhume",
    "Shrug It Off", "Impervious", "Flame Barrier", "Shockwave", "Disarm",
}
STRENGTH_ENABLERS = {"Inflame", "Spot Weakness", "Demon Form", "Limit Break", "Flex"}
STRENGTH_PAYOFFS = {"Twin Strike", "Sword Boomerang", "Pummel", "Heavy Blade", "Whirlwind", "Reaper", "Anger"}

# アップグレード優先度（高いほど優先）
UPGRADE_PRIORITY: dict[str, float] = {
    "Apotheosis": 100.0,
    "Armaments": 92.0,
    "True Grit": 88.0,
    "Whirlwind": 86.0,
    "Immolate": 86.0,
    "Shockwave": 85.0,
    "Uppercut": 84.0,
    "Pommel Strike": 84.0,
    "Feel No Pain": 83.0,
    "Dark Embrace": 83.0,
    "Corruption": 82.0,
    "Flame Barrier": 82.0,
    "Battle Trance": 82.0,
    "Hemokinesis": 82.0,
    "Body Slam": 85.0,
    "Limit Break": 86.0,
    "Bash": 80.0,
    "Inflame": 79.0,
    "Spot Weakness": 79.0,
    "Shrug It Off": 78.0,
    "Disarm": 78.0,
    "Fiend Fire": 78.0,
    "Feed": 78.0,
    "Carnage": 77.0,
    "Burning Pact": 77.0,
    "Second Wind": 77.0,
    "Power Through": 76.0,
    "Barricade": 80.0,
    "Demon Form": 75.0,
    "Impervious": 74.0,
    "Metallicize": 72.0,
    "Headbutt": 70.0,
    "Twin Strike": 68.0,
    "Anger": 68.0,
    "Clothesline": 68.0,
    "Defend": 42.0,
    "Strike": 35.0,
}

# ボスレリックの基礎評価
LOW_VALUE_CHEST_RELICS = {
    "Tiny Chest",
    "The Boot",
    "Boot",
    "Juzu Bracelet",
    "Ceramic Fish",
    "Darkstone Periapt",
    "Dream Catcher",
    "Blue Candle",
    "Bottled Flame",
    "Maw Bank",
}
BOSS_RELIC_SCORE: dict[str, float] = {
    "Runic Pyramid": 92.0,
    "Snecko Eye": 90.0,
    "Coffee Dripper": 86.0,
    "Cursed Key": 84.0,
    "Fusion Hammer": 82.0,
    "Philosopher's Stone": 80.0,
    "Sozu": 78.0,
    "Slaver's Collar": 76.0,
    "Black Blood": 75.0,
    "Mark of Pain": 74.0,
    "Ectoplasm": 74.0,
    "Pandora's Box": 78.0,
    "Astrolabe": 74.0,
    "Runic Cube": 74.0,
    "Black Star": 72.0,
    "Velvet Choker": 68.0,
    "Empty Cage": 66.0,
    "Calling Bell": 68.0,
    "Busted Crown": 56.0,
    "Runic Dome": 64.0,
    "Sacred Bark": 64.0,
    "Tiny House": 52.0,
}


def _clean_card_name(name: str) -> str:
    return name.rstrip("+").strip()


def score_card_for_deck(
    card_name: str,
    upgraded: bool,
    state: dict[str, Any],
) -> tuple[float, str]:
    """現在のデッキ・Act・シナジーを踏まえたカード価値と理由を返す。"""
    base_name = _clean_card_name(card_name)
    score = CARD_BASE_SCORE.get(base_name, 48.0)
    reasons: list[str] = []

    deck = state.get("deck", [])
    deck_names = [_clean_card_name(c["name"]) for c in deck]
    deck_size = len(deck)
    act = int(state.get("act", 1))
    floor_num = int(state.get("floor_num", 0))

    if upgraded:
        score += 10.0
        reasons.append("強化済み+10")

    # Act 1 序盤は火力（フロントロード）を強く評価
    if act == 1 and floor_num <= 8:
        attack_added = sum(1 for n in deck_names if n in FRONTLOAD_ATTACKS)
        if base_name in FRONTLOAD_ATTACKS and attack_added < 4:
            score += 14.0
            reasons.append("Act1序盤火力")
        elif base_name in {"Demon Form", "Barricade", "Limit Break"} and attack_added < 2:
            score -= 10.0
            reasons.append("Act1序盤には重い")

    # 廃棄シナジー
    exhaust_core_cnt = sum(1 for n in deck_names if n in EXHAUST_CORE)
    if exhaust_core_cnt > 0 and base_name in EXHAUST_SYNERGY:
        bonus = min(18.0, 8.0 * exhaust_core_cnt)
        score += bonus
        reasons.append(f"廃棄シナジー+{bonus:.0f}")

    # 筋力シナジー
    str_enabler_cnt = sum(1 for n in deck_names if n in STRENGTH_ENABLERS)
    if str_enabler_cnt > 0 and base_name in STRENGTH_PAYOFFS:
        bonus = min(14.0, 7.0 * str_enabler_cnt)
        score += bonus
        reasons.append(f"筋力シナジー+{bonus:.0f}")

    # ブロック軸シナジー
    if "Barricade" in deck_names and base_name in {"Body Slam", "Entrench", "Impervious", "Flame Barrier", "Shrug It Off"}:
        score += 14.0
        reasons.append("バリケード軸+14")

    # 同名カードの過剰重複ペナルティ
    same_cnt = sum(1 for n in deck_names if n == base_name)
    if same_cnt >= 1:
        if base_name in {"Corruption", "Barricade", "Demon Form", "Evolve", "Dark Embrace", "Apotheosis"}:
            score -= 28.0 * same_cnt
            reasons.append("重複パワー減点")
        elif same_cnt >= 2:
            score -= 10.0 * (same_cnt - 1)
            reasons.append("重複減点")

    # デッキ肥大化ペナルティ（薄い方が回る）
    if deck_size >= 22:
        penalty = (deck_size - 21) * 1.8
        score -= penalty
        reasons.append(f"デッキ肥大-{penalty:.0f}")

    reason_str = " / ".join(reasons) if reasons else "基礎カード評価"
    return score, reason_str


class MacroStrategy:
    """非戦闘画面（マップ・報酬・焚き火・ショップ・ボスレリック・カード選択・イベント）の戦略。"""

    def __init__(self, target_heart: bool = False) -> None:
        self.target_heart = target_heart

    def decide(
        self,
        state: dict[str, Any],
        actions: list[LegalAction],
    ) -> MacroDecision:
        """現在状態と合法手から、根拠付きでマクロ行動を決定する。"""
        if len(actions) == 1:
            a = actions[0]
            return MacroDecision(
                chosen_index=a.index,
                chosen_label=a.label,
                reason="唯一の合法手",
                candidates=(MacroCandidate(a.index, a.label, 0.0, "唯一の合法手"),),
            )

        screen = state.get("screen_state", "")
        if screen == "REWARDS":
            return self._decide_rewards(state, actions)
        if screen == "MAP_SCREEN":
            return self._decide_map(state, actions)
        if screen == "REST_ROOM":
            return self._decide_rest(state, actions)
        if screen == "BOSS_RELIC_REWARDS":
            return self._decide_boss_relic(state, actions)
        if screen == "SHOP_ROOM":
            return self._decide_shop(state, actions)
        if screen == "CARD_SELECT":
            return self._decide_card_select(state, actions)
        if screen == "TREASURE_ROOM":
            return self._decide_treasure(state, actions)
        if screen == "EVENT_SCREEN":
            return self._decide_event(state, actions)

        # フォールバック
        cands = tuple(MacroCandidate(a.index, a.label, 0.0, "デフォルト選択") for a in actions)
        return MacroDecision(actions[0].index, actions[0].label, "デフォルト選択", cands)

    def _finalize(self, scored: list[MacroCandidate]) -> MacroDecision:
        scored.sort(key=lambda c: c.score, reverse=True)
        best = scored[0]
        return MacroDecision(
            chosen_index=best.action_index,
            chosen_label=best.label,
            reason=best.reason,
            candidates=tuple(scored),
        )

    def _decide_rewards(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        potions = state.get("potions", [])
        potion_cap = int(state.get("potion_capacity", 3))
        potions_full = len(potions) >= potion_cap
        keys = state.get("keys", {})
        act = int(state.get("act", 1))
        deck_size = len(state.get("deck", []))
        skip_threshold = 54.0 if deck_size < 16 else (62.0 if deck_size < 24 else 70.0)

        scored: list[MacroCandidate] = []
        for a in actions:
            lbl = a.label
            if lbl.startswith("Take Gold"):
                scored.append(MacroCandidate(a.index, lbl, 300.0, "ゴールドは必ず回収"))
            elif lbl.startswith("Take Key"):
                rewards = state.get("rewards", {})
                is_sapphire = ("Sapphire" in lbl) or bool(rewards.get("sapphire_key"))
                if self.target_heart:
                    if not is_sapphire:
                        # 炎エリート撃破後の緑鍵は必ず回収（レリックと競合しない）
                        scored.append(MacroCandidate(a.index, lbl, 330.0, "炎エリートの緑鍵を回収"))
                    elif act >= 3:
                        scored.append(MacroCandidate(a.index, lbl, 320.0, "Act3宝箱で青鍵を確実に回収"))
                    else:
                        # Act 1〜2 の宝箱青鍵はレリックと排他のため、低価値レリック時のみ優先
                        relic_names = [str(r) for r in rewards.get("relics", [])]
                        if relic_names and all(rn in LOW_VALUE_CHEST_RELICS for rn in relic_names):
                            scored.append(MacroCandidate(a.index, lbl, 295.0, f"低価値レリック({relic_names[0]})を青鍵に変換"))
                        else:
                            scored.append(MacroCandidate(a.index, lbl, 120.0, "序盤は戦力レリック優先・青鍵はAct3へ温存"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, -10.0, "通常クリア目標のため鍵不要"))
            elif lbl.startswith("Take Relic:"):
                # 心臓狙い＋Act 3＋青鍵未所持なら、宝箱の青鍵を優先する選択肢を評価
                rewards = state.get("rewards", {})
                if self.target_heart and rewards.get("sapphire_key") and not keys.get("blue") and act >= 3:
                    scored.append(MacroCandidate(a.index, lbl, 180.0, "Act3青鍵優先のためレリック評価を抑制"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, 290.0, "レリックを回収"))
            elif lbl.startswith("Take Potion:"):
                if not potions_full:
                    scored.append(MacroCandidate(a.index, lbl, 250.0, "ポーション枠に空きあり"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, -20.0, "ポーション枠が満杯"))
            elif lbl.startswith("Open Card Reward"):
                scored.append(MacroCandidate(a.index, lbl, 220.0, "カード報酬を開いて候補を確認"))
            elif lbl.startswith("Pick Card:"):
                raw_name = lbl.replace("Pick Card:", "").strip().split(" (", 1)[0].strip()
                upgraded = raw_name.endswith("+")
                card_score, reason = score_card_for_deck(raw_name, upgraded, state)
                scored.append(MacroCandidate(a.index, lbl, card_score, f"カード評価 {card_score:.1f} ({reason})"))
            elif lbl.startswith("Proceed"):
                scored.append(MacroCandidate(a.index, lbl, skip_threshold, f"スキップ基準 {skip_threshold:.0f}"))
            else:
                scored.append(MacroCandidate(a.index, lbl, 0.0, "その他報酬"))

        return self._finalize(scored)

    def _decide_map(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        mp = state.get("map")
        if not mp:
            cands = [MacroCandidate(a.index, a.label, 0.0, "ボスへ進行") for a in actions]
            return self._finalize(cands)

        rows = mp["rows"]
        cur_y = int(mp["cur_y"])
        hp = int(state.get("cur_hp", 1))
        max_hp = max(1, int(state.get("max_hp", 1)))
        hp_ratio = hp / max_hp
        gold = int(state.get("gold", 0))
        act = int(state.get("act", 1))
        keys = state.get("keys", {})
        need_green_key = self.target_heart and (not keys.get("green", False))

        # 初期補助輪: 序盤エリート前の最低限の戦力・ポーション有無（自滅突撃のみ防止）
        deck = state.get("deck", [])
        added_attacks = sum(1 for c in deck if _clean_card_name(c["name"]) in FRONTLOAD_ATTACKS)
        potions_cnt = len(state.get("potions", []))

        # 部屋ごとの基礎価値（HP・所持金・Act・最低戦力に応じて動的調整）
        def room_value(room: str, is_burning: bool, y: int) -> float:
            if room == "ELITE":
                if is_burning and need_green_key:
                    # Act 3 なら炎エリート必須。Act 1 での無条件特攻は自滅原因のため禁止し、Act 2 後半で余裕がある時のみ許可
                    if act == 3:
                        return 250.0
                    if act == 2 and y >= 7 and hp_ratio >= 0.75 and potions_cnt >= 1:
                        return 36.0
                    return -45.0
                # エリート直前（あと1〜2マス）まで来た時点で攻撃未補強かつポーション無しなら緊急回避（Floor 0時点では将来の成長余地を残す）
                steps_ahead = y - cur_y
                if act == 1 and steps_ahead <= 2 and added_attacks < 2 and potions_cnt == 0:
                    return -25.0
                if hp_ratio >= 0.68 and (steps_ahead > 2 or added_attacks >= 2 or potions_cnt >= 1 or act >= 2):
                    return 26.0 if act == 1 else 22.0
                if hp_ratio >= 0.55 and potions_cnt >= 2:
                    return 12.0
                return -35.0
            if room == "REST":
                return 34.0 if hp_ratio < 0.65 else 20.0
            if room == "SHOP":
                return 26.0 if gold >= 180 else 10.0
            if room == "TREASURE":
                return 24.0
            if room == "EVENT":
                return 14.0 if act >= 2 else 11.0
            if room == "MONSTER":
                return 15.0 if (act == 1 and y <= 4) else 10.0
            return 0.0

        # マップ上に存在する最大 y（通常 Act 1-3 は 14、Act 4 は 2）をゴールとして DP
        max_y = 0
        for y in range(15):
            if any(rows[y][x]["room"] != "NONE" for x in range(7)):
                max_y = y

        # 下から上へ DP で各ノードからボスまでの最大ルート価値を計算
        dp = [[0.0 for _ in range(7)] for _ in range(15)]
        for y in range(max_y, -1, -1):
            for x in range(7):
                node = rows[y][x]
                val = room_value(node["room"], bool(node["is_burning"]), y)
                if y == max_y:
                    dp[y][x] = val
                else:
                    edges = node["edges"]
                    if edges:
                        best_next = max(dp[y + 1][nx] for nx in edges)
                        dp[y][x] = val + 0.92 * best_next
                    else:
                        dp[y][x] = -999.0

        scored: list[MacroCandidate] = []
        next_y = cur_y + 1
        for a in actions:
            if cur_y >= max_y or next_y > max_y:
                scored.append(MacroCandidate(a.index, a.label, 100.0, "Actボスへ進行"))
                continue
            # GameAction の下位 8bit が nextX
            next_x = int(a.bits & 0xFF)
            node = rows[next_y][next_x]
            val = dp[next_y][next_x]
            burn_tag = "・炎エリート経路" if node["is_burning"] else ""
            reason = f"DP先読みルート価値={val:.1f} (次:{node['room']}{burn_tag}, HP={hp}/{max_hp})"
            scored.append(MacroCandidate(a.index, a.label, val, reason))

        return self._finalize(scored)

    def _decide_rest(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        hp = int(state.get("cur_hp", 1))
        max_hp = max(1, int(state.get("max_hp", 1)))
        hp_ratio = hp / max_hp
        floor_num = int(state.get("floor_num", 0))
        act = int(state.get("act", 1))
        asc = int(state.get("ascension", 0))
        keys = state.get("keys", {})

        is_pre_boss = (floor_num in (15, 32, 49))
        heal_threshold = 0.68 if is_pre_boss else (0.56 if asc >= 15 else 0.48)

        scored: list[MacroCandidate] = []
        for a in actions:
            lbl = a.label
            if lbl.startswith("Recall"):
                if self.target_heart and not keys.get("red", False):
                    # Act 3 ボス前焚き火なら必須、それ以外は余裕があれば
                    if act >= 3 and floor_num >= 48:
                        scored.append(MacroCandidate(a.index, lbl, 500.0, "Act3最終焚き火で赤鍵を必須回収"))
                    elif act >= 3 and hp_ratio >= 0.72:
                        scored.append(MacroCandidate(a.index, lbl, 120.0, "HP余裕あり・赤鍵回収"))
                    else:
                        scored.append(MacroCandidate(a.index, lbl, 10.0, "赤鍵は後半の焚き火に温存"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, -50.0, "赤鍵不要"))
            elif lbl.startswith("Rest"):
                if hp_ratio < heal_threshold:
                    score = 150.0 + (heal_threshold - hp_ratio) * 200.0
                    scored.append(MacroCandidate(a.index, lbl, score, f"HP低下({hp}/{max_hp})のため回復優先"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, 40.0, f"HP十分({hp}/{max_hp})"))
            elif lbl.startswith("Smith"):
                score = 110.0 if hp_ratio >= heal_threshold else 60.0
                scored.append(MacroCandidate(a.index, lbl, score, "主力カードを強化して戦力底上げ"))
            elif lbl.startswith("Lift"):
                scored.append(MacroCandidate(a.index, lbl, 105.0, "筋力+1で永続強化"))
            elif lbl.startswith("Dig"):
                scored.append(MacroCandidate(a.index, lbl, 95.0, "レリック発掘"))
            elif lbl.startswith("Toke"):
                scored.append(MacroCandidate(a.index, lbl, 85.0, "不要カード削除"))
            else:
                scored.append(MacroCandidate(a.index, lbl, 0.0, "進行"))

        return self._finalize(scored)

    def _decide_boss_relic(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        deck = state.get("deck", [])
        high_cost_cnt = sum(
            1 for c in deck
            if _clean_card_name(c["name"]) in {
                "Bash", "Bludgeon", "Carnage", "Demon Form", "Barricade",
                "Corruption", "Impervious", "Immolate", "Uppercut", "Flame Barrier",
                "Fiend Fire", "Shockwave", "Heavy Blade", "Clothesline",
            }
        )

        scored: list[MacroCandidate] = []
        for a in actions:
            lbl = a.label
            if lbl.startswith("Skip"):
                scored.append(MacroCandidate(a.index, lbl, 45.0, "デメリット回避のスキップ基準"))
                continue
            rname = lbl.replace("Boss Relic:", "").strip().split(" (", 1)[0].strip()
            score = BOSS_RELIC_SCORE.get(rname, 65.0)
            reason = f"ボスレリック評価 {score:.0f}"
            if rname == "Snecko Eye" and high_cost_cnt >= 3:
                score += 12.0
                reason = f"高コストカード{high_cost_cnt}枚でSnecko好相性"
            elif rname == "Coffee Dripper" and int(state.get("cur_hp", 50)) < 35:
                score -= 15.0
                reason = "低HP時のCoffee Dripperリスク減点"
            scored.append(MacroCandidate(a.index, lbl, score, reason))

        return self._finalize(scored)

    def _decide_shop(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        deck = state.get("deck", [])
        curse_cnt = sum(1 for c in deck if int(c.get("type", -1)) == 3)
        strike_cnt = sum(1 for c in deck if _clean_card_name(c["name"]) == "Strike")
        shop = state.get("shop", {})
        remove_cost = int(shop.get("remove_cost", 75))

        scored: list[MacroCandidate] = []
        for a in actions:
            lbl = a.label
            if lbl.startswith("Enter Shop"):
                scored.append(MacroCandidate(a.index, lbl, 95.0, "ショップに入って品揃えを確認"))
            elif lbl.startswith("Leave Shop") or lbl.startswith("Proceed"):
                scored.append(MacroCandidate(a.index, lbl, 70.0, "無理に買わずゴールド温存"))
            elif lbl.startswith("Remove Card"):
                if curse_cnt > 0:
                    scored.append(MacroCandidate(a.index, lbl, 115.0, "呪い削除は最優先"))
                elif strike_cnt >= 3 and remove_cost <= 100:
                    scored.append(MacroCandidate(a.index, lbl, 88.0, f"Strike削除でデッキ圧縮 ({remove_cost}g)"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, 60.0, "削除コストに対して温存寄り"))
            elif lbl.startswith("Buy Card:"):
                # "Buy Card: Shrug It Off (54g)" または "Buy Card: Shrug It Off [受け流し] (54g)" からカード名を抽出
                body = lbl.replace("Buy Card:", "").strip()
                card_part = body.rsplit("(", 1)[0].split("[", 1)[0].strip()
                upgraded = card_part.endswith("+")
                cscore, reason = score_card_for_deck(card_part, upgraded, state)
                # ショップ購入は強カードのみ（基準76以上）
                scored.append(MacroCandidate(a.index, lbl, cscore - 4.0, f"購入検討 ({reason})"))
            elif lbl.startswith("Buy Relic:"):
                scored.append(MacroCandidate(a.index, lbl, 80.0, "ショップレリックで永続強化"))
            elif lbl.startswith("Buy Potion:"):
                potions = state.get("potions", [])
                cap = int(state.get("potion_capacity", 3))
                if len(potions) < cap and int(state.get("act", 1)) >= 2:
                    scored.append(MacroCandidate(a.index, lbl, 73.0, "エリート/ボス対策のポーション補充"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, 45.0, "ポーション購入は保留"))
            else:
                scored.append(MacroCandidate(a.index, lbl, 0.0, "その他"))

        return self._finalize(scored)

    def _decide_card_select(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        cs = state.get("card_select", {})
        stype = cs.get("select_type", "")
        cards = cs.get("cards", [])

        scored: list[MacroCandidate] = []
        for a in actions:
            lbl = a.label
            if lbl == "Confirm" or lbl.startswith("Confirm"):
                scored.append(MacroCandidate(a.index, lbl, 300.0, "カード選択を確定 (CONFIRM)"))
                continue
            if lbl == "Cancel" or lbl.startswith("Proceed") or lbl.startswith("Leave"):
                scored.append(MacroCandidate(a.index, lbl, -50.0, "キャンセル回避"))
                continue

            idx = int(a.bits & 0xFF)
            if idx < len(cards):
                if cards[idx].get("already_selected", False):
                    # 複数枚選択画面（アストロラーベ・空の檻等）で選択済みカードを再度選んで解除する無限ループを防止
                    scored.append(MacroCandidate(a.index, lbl, -200.0, "選択済みカード（トグル解除を回避）"))
                    continue
                cname = cards[idx]["name"]
                upgraded = bool(cards[idx]["upgraded"])
            else:
                raw = lbl.replace("Select Card:", "").strip().split(" (", 1)[0].strip()
                cname = raw
                upgraded = raw.endswith("+")
            base_name = _clean_card_name(cname)

            if stype == "COMBAT_PICK":
                # 戦闘中の GRID（Headbutt / Exhume / Liquid Memories 等）は戦闘価値の高いカードを選ぶ
                if base_name in {"Ascender's Bane", "Clumsy", "Decay", "Doubt", "Injury", "Normality", "Pain", "Parasite", "Regret", "Shame", "Writhe", "Wound", "Dazed", "Burn", "Slimed", "Void"}:
                    val = -50.0
                    reason = "COMBAT_PICK: 呪い・状態異常を回避"
                elif base_name in ("Strike", "Defend"):
                    val = 25.0 + (8.0 if upgraded else 0.0)
                    reason = f"COMBAT_PICK: 初期カード ({base_name})"
                else:
                    val = CARD_BASE_SCORE.get(base_name, 60.0) + (12.0 if upgraded else 0.0)
                    reason = f"COMBAT_PICK: 戦闘価値 {val:.0f}"
                scored.append(MacroCandidate(a.index, lbl, val, reason))
            elif stype in ("UPGRADE", "DUPLICATE", "BOTTLE", "OBTAIN"):
                prio = UPGRADE_PRIORITY.get(base_name, CARD_BASE_SCORE.get(base_name, 50.0))
                if stype == "DUPLICATE" and upgraded:
                    prio += 12.0
                scored.append(MacroCandidate(a.index, lbl, prio, f"{stype}: 優先度 {prio:.0f}"))
            else:
                # REMOVE / TRANSFORM / BONFIRE_SPIRITS は弱いカードを優先選択
                if base_name in {"Ascender's Bane", "Clumsy", "Decay", "Doubt", "Injury", "Normality", "Pain", "Parasite", "Regret", "Shame", "Writhe"}:
                    val = 200.0
                    reason = f"{stype}: 呪いを最優先排除"
                elif base_name == "Strike":
                    val = 140.0 - (15.0 if upgraded else 0.0)
                    reason = f"{stype}: 初期Strikeを削除/変化"
                elif base_name == "Defend":
                    val = 110.0 - (15.0 if upgraded else 0.0)
                    reason = f"{stype}: 初期Defendを削除/変化"
                else:
                    val = 100.0 - CARD_BASE_SCORE.get(base_name, 50.0)
                    reason = f"{stype}: 低優先カードを処理"
                scored.append(MacroCandidate(a.index, lbl, val, reason))

        return self._finalize(scored)

    def _decide_treasure(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        scored = [
            MacroCandidate(a.index, a.label, 100.0 if "Open" in a.label else 0.0, "宝箱を開封")
            for a in actions
        ]
        return self._finalize(scored)

    def _decide_event(self, state: dict[str, Any], actions: list[LegalAction]) -> MacroDecision:
        # Floor 0 (ネオー) や通常イベントは安全かつメリットを取りやすい先頭〜中盤選択肢を評価
        floor_num = int(state.get("floor_num", 0))
        hp = int(state.get("cur_hp", 1))
        max_hp = max(1, int(state.get("max_hp", 1)))
        hp_ratio = hp / max_hp

        scored: list[MacroCandidate] = []
        for i, a in enumerate(actions):
            if floor_num == 0:
                # ネオーボーナス：基本的にデメリットなしの 0/1 番目を安定優先
                score = 80.0 - i * 5.0
                reason = "ネオーボーナス安定選択"
            else:
                # HP が低い時は末尾の「立ち去る/安全択」寄りをやや優遇
                if hp_ratio < 0.45 and i == len(actions) - 1:
                    score = 75.0
                    reason = "低HPのため安全寄りのイベント選択肢"
                else:
                    score = 70.0 - i * 3.0
                    reason = "イベント標準選択"
            scored.append(MacroCandidate(a.index, a.label, score, reason))

        return self._finalize(scored)
