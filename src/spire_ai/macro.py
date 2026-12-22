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
        act = int(state.get("act", 1))
        gold = int(state.get("gold", 0))
        unremovable_curses = {"Ascender's Bane", "Curse of the Bell", "Necronomicurse"}
        curse_set = {
            "Clumsy", "Decay", "Doubt", "Injury", "Normality",
            "Pain", "Parasite", "Pride", "Regret", "Shame", "Writhe",
        }
        # Ascender's Bane 等の削除不能呪いを誤カウントしない（A10+で毎回削除暴走するバグの防止）
        removable_curse_cnt = sum(
            1 for c in deck
            if _clean_card_name(str(c.get("name", ""))) not in unremovable_curses
            and (_clean_card_name(str(c.get("name", ""))) in curse_set or int(c.get("type", -1)) == 3)
        )
        strike_cnt = sum(1 for c in deck if _clean_card_name(c["name"]) == "Strike")
        shop = state.get("shop", {})
        remove_cost = int(shop.get("remove_cost", 75))
        potions = state.get("potions", [])
        cap = int(state.get("potion_capacity", 3))
        is_final_shop = (act >= 4)

        scored: list[MacroCandidate] = []
        for a in actions:
            lbl = a.label
            if lbl.startswith("Enter Shop"):
                scored.append(MacroCandidate(a.index, lbl, 95.0, "ショップに入って品揃えを確認"))
            elif lbl.startswith("Leave Shop") or lbl.startswith("Proceed"):
                # Act 4 最終ショップではゴールドを残しても無価値なため退店基準を引き下げて戦力へ使い切る
                leave_sc = 50.0 if is_final_shop else 70.0
                rsn = "最終ショップ購入完了" if is_final_shop else "無理に買わずゴールド温存"
                scored.append(MacroCandidate(a.index, lbl, leave_sc, rsn))
            elif lbl.startswith("Remove Card"):
                if removable_curse_cnt > 0:
                    scored.append(MacroCandidate(a.index, lbl, 115.0, "削除可能な呪い除去を最優先"))
                elif is_final_shop and len(potions) < cap and gold - remove_cost < 80:
                    # Act 4 最終ショップではポーション枠が空いているならカード1枚削除より切り札ポーション補充を優先
                    scored.append(MacroCandidate(a.index, lbl, 58.0, "最終ショップはポーション・戦力補充を優先"))
                elif strike_cnt >= 3 and remove_cost <= 100:
                    scored.append(MacroCandidate(a.index, lbl, 88.0, f"Strike削除でデッキ圧縮 ({remove_cost}g)"))
                elif strike_cnt >= 1 and is_final_shop:
                    scored.append(MacroCandidate(a.index, lbl, 68.0, f"最終ショップ残金でStrike削除 ({remove_cost}g)"))
                else:
                    scored.append(MacroCandidate(a.index, lbl, 60.0, "削除コストに対して温存寄り"))
            elif lbl.startswith("Buy Card:"):
                body = lbl.replace("Buy Card:", "").strip()
                card_part = body.rsplit("(", 1)[0].split("[", 1)[0].strip()
                upgraded = card_part.endswith("+")
                cscore, reason = score_card_for_deck(card_part, upgraded, state)
                disc = 0.0 if is_final_shop else 4.0
                scored.append(MacroCandidate(a.index, lbl, cscore - disc, f"購入検討 ({reason})"))
            elif lbl.startswith("Buy Relic:"):
                r_sc = 92.0 if is_final_shop else 80.0
                scored.append(MacroCandidate(a.index, lbl, r_sc, "ショップレリックで永続強化"))
            elif lbl.startswith("Buy Potion:"):
                if len(potions) < cap:
                    if is_final_shop:
                        low_p = lbl.lower()
                        is_top_pot = any(
                            k in low_p
                            for k in (
                                "fairy", "ghost", "cultist", "strength", "dexterity", "ancient",
                                "gambler", "swift", "power", "fire", "explosive", "block",
                                "fear", "weak", "duplication", "memories", "heart of iron",
                                "妖精", "幽霊", "狂信者", "筋力", "敏捷", "古代", "ギャンブラー", "迅速", "火炎", "ブロック",
                            )
                        )
                        p_sc = 96.0 if is_top_pot else 86.0
                        scored.append(MacroCandidate(a.index, lbl, p_sc, "Act4最終決戦用にポーション枠を満タン補充"))
                    elif act >= 2:
                        scored.append(MacroCandidate(a.index, lbl, 73.0, "エリート/ボス対策のポーション補充"))
                    else:
                        scored.append(MacroCandidate(a.index, lbl, 45.0, "ポーション購入は保留"))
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
        """ネオー（Floor 0）および全 `?` イベントの構造化デルタに基づく汎用経済・リスク評価。

        個別イベント名のハードコード分岐ではなく、各選択肢の確定・期待デルタ（HP/MaxHP/Gold/呪い/
        削除/強化/レリック/報酬/戦闘リスク/ボス直行/反復自傷）を統一指標でスコアリングし、
        NN Afterstate 評価と協調させる。
        """
        act = max(1, int(state.get("act", 1)))
        floor_num = int(state.get("floor_num", 0))
        hp = int(state.get("cur_hp", 1))
        max_hp = max(1, int(state.get("max_hp", 1)))
        gold = int(state.get("gold", 0))
        hp_ratio = hp / max_hp
        deck: list[dict[str, Any]] = state.get("deck", [])
        relics: list[dict[str, Any]] = state.get("relics", [])
        potions: list[dict[str, Any]] = state.get("potions", [])
        potion_cap = max(1, int(state.get("potion_capacity", 3)))
        keys = state.get("keys", {})

        # Omamori 残りチャージ数・主要レリック所持確認
        omamori_charges = 0
        has_sozu = False
        has_ectoplasm = False
        has_periapt = False
        for r in relics:
            rn = str(r.get("name", "")).lower().replace("'", "")
            cn = str(r.get("canonical_name", "")).lower().replace("'", "")
            if "omamori" in rn or "omamori" in cn or "お守り" in rn:
                omamori_charges = max(omamori_charges, int(r.get("data", 0)))
            if "sozu" in rn or "sozu" in cn or "ししおどし" in rn:
                has_sozu = True
            if "ectoplasm" in rn or "ectoplasm" in cn or "エクトプラズム" in rn:
                has_ectoplasm = True
            if "darkstone periapt" in rn or "darkstone" in cn:
                has_periapt = True

        curses_set = {
            "Ascender's Bane", "Clumsy", "Curse of the Bell", "Decay", "Doubt",
            "Injury", "Necronomicurse", "Normality", "Pain", "Parasite",
            "Pride", "Regret", "Shame", "Writhe",
        }
        unremovable_curses = {"Ascender's Bane", "Curse of the Bell", "Necronomicurse"}

        removable_curse_count = sum(
            1 for c in deck
            if str(c.get("name", "")) not in unremovable_curses
            and (str(c.get("name", "")) in curses_set or int(c.get("type", 0)) == 3)
        )
        unupgraded_strikes = sum(
            1 for c in deck
            if _clean_card_name(str(c.get("name", ""))) == "Strike" and not c.get("upgraded", False)
        )
        unupgraded_defends = sum(
            1 for c in deck
            if _clean_card_name(str(c.get("name", ""))) == "Defend" and not c.get("upgraded", False)
        )
        total_strikes = sum(1 for c in deck if _clean_card_name(str(c.get("name", ""))) == "Strike")

        best_upgrade_gain = 0.0
        best_dup_score = 0.0
        for c in deck:
            cname = _clean_card_name(str(c.get("name", "")))
            if cname in curses_set or int(c.get("type", 0)) in (3, 4):
                continue
            csc = float(CARD_BASE_SCORE.get(cname, 50.0)) + (8.0 if c.get("upgraded", False) else 0.0)
            best_dup_score = max(best_dup_score, csc)
            if not c.get("upgraded", False):
                up_p = float(UPGRADE_PRIORITY.get(cname, CARD_BASE_SCORE.get(cname, 45.0)))
                best_upgrade_gain = max(best_upgrade_gain, up_p)

        # C++ 構造化 options のインデックスマップ（無ければ実機テキストパーサーへフォールバック）
        ev_info = state.get("event", {}) if isinstance(state.get("event"), dict) else {}
        ev_key = str(ev_info.get("event_key") or state.get("event_id") or "")
        opt_by_action: dict[int, dict[str, Any]] = {}
        opt_by_optidx: dict[int, dict[str, Any]] = {}
        for opt in ev_info.get("options") or []:
            if isinstance(opt, dict):
                if "action_index" in opt:
                    opt_by_action[int(opt["action_index"])] = opt
                if "option_idx" in opt:
                    opt_by_optidx[int(opt["option_idx"])] = opt

        parse_fn = None
        if not opt_by_action and not opt_by_optidx:
            from spire_ai.afterstate import parse_real_event_option_spec
            parse_fn = parse_real_event_option_spec

        hp_unit = 1.05 + 1.85 * (1.0 - hp_ratio)
        scored: list[MacroCandidate] = []

        for a in actions:
            idx1 = int(a.bits & 0xFF)
            opt = opt_by_action.get(a.index) or opt_by_optidx.get(idx1)
            if opt is None and parse_fn is not None:
                raw_txt = a.label.split(":", 1)[1].strip() if ":" in a.label else a.label
                opt = parse_fn(state, idx1, raw_txt)

            if opt is None:
                fallback_sc = 50.0 - a.index * 2.0
                scored.append(MacroCandidate(a.index, a.label, fallback_sc, "イベント標準選択"))
                continue

            score = 50.0  # 基準点: 何も起きない Leave = 50.0
            notes: list[str] = []

            hp_delta = int(opt.get("hp_delta", 0))
            max_hp_delta = int(opt.get("max_hp_delta", 0))
            gold_delta = int(opt.get("gold_delta", 0))
            new_max_hp = max(1, max_hp + max_hp_delta)
            new_hp = min(new_max_hp, hp + hp_delta)

            # 1. 致死・反復イベントの過剰自傷ガード
            if new_hp <= 0:
                scored.append(MacroCandidate(a.index, a.label, -500.0, "致死HPコストを回避"))
                continue

            is_repeatable = bool(opt.get("is_repeatable", False))
            if is_repeatable and hp_delta < 0:
                # Knowing Skull 等は退出時にも -6 HP 必要なため、安全マージンを割る連打を禁止
                leave_reserve = 6 if "skull" in ev_key.lower() else 0
                safe_floor_hp = max(28, int(max_hp * 0.46))
                if new_hp - leave_reserve < safe_floor_hp or abs(hp_delta) >= 9:
                    scored.append(MacroCandidate(a.index, a.label, 22.0, "反復自傷の安全上限に到達（退出優先）"))
                    continue

            # 2. ボス直行ポータルの鍵未回収・未育成ガード
            if bool(opt.get("is_portal_to_boss", False)):
                all_keys = bool(keys.get("red") and keys.get("green") and keys.get("blue"))
                if self.target_heart and not all_keys:
                    scored.append(MacroCandidate(a.index, a.label, -200.0, "鍵未回収のためボス直行ワープを回避"))
                    continue
                if floor_num < 44 or hp_ratio >= 0.45:
                    scored.append(MacroCandidate(a.index, a.label, 30.0, "残フロアでの育成・報酬回収を優先"))
                    continue

            # 3. HP / MaxHP / Gold の経済価値（Act 1 エリート前の連続自傷リスクを適切に反映）
            if hp_delta != 0:
                act1_self_dmg_mult = 1.25 if (act == 1 and floor_num <= 12 and hp_delta < 0) else 1.0
                score += hp_delta * hp_unit * act1_self_dmg_mult
                if hp_delta < 0 and new_hp < 26:
                    score -= (26 - new_hp) * 1.65
                notes.append(f"HP{hp_delta:+d}")

            if max_hp_delta != 0:
                m_weight = 1.30 if act <= 2 else 0.95
                # HP と二重計上になりすぎないよう純粋上限価値を加算
                pure_max_gain = max_hp_delta - (hp_delta if hp_delta > 0 and max_hp_delta > 0 else 0)
                score += max_hp_delta * 0.65 + pure_max_gain * m_weight * 0.5
                notes.append(f"MaxHP{max_hp_delta:+d}")

            if gold_delta != 0:
                eff_gold = 0 if (gold_delta > 0 and has_ectoplasm) else gold_delta
                g_unit = 0.18 if eff_gold > 0 else (0.20 if gold + eff_gold < 80 else 0.17)
                score += eff_gold * g_unit
                notes.append(f"Gold{eff_gold:+d}")

            # 4. カード削除・強化・全初期カード強化・複製・変化
            if bool(opt.get("remove_all_curses", False)):
                if removable_curse_count > 0:
                    score += removable_curse_count * 30.0
                    notes.append(f"全呪い除去({removable_curse_count}枚)")
                else:
                    score -= 1.0

            rm_count = int(opt.get("remove_count", 0))
            if rm_count > 0:
                if removable_curse_count > 0:
                    rm_val = 28.0 + (rm_count - 1) * 15.0
                elif unupgraded_strikes > 0:
                    rm_val = 15.5 * rm_count
                else:
                    rm_val = 11.5 * rm_count
                score += rm_val
                notes.append(f"削除x{rm_count}")

            rm_deck_idx = int(opt.get("remove_deck_idx", -1))
            if 0 <= rm_deck_idx < len(deck):
                lost_c = deck[rm_deck_idx]
                lost_name = _clean_card_name(str(lost_c.get("name", "")))
                if lost_name in curses_set:
                    score += 24.0
                elif lost_name in ("Strike", "Defend"):
                    score -= 5.0 if lost_c.get("upgraded", False) else 1.5
                else:
                    lost_sc = float(CARD_BASE_SCORE.get(lost_name, 58.0)) + (10.0 if lost_c.get("upgraded", False) else 0.0)
                    score -= max(6.0, (lost_sc - 42.0) * 0.85)
                notes.append(f"喪失:{lost_name}")

            if bool(opt.get("upgrade_all_starters", False)):
                starter_cnt = unupgraded_strikes + unupgraded_defends
                score += starter_cnt * 5.6
                notes.append(f"初期札全強化({starter_cnt}枚)")

            if bool(opt.get("upgrade_all_cards", False)):
                unup_cnt = sum(
                    1 for c in deck
                    if not c.get("upgraded", False)
                    and _clean_card_name(str(c.get("name", ""))) not in curses_set
                    and int(c.get("type", 0)) not in (3, 4)
                )
                score += min(42.0, unup_cnt * 3.2)
                notes.append(f"全札強化({unup_cnt}枚)")

            up_count = int(opt.get("upgrade_count", 0))
            if up_count > 0:
                is_rand_up = bool(opt.get("upgrade_random", False))
                per_up = 9.5 if is_rand_up else max(11.0, (best_upgrade_gain - 45.0) * 0.34)
                score += per_up * up_count
                notes.append(f"{'ランダム' if is_rand_up else ''}強化x{up_count}")

            dup_count = int(opt.get("duplicate_count", 0))
            if dup_count > 0:
                if best_dup_score >= 76.0:
                    score += (best_dup_score - 60.0) * 0.85 * dup_count
                    notes.append("主力カード複製")
                else:
                    score -= 3.0

            tr_count = int(opt.get("transform_count", 0))
            if tr_count > 0:
                fodder = removable_curse_count + unupgraded_strikes + unupgraded_defends
                per_tr = 12.5 if fodder >= tr_count else 6.0
                score += per_tr * tr_count
                notes.append(f"変化x{tr_count}")

            # 5. 確定カード・呪い獲得
            rem_omamori = omamori_charges
            add_cards = opt.get("add_cards") or []
            if bool(opt.get("remove_all_strikes", False)) and any(str(c.get("name", "")) == "Bite" for c in add_cards):
                # Vampires: 残っている未強化 Strike が多い・低HPほどプラス、Strike削除済みデッキでは肥大回避
                bite_net = total_strikes * 4.8 - 10.0 + (1.0 - hp_ratio) * 10.0
                score += bite_net
                notes.append(f"Vampires(Strike{total_strikes}→Bite5)")
            else:
                for c in add_cards:
                    cname = _clean_card_name(str(c.get("name", "")))
                    is_curse = cname in curses_set or int(c.get("type", 0)) == 3
                    if is_curse:
                        if rem_omamori > 0:
                            rem_omamori -= 1
                            notes.append(f"Omamoriで{cname}無効!")
                        else:
                            if cname == "Normality":
                                c_pen = 55.0
                            elif cname in ("Pain", "Regret", "Writhe", "Doubt"):
                                c_pen = 34.0
                            else:
                                c_pen = 27.0
                            if has_periapt:
                                c_pen -= 7.0
                            score -= c_pen
                            notes.append(f"呪い:{cname}")
                    elif cname == "Apparition":
                        score += 15.5
                    elif cname == "Ritual Dagger":
                        score += 18.0 if act <= 2 else 11.0
                    elif cname == "J.A.X.":
                        score += 6.0
                    elif cname == "Madness":
                        score += 5.5
                    else:
                        csc, _ = score_card_for_deck(cname, bool(c.get("upgraded", False)), state)
                        score += max(-8.0, (csc - 52.0) * 0.55)

            rand_curse_p = float(opt.get("random_curse_prob", 0.0))
            if rand_curse_p > 0.0:
                if rem_omamori > 0:
                    notes.append("Omamoriで呪い無効!")
                else:
                    score -= 29.0 * rand_curse_p
                    notes.append(f"呪いリスク{int(rand_curse_p * 100)}%")

            # 6. レリック獲得・喪失
            lose_rid = int(opt.get("lose_relic_id", -1))
            if lose_rid >= 0:
                lost_rname = ""
                lost_rdata = 0
                for r in relics:
                    if int(r.get("id", -2)) == lose_rid:
                        lost_rname = str(r.get("name", ""))
                        lost_rdata = int(r.get("data", 0))
                        break
                lr_low = lost_rname.lower()
                if "burning blood" in lr_low:
                    score -= 26.0
                elif "blood vial" in lr_low:
                    score -= 7.0
                elif "golden idol" in lr_low:
                    score -= 10.0
                elif ("neow" in lr_low or "omamori" in lr_low or "matryoshka" in lr_low or "maw bank" in lr_low) and lost_rdata == 0:
                    score -= 1.0  # 使い切ったレリックの交換は実質タダ
                elif any(k in lr_low for k in ("pyramid", "snecko", "collar", "dripper", "hammer", "lantern", "ashes", "egg", "bag", "horn")):
                    score -= 36.0
                else:
                    score -= 13.0

            if int(opt.get("lose_potion_slot", -1)) >= 0:
                score -= 9.5

            add_rel = opt.get("add_relic")
            if isinstance(add_rel, dict):
                ar_name = str(add_rel.get("name", "")).lower()
                if "mark of the bloom" in ar_name:
                    score -= 58.0 if (floor_num < 46 or hp_ratio < 0.80) else 32.0
                    notes.append("回復永久封印")
                elif "bloody idol" in ar_name:
                    score += 27.0
                elif "warped tongs" in ar_name:
                    score += 26.0
                elif "mutagenic" in ar_name:
                    score += 21.0
                elif "golden idol" in ar_name:
                    score += 19.0
                elif "neows lament" in ar_name or "neow's lament" in ar_name:
                    score += 17.5
                elif "red mask" in ar_name or "odd mushroom" in ar_name:
                    score += 16.5
                elif "nloth" in ar_name:
                    score += 15.5
                else:
                    score += 18.0
                notes.append(f"+{add_rel.get('name')}")

            r_prob = float(opt.get("random_relic_prob", 0.0))
            if r_prob > 0.0:
                tier = str(opt.get("random_relic_tier", "ANY")).upper()
                tier_val = {
                    "RARE": 27.5,
                    "BOOK": 28.0,
                    "BOSS": 24.0,
                    "COMMON": 19.0,
                    "ANY": 20.0,
                    "FACE": 6.0,
                }.get(tier, 19.5)
                score += r_prob * tier_val
                notes.append(f"Relic({tier} {int(r_prob * 100)}%)")

            # 7. カード報酬・ポーション報酬
            c_rew = int(opt.get("card_reward_count", 0))
            if c_rew > 0:
                deck_sat = 0.65 if len(deck) >= 32 else 1.0
                if bool(opt.get("card_reward_rare", False)):
                    per_cr = 23.0 if bool(opt.get("card_reward_colorless", False)) else 21.5
                elif bool(opt.get("card_reward_colorless", False)):
                    per_cr = 12.0
                else:
                    per_cr = 13.0
                score += c_rew * per_cr * deck_sat
                notes.append(f"カード報酬x{c_rew}")

            p_rew = int(opt.get("potion_reward_count", 0))
            if p_rew > 0 and not has_sozu:
                empty_slots = max(0, potion_cap - len(potions))
                eff_pots = min(p_rew, empty_slots) + max(0, p_rew - empty_slots) * 0.25
                score += eff_pots * 8.0
                notes.append(f"ポーションx{p_rew}")

            # 8. イベント戦闘突入の勝算・被ダメ見積もり
            if bool(opt.get("starts_combat", False)):
                risk = str(opt.get("combat_risk", "NORMAL")).upper()
                if risk == "BOSS" and act == 3:
                    # Mindbloom [I am War]: Act 3 デッキで Act 1 ボスを倒すボーナスマス
                    combat_cost = 6.5 if hp >= 30 else 32.0
                elif risk == "ELITE":
                    # Mysterious Sphere / Colosseum R2 / Dead Adventurer
                    if act == 1:
                        combat_cost = 30.0 if hp < 48 else 19.0
                    else:
                        combat_cost = 36.0 if hp_ratio < 0.62 else 18.0
                else:
                    # Masked Bandits / Mushrooms / Colosseum R1
                    combat_cost = 8.5 if (hp >= 34 or hp_ratio >= 0.45) else 28.0
                score -= combat_cost
                notes.append(f"戦闘({risk})")

            if bool(opt.get("is_leave", False)) and not notes:
                notes.append("安全に立ち去る")

            scored.append(
                MacroCandidate(
                    a.index,
                    a.label,
                    score,
                    " / ".join(notes) if notes else "イベント効果評価",
                )
            )

        return self._finalize(scored)
