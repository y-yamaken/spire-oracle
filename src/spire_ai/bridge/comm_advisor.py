"""Steam 実ゲーム（CommunicationMod）向けリアルタイム参謀エンジン。

parse_comm_message() で変換した実ゲーム状態に対し、
学習済み SpireOracleNet による勝率・到達フロア予測と、
戦術・マクロ評価を組み合わせて、候補手 Top-K の推奨と日本語根拠を返す。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import logging
import re
from typing import Any

from spire_ai import spire_core
from spire_ai.afterstate import apply_event_option_afterstate, parse_real_event_option_spec
from spire_ai.bridge.comm_parser import (
    CommAction,
    _build_encoded_card_dict,
    build_battle_snapshot,
    parse_comm_message,
    resolve_card_vocab_id,
)
from spire_ai.env import LegalAction
from spire_ai.macro import CARD_BASE_SCORE, UPGRADE_PRIORITY, MacroStrategy, score_card_for_deck
from spire_ai.nn.inference import OracleEvaluator, OraclePrediction

logger = logging.getLogger("spire_oracle.comm")


@dataclass
class AdviceCandidate:
    """参謀 UI に表示する 1 候補手。"""

    rank: int
    action_index: int
    command: str
    label: str
    score: float
    reason: str
    delta_win_pct: float | None = None
    expected_hp: float | None = None
    win_rate: float | None = None
    pv: list[str] = field(default_factory=list)


@dataclass
class OracleAdvice:
    """1 場面に対する Spire Oracle の託宣全体。"""

    mode: str  # "STEAM_COMM" or "LIVE_SIM"
    in_game: bool
    in_battle: bool
    screen_state: str
    act: int
    floor_num: int
    cur_hp: int
    max_hp: int
    gold: int
    ascension: int
    keys: dict[str, bool]
    deck_size: int
    relic_count: int
    win_prob: float | None
    expected_floor: float | None
    battle_hp_ratio: float | None
    best_command: str | None
    best_action_index: int | None
    headline: str
    candidates: list[AdviceCandidate]
    state: dict[str, Any]


class CommAdvisor:
    """CommunicationMod の実ゲーム状態に対するリアルタイム参謀エンジン。"""

    def __init__(
        self,
        evaluator: OracleEvaluator | None = None,
        target_heart: bool = True,
        use_cpp_search: bool = True,
        search_det: int = 8,
        search_lookahead: int = 1,
        nn_battle_bonus: float = 0.0,
        nn_map_scale: float = 0.45,
    ) -> None:
        self.evaluator = evaluator
        self.macro = MacroStrategy(target_heart=target_heart)
        self.use_cpp_search = use_cpp_search
        self.search_det = search_det
        self.search_lookahead = search_lookahead
        self.nn_battle_bonus: float = nn_battle_bonus
        self.nn_map_scale: float = nn_map_scale
        self.nn_battle_top_k: int = 5
        self._skipped_card_reward_floor: int | None = None
        self._skipped_card_reward_ordinals: set[tuple[int, int]] = set()
        self._last_opened_card_reward: tuple[int, int] | None = None
        self._visited_shop_floor: int | None = None
        self._search_step_counter: int = 0
        self._match_last_picked_name: str | None = None
        self._planned_combat_pick: tuple[int, int, str, bool] | None = None  # (floor, card_id, canon_name, upgraded)
        self.last_fallback_reason: str | None = None

    def advise(self, comm_msg: dict[str, Any]) -> OracleAdvice:
        """CommunicationMod JSON を受け取り、推奨手ランキングと NN 予測を返す。"""
        self.last_fallback_reason = None
        state, comm_actions = parse_comm_message(comm_msg)
        if not state.get("in_game", False):
            return OracleAdvice(
                mode="STEAM_COMM",
                in_game=False,
                in_battle=False,
                screen_state="MAIN_MENU",
                act=0,
                floor_num=0,
                cur_hp=0,
                max_hp=1,
                gold=0,
                ascension=0,
                keys={"red": False, "green": False, "blue": False},
                deck_size=0,
                relic_count=0,
                win_prob=None,
                expected_floor=None,
                battle_hp_ratio=None,
                best_command=None,
                best_action_index=None,
                headline="Slay the Spire のラン開始を待機しています...",
                candidates=[],
                state=state,
            )

        base_pred: OraclePrediction | None = (
            self.evaluator.evaluate_state(state) if self.evaluator is not None else None
        )

        if state["in_battle"]:
            candidates = self._rank_battle_actions(state, comm_actions, comm_msg)
        else:
            candidates = self._rank_macro_actions(state, comm_actions, base_pred)
            # 非戦闘（戦闘外）に遷移したら戦闘内 GRID 計画をクリア
            if str(state.get("raw_screen_type", "")).upper() != "GRID":
                self._planned_combat_pick = None

        best = candidates[0] if candidates else None
        headline = (
            f"推奨: {best.label} — {best.reason}"
            if best is not None
            else "現在実行可能なコマンドはありません"
        )

        return OracleAdvice(
            mode="STEAM_COMM",
            in_game=True,
            in_battle=bool(state["in_battle"]),
            screen_state=str(state["screen_state"]),
            act=int(state["act"]),
            floor_num=int(state["floor_num"]),
            cur_hp=int(state["cur_hp"]),
            max_hp=int(state["max_hp"]),
            gold=int(state["gold"]),
            ascension=int(state["ascension"]),
            keys=dict(state["keys"]),
            deck_size=len(state["deck"]),
            relic_count=len(state["relics"]),
            win_prob=base_pred.win_prob if base_pred else None,
            expected_floor=base_pred.expected_floor if base_pred else None,
            battle_hp_ratio=base_pred.battle_hp_ratio if base_pred else None,
            best_command=best.command if best else None,
            best_action_index=best.action_index if best else None,
            headline=headline,
            candidates=candidates,
            state=state,
        )

    def _build_macro_afterstate(
        self,
        state: dict[str, Any],
        action: CommAction,
    ) -> dict[str, Any] | None:
        """非戦闘の 1 候補行動に対する仮想 Afterstate（学習時と同一フォーマット）を構築する。"""
        raw_screen = str(state.get("raw_screen_type", "")).upper()
        meta = action.meta or {}
        lbl = action.label

        # 1. カード報酬（Pick Card / Skip）
        # 戦闘中のポーション / Discovery による一時カード選択はデッキに永続追加されないため NN Afterstate 対象外
        if raw_screen == "CARD_REWARD" or lbl.startswith("Pick Card:"):
            if state.get("is_combat_card_reward", False):
                return None
            if lbl.startswith("Pick Card:"):
                sim_s = copy.deepcopy(state)
                card_obj = meta.get("card_obj")
                if isinstance(card_obj, dict):
                    sim_s["deck"].append(dict(card_obj))
                else:
                    raw_name = lbl.replace("Pick Card:", "").split("(", 1)[0].strip()
                    clean = raw_name.rstrip("+")
                    sim_s["deck"].append(
                        {
                            "id": resolve_card_vocab_id({"name": clean}, clean),
                            "name": clean,
                            "upgraded": raw_name.endswith("+"),
                            "upgrade_count": 1 if raw_name.endswith("+") else 0,
                            "type": 0,
                            "rarity": 1,
                        }
                    )
                return sim_s
            if lbl.startswith("Proceed / Skip"):
                return state
            return None

        # 2. 鍛冶・カード削除（GRID 画面）
        if raw_screen == "GRID" and lbl.startswith("Select Card:"):
            if meta.get("already_selected", False):
                return None
            sel_type = str(meta.get("select_type") or state.get("card_select", {}).get("select_type", ""))
            card_obj = meta.get("card_obj")
            if not isinstance(card_obj, dict):
                return None
            target_id = int(card_obj.get("id", -1))
            target_name = str(card_obj.get("name", ""))
            target_upg = bool(card_obj.get("upgraded", False))

            if sel_type == "UPGRADE":
                sim_s = copy.deepcopy(state)
                for dc in sim_s["deck"]:
                    if (dc.get("id") == target_id or dc.get("name") == target_name) and not dc.get("upgraded", False):
                        dc["upgraded"] = True
                        dc["upgrade_count"] = int(dc.get("upgrade_count", 0)) + 1
                        return sim_s
                return sim_s
            if sel_type == "REMOVE":
                sim_s = copy.deepcopy(state)
                for i, dc in enumerate(sim_s["deck"]):
                    if (dc.get("id") == target_id or dc.get("name") == target_name) and bool(dc.get("upgraded", False)) == target_upg:
                        sim_s["deck"].pop(i)
                        return sim_s
                return sim_s
            return None

        # 3. 焚き火（Rest / Smith / Recall）
        if raw_screen == "REST":
            if lbl.startswith("Rest"):
                sim_s = copy.deepcopy(state)
                max_hp = max(1, int(sim_s.get("max_hp", 80)))
                heal = max(1, int(max_hp * 0.30))
                sim_s["cur_hp"] = min(max_hp, int(sim_s.get("cur_hp", 0)) + heal)
                return sim_s
            if lbl.startswith("Smith"):
                sim_s = copy.deepcopy(state)
                best_idx = -1
                best_prio = -1.0
                for i, dc in enumerate(sim_s["deck"]):
                    if dc.get("upgraded", False):
                        continue
                    cname = str(dc.get("name", ""))
                    prio = float(UPGRADE_PRIORITY.get(cname, CARD_BASE_SCORE.get(cname, 40.0)))
                    if prio > best_prio:
                        best_prio = prio
                        best_idx = i
                if best_idx >= 0:
                    sim_s["deck"][best_idx]["upgraded"] = True
                    sim_s["deck"][best_idx]["upgrade_count"] = int(sim_s["deck"][best_idx].get("upgrade_count", 0)) + 1
                return sim_s
            if lbl.startswith("Recall"):
                sim_s = copy.deepcopy(state)
                sim_s.setdefault("keys", {})["red"] = True
                return sim_s
            return None

        # 4. ボスレリック報酬
        if raw_screen == "BOSS_REWARD":
            if lbl.startswith("Boss Relic:"):
                relic_obj = meta.get("relic_obj")
                if isinstance(relic_obj, dict):
                    sim_s = copy.deepcopy(state)
                    sim_s["relics"].append(dict(relic_obj))
                    return sim_s
            if lbl.startswith("Proceed / Skip"):
                return state
            return None

        # 5. ショップ購入・削除・退店
        if raw_screen == "SHOP_SCREEN":
            shop_kind = meta.get("shop_kind")
            price = int(meta.get("price", 0))
            if shop_kind == "card" and isinstance(meta.get("card_obj"), dict):
                sim_s = copy.deepcopy(state)
                sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - price)
                sim_s["deck"].append(dict(meta["card_obj"]))
                return sim_s
            if shop_kind == "relic" and isinstance(meta.get("relic_obj"), dict):
                sim_s = copy.deepcopy(state)
                sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - price)
                sim_s["relics"].append(dict(meta["relic_obj"]))
                return sim_s
            if shop_kind == "potion" and isinstance(meta.get("potion_obj"), dict):
                cap = int(state.get("potion_capacity", 3))
                if len(state.get("potions", [])) >= cap:
                    return None
                sim_s = copy.deepcopy(state)
                sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - price)
                po = dict(meta["potion_obj"])
                po["slot"] = len(sim_s["potions"])
                sim_s["potions"].append(po)
                return sim_s
            if shop_kind == "purge":
                sim_s = copy.deepcopy(state)
                sim_s["gold"] = max(0, int(sim_s.get("gold", 0)) - price)
                curses = {"Ascender's Bane", "Clumsy", "Decay", "Doubt", "Injury", "Normality", "Pain", "Parasite", "Regret", "Shame", "Writhe"}
                rm_idx = -1
                for i, dc in enumerate(sim_s["deck"]):
                    if str(dc.get("name", "")) in curses:
                        rm_idx = i
                        break
                if rm_idx < 0:
                    for target in ("Strike", "Defend"):
                        for i, dc in enumerate(sim_s["deck"]):
                            if str(dc.get("name", "")) == target and not dc.get("upgraded", False):
                                rm_idx = i
                                break
                        if rm_idx >= 0:
                            break
                if rm_idx >= 0:
                    sim_s["deck"].pop(rm_idx)
                return sim_s
            if lbl.startswith("Leave Shop") or lbl.startswith("Proceed"):
                return state
            return None

        # 6. ネオー＆イベント画面（決定論的選択肢の Afterstate 構築）
        if raw_screen == "EVENT":
            ev_spec = meta.get("event_spec")
            if not isinstance(ev_spec, dict):
                ev_spec = parse_real_event_option_spec(
                    state,
                    int(meta.get("choice_index", action.index)),
                    str(meta.get("raw_choice", lbl)),
                )
            return apply_event_option_afterstate(state, ev_spec)

        # 7. マップ画面（nn_map_scale > 0 かつ StateEncoder v3 が有効な場合のみ決定論的 Afterstate を生成）
        if raw_screen == "MAP":
            if self.nn_map_scale <= 0.0:
                return None
            supports_map = bool(getattr(getattr(self.evaluator, "encoder", None), "supports_map_features", False))
            mp = state.get("map")
            if supports_map and isinstance(mp, dict) and "next_x" in meta and "next_y" in meta:
                nx = int(meta["next_x"])
                ny = int(meta["next_y"])
                rows = mp.get("rows", [])
                if 0 <= ny < len(rows) and 0 <= nx < len(rows[ny]):
                    sim_s = copy.deepcopy(state)
                    sim_s["map"]["cur_x"] = nx
                    sim_s["map"]["cur_y"] = ny
                    sim_s["floor_num"] = int(sim_s.get("floor_num", 0)) + 1
                    sim_s["cur_room"] = str(rows[ny][nx].get("room", meta.get("room", "MONSTER")))
                    return sim_s
            return None

        return None

    def _rank_match_and_keep(
        self,
        state: dict[str, Any],
        comm_actions: list[CommAction],
    ) -> list[AdviceCandidate] | None:
        """神経衰弱イベント（Match and Keep!）の最適ソルバー。

        未公開カード（card0..card11）を優先的にめくって情報収集し、
        強カードの既知ペアは確定獲得、呪い・不要カードは既知の別札で回避する。
        """
        if str(state.get("raw_screen_type", "")).upper() != "EVENT":
            self._match_last_picked_name = None
            return None

        event_id = str(state.get("event_id", ""))
        raw_choices = [str(a.meta.get("raw_choice", "")).strip() for a in comm_actions]
        has_card_slots = any(re.fullmatch(r"card\d+", ch.lower()) for ch in raw_choices)
        if "Match and Keep" not in event_id and not has_card_slots:
            self._match_last_picked_name = None
            return None

        # 開始前（「続行」「プレイ」）や終了（「立ち去る」）はそのまま先頭選択＋記憶リセット
        if len(comm_actions) <= 2 and not has_card_slots:
            self._match_last_picked_name = None
            return None

        curses = {
            "ascender's bane", "clumsy", "decay", "doubt", "injury",
            "normality", "pain", "parasite", "regret", "shame", "writhe", "curse of the bell",
        }

        def _is_unknown(name: str) -> bool:
            return bool(re.fullmatch(r"card\d+", name.lower()))

        def _want_card(name: str) -> tuple[bool, float]:
            low = name.lower().rstrip("+").strip()
            if low in curses:
                return False, -100.0
            sc, _ = score_card_for_deck(name.title(), name.endswith("+"), state)
            return sc >= 58.0, float(sc)

        # 既知カードの出現位置を集計
        known_positions: dict[str, list[int]] = {}
        unknown_indices: list[int] = []
        for i, ch in enumerate(raw_choices):
            if _is_unknown(ch):
                unknown_indices.append(i)
            else:
                known_positions.setdefault(ch.lower(), []).append(i)

        is_second_pick = (len(comm_actions) % 2 == 1)
        scored: list[tuple[float, CommAction, str]] = []

        if not is_second_pick:
            # --- 1枚目選択 ---
            # 既知ペアのうち欲しい強カードがあれば最優先でその1枚目を選ぶ
            best_pair_idx: dict[int, tuple[float, str]] = {}
            for cname, idxs in known_positions.items():
                if len(idxs) >= 2:
                    want, csc = _want_card(cname)
                    if want:
                        best_pair_idx[idxs[0]] = (200.0 + csc, f"神経衰弱: 既知の強カードペア ({cname}) を確定獲得へ")

            for i, a in enumerate(comm_actions):
                ch = raw_choices[i]
                if i in best_pair_idx:
                    sc, rsn = best_pair_idx[i]
                elif _is_unknown(ch):
                    sc = 120.0 - i * 0.1
                    rsn = "神経衰弱: 未公開カードをめくって情報収集"
                else:
                    want, csc = _want_card(ch)
                    sc = (40.0 + csc * 0.2) if want else 5.0
                    rsn = "神経衰弱: 既知カード（未公開を優先）"
                scored.append((sc, a, rsn))
        else:
            # --- 2枚目選択 ---
            first = (self._match_last_picked_name or "").lower()
            first_want, first_sc = _want_card(first) if first else (False, 0.0)
            for i, a in enumerate(comm_actions):
                ch = raw_choices[i]
                low = ch.lower()
                if first and low == first:
                    if first_want:
                        sc = 300.0 + first_sc
                        rsn = f"神経衰弱: ペア一致で {ch} を確定獲得！"
                    else:
                        sc = -100.0
                        rsn = f"神経衰弱: 不要/呪いカード ({ch}) のペア成立を回避"
                elif first and not first_want and not _is_unknown(ch):
                    # 1枚目が不要・呪いなら既知の別札を踏んで安全にハズす
                    sc = 180.0 - i * 0.1
                    rsn = f"神経衰弱: 既知の別札 ({ch}) で不要ペアを回避"
                elif _is_unknown(ch):
                    sc = 120.0 - i * 0.1
                    rsn = "神経衰弱: 未公開カードをめくって探索"
                else:
                    sc = 30.0 - i * 0.1
                    rsn = f"神経衰弱: 既知のハズレ札 ({ch})"
                scored.append((sc, a, rsn))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_act = scored[0][1]
        top_raw = str(top_act.meta.get("raw_choice", "")).strip()
        if not is_second_pick:
            self._match_last_picked_name = None if _is_unknown(top_raw) else top_raw
        else:
            self._match_last_picked_name = None

        return [
            AdviceCandidate(
                rank=rank,
                action_index=a.index,
                command=a.command,
                label=a.label,
                score=round(sc, 2),
                reason=rsn,
            )
            for rank, (sc, a, rsn) in enumerate(scored[:8], start=1)
        ]

    def _rank_macro_actions(
        self,
        state: dict[str, Any],
        comm_actions: list[CommAction],
        base_pred: OraclePrediction | None,
    ) -> list[AdviceCandidate]:
        if not comm_actions:
            return []

        match_cands = self._rank_match_and_keep(state, comm_actions)
        if match_cands is not None:
            return match_cands

        legal = [
            LegalAction(
                index=a.index,
                bits=int(a.meta.get("next_x", a.index)),
                is_battle=False,
                kind=a.kind,
                label=a.label,
            )
            for a in comm_actions
        ]
        heur = self.macro.decide(state, legal)
        heur_map = {c.action_index: c for c in heur.candidates}

        # 全非戦闘（カード報酬・鍛冶・削除・休憩・ボスレリック・ショップ）の Afterstate を NN でバッチ評価
        nn_deltas: dict[int, tuple[float, float]] = {}
        if self.evaluator is not None and base_pred is not None:
            after_states: list[dict[str, Any]] = []
            eval_indices: list[int] = []
            for a in comm_actions:
                sim_s = self._build_macro_afterstate(state, a)
                if sim_s is not None:
                    after_states.append(sim_s)
                    eval_indices.append(a.index)

            if after_states:
                preds = self.evaluator.evaluate_states(after_states)
                for idx, p in zip(eval_indices, preds):
                    nn_deltas[idx] = (
                        (p.win_prob - base_pred.win_prob) * 100.0,
                        p.expected_floor - base_pred.expected_floor,
                    )

        scored: list[tuple[float, CommAction, str, float | None]] = []
        floor_num = int(state.get("floor_num", -1))
        raw_screen = str(state.get("raw_screen_type", "")).upper()
        is_combat_card_reward = bool(state.get("is_combat_card_reward", False))

        # 戦闘中のポーション (Attack/Skill/Power/Colorless Potion) や Discovery 等の 3 択画面は、
        # デッキ肥大なしの 0 コスト一時カード獲得なので通常報酬のスキップ基準を適用せず最良カードを選ぶ
        if is_combat_card_reward:
            for a in comm_actions:
                if a.command == "SKIP" or a.label.startswith("Proceed / Skip"):
                    scored.append((5.0, a, "戦闘中の一時カード選択は原則獲得を優先", None))
                    continue
                cobj = a.meta.get("card_obj") if isinstance(a.meta.get("card_obj"), dict) else {}
                cname = str(cobj.get("name", ""))
                base = float(CARD_BASE_SCORE.get(cname, 55.0))
                rarity = int(cobj.get("rarity", 0))
                ctype = int(cobj.get("type", 0))
                upgraded = bool(cobj.get("upgraded", False))
                orig_cost = int(a.meta.get("card_cost", 1))
                # 0 コスト化されるため元コスト 2〜3 の重カードほど即戦力価値が高い
                cost_bonus = 14.0 if orig_cost >= 3 else (9.0 if orig_cost == 2 else 0.0)
                rarity_bonus = 10.0 if rarity == 2 else (4.0 if rarity == 1 else 0.0)
                upg_bonus = 10.0 if upgraded else 0.0
                if ctype in (3, 4):
                    sc = -50.0
                    rsn = "呪い・ステータスカードは回避"
                else:
                    sc = base + cost_bonus + rarity_bonus + upg_bonus
                    rsn = f"戦闘中一時カード獲得 (0コスト即戦力 / 基本評価 {base:.0f})"
                scored.append((sc, a, rsn, None))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [
                AdviceCandidate(
                    rank=rank,
                    action_index=a.index,
                    command=a.command,
                    label=a.label,
                    score=round(sc, 2),
                    reason=rsn,
                    delta_win_pct=dw,
                )
                for rank, (sc, a, rsn, dw) in enumerate(scored[:8], start=1)
            ]

        card_reward_ordinal = 0
        for a in comm_actions:
            hc = heur_map[a.index]
            score = hc.score
            reason = hc.reason
            delta_w: float | None = None

            # 同一フロアで当該カード報酬をすでにスキップ済みなら再度開かない（無限ループ防止・Prayer Wheel 対応）
            if a.label.startswith("Open Card Reward"):
                a.meta["card_reward_ordinal"] = card_reward_ordinal
                if (floor_num, card_reward_ordinal) in self._skipped_card_reward_ordinals:
                    score = -10.0
                    reason = "このフロアのカード報酬はすでに確認・スキップ済み"
                card_reward_ordinal += 1
            elif a.label == "Enter Shop" and self._visited_shop_floor == floor_num:
                score = -10.0
                reason = "このフロアのショップはすでに確認済み"

            if a.index in nn_deltas:
                dw, df = nn_deltas[a.index]
                delta_w = round(dw, 2)
                scale = self.nn_map_scale if raw_screen == "MAP" else 1.0
                # 高難度序盤 (p0≈0.03) のシグモイド飽和による確率差減衰をベルヌーイ分散 α=4*p0*(1-p0) で緩やかに補正 (最大4倍上限)
                p0 = float(base_pred.win_prob) if base_pred is not None else 0.5
                alpha = max(0.25, min(1.0, 4.0 * p0 * (1.0 - p0)))
                win_gain = 4.0 / alpha
                score += (dw * win_gain + df * 3.0) * scale
                reason = f"NN勝率 {dw:+.2f}% / 到達 {df:+.2f}F | {reason}"

            # 戦闘中 GRID (Headbutt / Exhume / Liquid Memories 等) で直前 C++ 先読みの計画カードを最優先反映
            if (
                raw_screen == "GRID"
                and self._planned_combat_pick is not None
                and str(a.meta.get("select_type", "")) == "COMBAT_PICK"
                and isinstance(a.meta.get("card_obj"), dict)
            ):
                p_floor, p_cid, p_name, p_upg = self._planned_combat_pick
                cobj = a.meta["card_obj"]
                if p_floor == floor_num and (
                    int(cobj.get("id", -1)) == p_cid or str(cobj.get("name", "")) == p_name
                ) and bool(cobj.get("upgraded", False)) == p_upg:
                    score += 250.0
                    reason = f"C++先読み計画通り {p_name}{'+' if p_upg else ''} を回収 | {reason}"

            scored.append((score, a, reason, delta_w))

        scored.sort(key=lambda x: x[0], reverse=True)

        # スキップ・退店・戦闘中GRID確定時の記憶を更新
        if scored:
            top_act = scored[0][1]
            if raw_screen == "COMBAT_REWARD" and top_act.label.startswith("Open Card Reward"):
                self._last_opened_card_reward = (floor_num, int(top_act.meta.get("card_reward_ordinal", 0)))
            elif raw_screen == "CARD_REWARD" and not is_combat_card_reward:
                if top_act.command == "SKIP":
                    self._skipped_card_reward_floor = floor_num
                    target_ord = (
                        self._last_opened_card_reward[1]
                        if self._last_opened_card_reward is not None and self._last_opened_card_reward[0] == floor_num
                        else 0
                    )
                    self._skipped_card_reward_ordinals.add((floor_num, target_ord))
                    self._last_opened_card_reward = None
                elif top_act.command.startswith("CHOOSE "):
                    # カードを実際に獲得した場合はその報酬項目が消えるため、同フロアのスキップ済みインデックスを整理
                    self._last_opened_card_reward = None
                    self._skipped_card_reward_ordinals = {
                        (fl, od) for (fl, od) in self._skipped_card_reward_ordinals if fl != floor_num
                    }
            elif raw_screen == "SHOP_SCREEN" and top_act.command in ("LEAVE", "CANCEL", "PROCEED"):
                self._visited_shop_floor = floor_num
            elif raw_screen == "GRID" and str(top_act.meta.get("select_type", "")) == "COMBAT_PICK":
                self._planned_combat_pick = None

        return [
            AdviceCandidate(
                rank=rank,
                action_index=a.index,
                command=a.command,
                label=a.label,
                score=round(sc, 2),
                reason=rsn,
                delta_win_pct=dw,
            )
            for rank, (sc, a, rsn, dw) in enumerate(scored[:8], start=1)
        ]

    def _rank_battle_actions(
        self,
        state: dict[str, Any],
        comm_actions: list[CommAction],
        comm_msg: dict[str, Any] | None = None,
    ) -> list[AdviceCandidate]:
        """戦闘中の行動ランキングを算出する（まず C++ 不完全情報先読み探索を試し、未対応時のみ簡易評価へフォールバック）。"""
        if not comm_actions:
            return []

        # 1. C++ 不完全情報・複数ターン先読み探索（combat_search.hpp）の実行を試みる
        if self.use_cpp_search and comm_msg is not None:
            cpp_cands = self._try_cpp_battle_search(state, comm_actions, comm_msg)
            if cpp_cands:
                return cpp_cands

        # 2. フォールバック（HAND_SELECT や未対応カード・敵の場合の簡易戦術評価）
        return self._rank_battle_fallback(state, comm_actions)

    def _try_cpp_battle_search(
        self,
        state: dict[str, Any],
        comm_actions: list[CommAction],
        comm_msg: dict[str, Any],
    ) -> list[AdviceCandidate] | None:
        snapshot = build_battle_snapshot(comm_msg)
        if snapshot is None:
            return None

        # CommunicationMod が現在許可しているコマンドへの逆引きマップ
        cmd_to_action = {a.command: a for a in comm_actions}
        is_boss = bool(snapshot.get("is_boss") or snapshot.get("is_heart"))
        is_elite = bool(snapshot.get("is_elite"))
        det = max(self.search_det, 12) if is_boss else (max(self.search_det, 8) if is_elite else self.search_det)
        lookahead = max(self.search_lookahead, 2) if (is_boss or is_elite) else self.search_lookahead
        self._search_step_counter += 1

        try:
            res = spire_core.search_battle_snapshot(
                snapshot=snapshot,
                determinizations=det,
                lookahead_turns=lookahead,
                intra_turn_beam=24,
                inter_turn_beam=4,
                max_actions_per_turn=14,
                rng_seed=(42 + self._search_step_counter * 7919) & 0xFFFFFFFFFFFFFFFF,
            )
        except Exception as exc:
            self.last_fallback_reason = str(exc)
            logger.info("C++ 戦闘探索スキップ（簡易評価へフォールバック）: %s", exc)
            return None

        matched: list[tuple[Any, CommAction]] = []
        seen_cmds: set[str] = set()

        for c in res.candidates:
            cmd: str | None = None
            if c.kind == "END_TURN":
                cmd = "END"
            elif c.kind == "CARD":
                # ターゲット付き・なしの両方を照合
                cand_t = f"PLAY {c.source_idx + 1} {c.target_idx}"
                cand_nt = f"PLAY {c.source_idx + 1}"
                if cand_t in cmd_to_action:
                    cmd = cand_t
                elif cand_nt in cmd_to_action:
                    cmd = cand_nt
            elif c.kind == "POTION":
                cand_t = f"POTION use {c.source_idx} {c.target_idx}"
                cand_nt = f"POTION use {c.source_idx}"
                if cand_t in cmd_to_action:
                    cmd = cand_t
                elif cand_nt in cmd_to_action:
                    cmd = cand_nt

            if cmd is None or cmd not in cmd_to_action or cmd in seen_cmds:
                continue
            seen_cmds.add(cmd)
            matched.append((c, cmd_to_action[cmd]))
            if len(matched) >= 8:
                break

        if not matched:
            return None

        # 上位 K 候補（1位とスコア差 120 以内の接戦手）を SpireOracleNet でバッチ再評価（Neural Reranking）
        nn_preds: dict[int, tuple[OraclePrediction, dict[str, Any]]] = {}
        if self.evaluator is not None and self.nn_battle_bonus > 0.0 and len(matched) >= 2:
            top_score = float(matched[0][0].mean_score)
            margin = max(120.0, self.nn_battle_bonus * 1.5)
            rerank_items: list[tuple[int, int]] = []  # (matched_idx, bits)
            for idx_m, (c, _) in enumerate(matched[: self.nn_battle_top_k]):
                if top_score - float(c.mean_score) <= margin:
                    rerank_items.append((idx_m, int(c.bits)))
            if len(rerank_items) >= 2 and hasattr(spire_core, "simulate_battle_snapshot_afterstates"):
                try:
                    raw_afters = spire_core.simulate_battle_snapshot_afterstates(
                        snapshot=snapshot,
                        action_bits_list=[bits for _, bits in rerank_items],
                    )
                    after_states: list[dict[str, Any]] = []
                    for aft in raw_afters:
                        sim_s = dict(state)
                        sim_s["cur_hp"] = int(aft["cur_hp"])
                        sim_s["max_hp"] = max(1, int(aft["max_hp"]))
                        sim_s["outcome"] = str(aft["outcome"])
                        sim_s["in_battle"] = (aft["outcome"] == "UNDECIDED")
                        sim_s["battle"] = dict(aft["battle"])
                        after_states.append(sim_s)
                    preds = self.evaluator.evaluate_states(after_states)
                    for (idx_m, _), p, sim_s in zip(rerank_items, preds, after_states):
                        nn_preds[idx_m] = (p, sim_s)
                except Exception as exc:
                    logger.debug("実機戦闘 NN 再ランキングをスキップ: %s", exc)

        ranked_rows: list[tuple[float, Any, CommAction, OraclePrediction | None]] = []
        for idx_m, (c, act) in enumerate(matched):
            item = nn_preds.get(idx_m)
            p: OraclePrediction | None = None
            nn_val = 0.0
            if item is not None:
                p, sim_s = item
                nn_val = p.battle_value_for_afterstate(sim_s) * self.nn_battle_bonus
            ranked_rows.append((float(c.mean_score) + nn_val, c, act, p))
        ranked_rows.sort(key=lambda row: row[0], reverse=True)

        mapped: list[AdviceCandidate] = []
        for total_sc, c, act, p in ranked_rows:
            nn_note = (
                f" | NN終了HP {p.battle_hp_ratio * 100:.0f}% / 勝率 {p.win_prob * 100:.1f}%"
                if p is not None
                else ""
            )
            reason = (
                f"[C++先読み {res.nodes_expanded:,}ノード] "
                f"期待残HP {c.expected_hp:.1f} / 期待被ダメ {c.expected_damage:.1f} / "
                f"勝率 {c.win_rate * 100:.0f}% / リーサル {c.lethal_rate * 100:.0f}%{nn_note}"
            )
            mapped.append(
                AdviceCandidate(
                    rank=len(mapped) + 1,
                    action_index=act.index,
                    command=act.command,
                    label=act.label,
                    score=round(total_sc, 2),
                    reason=reason,
                    expected_hp=round(float(c.expected_hp), 2),
                    win_rate=round(float(c.win_rate), 3),
                    pv=[str(s) for s in c.sample_pv],
                )
            )

        if mapped:
            self._capture_planned_combat_pick(state, comm_msg, mapped[0])
        return mapped if mapped else None

    def _capture_planned_combat_pick(
        self,
        state: dict[str, Any],
        comm_msg: dict[str, Any],
        best_cand: AdviceCandidate,
    ) -> None:
        """C++ 先読みの 1 位読み筋 (PV) に HEADBUTT / EXHUME / LIQUID_MEMORIES 等の
        直後カード選択が含まれる場合、その計画対象カードを記憶して実機 GRID 選択へ連携する。
        """
        self._planned_combat_pick = None
        if len(best_cand.pv) < 2:
            return
        next_pv = best_cand.pv[1]
        combat = (comm_msg.get("game_state") or {}).get("combat_state") or {}
        pile: list[dict[str, Any]] | None = None

        m_discard = re.search(r"(?:HEADBUTT|LIQUID_MEMORIES_POTION|HOLOGRAM)\s*\((\d+)\)", next_pv)
        m_exhaust = re.search(r"EXHUME\s*\((\d+)\)", next_pv)
        pick_idx: int | None = None
        if m_discard:
            pile = combat.get("discard_pile") or []
            pick_idx = int(m_discard.group(1))
        elif m_exhaust:
            pile = combat.get("exhaust_pile") or []
            pick_idx = int(m_exhaust.group(1))

        if pile is not None and pick_idx is not None and 0 <= pick_idx < len(pile):
            enc = _build_encoded_card_dict(pile[pick_idx])
            self._planned_combat_pick = (
                int(state.get("floor_num", 0)),
                int(enc["id"]),
                str(enc["name"]),
                bool(enc["upgraded"]),
            )

    def _rank_battle_fallback(
        self,
        state: dict[str, Any],
        comm_actions: list[CommAction],
    ) -> list[AdviceCandidate]:
        """フォールバック用の簡易戦闘戦術評価。"""

        battle = state["battle"]
        incoming = int(battle.get("total_incoming_damage", 0))
        block = int(battle.get("block", 0))
        unblocked = max(0, incoming - block)
        cur_hp = int(state.get("cur_hp", 1))
        max_hp = max(1, int(state.get("max_hp", 80)))
        monsters = [m for m in battle.get("monsters", []) if m["alive"]]
        has_enrage_enemy = any(m.get("enrage", 0) > 0 for m in monsters)

        scored: list[tuple[float, CommAction, str]] = []
        has_hand_select = any(a.kind == "HAND_SELECT" for a in comm_actions)
        for a in comm_actions:
            if a.kind == "HAND_SELECT":
                cname = str(a.meta.get("canonical_name", a.meta.get("card_name", "")))
                ctype = str(a.meta.get("card_type", ""))
                ethereal = bool(a.meta.get("ethereal", False))
                if ctype == "STATUS" and not ethereal:
                    scored.append((170.0, a, "状態異常（非エセリアル）を優先選択"))
                elif ctype == "CURSE" and not ethereal and cname != "Ascender's Bane":
                    scored.append((165.0, a, "呪いを優先選択"))
                elif cname == "Strike":
                    scored.append((115.0, a, "初期ストライクを処理"))
                elif cname == "Defend":
                    scored.append((95.0, a, "初期防御を処理"))
                elif ethereal or cname == "Ascender's Bane":
                    scored.append((45.0, a, "エセリアルはターン終了時自動廃棄"))
                else:
                    base_c = CARD_BASE_SCORE.get(cname, 55.0)
                    scored.append((max(10.0, 110.0 - base_c), a, f"カード重要度逆順 ({cname})"))
                continue

            if a.kind == "CONFIRM":
                if has_hand_select:
                    # 任意枚数選択（エリクサー等）では、捨てたい不要カードを選び終えた後に確定する
                    scored.append((90.0, a, "不要カードの選択完了後に確定 (CONFIRM)"))
                else:
                    scored.append((200.0, a, "手札選択を確定 (CONFIRM)"))
                continue
            if a.kind == "END_TURN":
                sc = -5.0 if unblocked > 0 else 10.0
                rsn = "残行動がなければターン終了" if unblocked == 0 else f"未軽減被ダメ {unblocked} あり"
                scored.append((sc, a, rsn))
                continue

            if a.kind == "POTION":
                potion = a.meta.get("potion", {})
                pname = potion.get("name", "Potion")
                # 致死ダメージ回避やボス戦ならポーション使用を高評価、通常戦は温存
                if unblocked >= cur_hp or battle.get("is_boss") or battle.get("is_heart"):
                    sc = 92.0
                    rsn = f"致死回避/ボス戦のため {pname} を使用推奨"
                elif cur_hp / max_hp < 0.35 and unblocked >= 10:
                    sc = 72.0
                    rsn = f"低HPピンチのため {pname} を検討"
                else:
                    sc = 18.0
                    rsn = "通常戦闘のためポーション温存推奨"
                scored.append((sc, a, rsn))
                continue

            if a.kind == "CARD":
                card = a.meta.get("card", {})
                target = a.meta.get("target")
                cname = str(card.get("name", ""))
                ctype = str(card.get("type", ""))
                cost = int(card.get("cost_for_turn", 1))
                base = CARD_BASE_SCORE.get(cname, 55.0)
                reasons: list[str] = []
                sc = base

                # パワーカード・ドロー・エナジー加速は序盤ターンに最優先
                if ctype == "POWER":
                    sc += 28.0
                    reasons.append("永続スケーリング優先")
                elif cname in {"Offering", "Battle Trance", "Master of Strategy", "Seeing Red", "Bloodletting"}:
                    sc += 30.0
                    reasons.append("ドロー/エナジー確保を先行")
                elif cname in {"Bash", "Shockwave", "Uppercut", "Trip", "Thunderclap"}:
                    sc += 24.0
                    reasons.append("脆弱/脱力を攻撃より先に付与")

                # 防御系スキル（被弾予定が大きいほど高評価）
                if ctype == "SKILL":
                    if has_enrage_enemy:
                        sc -= 22.0
                        reasons.append("Enrage敵(Nob)へのスキル減点")
                    if unblocked > 0 and cname in {
                        "Impervious", "Flame Barrier", "Shrug It Off", "Power Through",
                        "True Grit", "Ghostly Armor", "Defend", "Panic Button", "Second Wind",
                    }:
                        sc += min(32.0, unblocked * 1.4)
                        reasons.append(f"被ダメ{unblocked}軽減")
                    elif unblocked == 0 and cname in {"Defend", "Ghostly Armor"}:
                        sc -= 25.0
                        reasons.append("被弾予定なし")

                # ターゲット指定攻撃（低HP撃破・攻撃中の敵を優先）
                if target is not None:
                    thp = int(target.get("cur_hp", 999))
                    if thp <= 12:
                        sc += 22.0
                        reasons.append("瀕死撃破で被弾削減")
                    if target.get("is_attacking"):
                        sc += 8.0
                        reasons.append("攻撃意図の敵を優先")
                    if target.get("vulnerable", 0) > 0:
                        sc += 10.0
                        reasons.append("脆弱ターゲットへ1.5倍")

                if cost == 0:
                    sc += 12.0
                    reasons.append("0コスト")

                scored.append((sc, a, " / ".join(reasons) if reasons else "戦術基本評価"))
                continue

            scored.append((50.0, a, "選択アクション"))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            AdviceCandidate(
                rank=rank,
                action_index=a.index,
                command=a.command,
                label=a.label,
                score=round(sc, 2),
                reason=rsn,
            )
            for rank, (sc, a, rsn) in enumerate(scored[:8], start=1)
        ]
