"""C++ 拡張 spire_core の Python ラッパー。

戦闘（ミクロ）と非戦闘（マクロ）を統一的に操作でき、
不完全情報探索向けのコピー・決定化（determinize_battle）を提供する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spire_ai import spire_core


@dataclass(frozen=True)
class LegalAction:
    """1 つの合法手を表す構造化データ。"""

    index: int
    bits: int
    is_battle: bool
    kind: str
    label: str


@dataclass(frozen=True)
class CombatCandidate:
    """戦闘探索における 1 候補手の評価結果（思考可視化＆ホライゾン葉評価用）。"""

    action_index: int
    bits: int
    kind: str
    label: str
    mean_score: float
    expected_hp: float
    expected_damage: float
    win_rate: float
    lethal_rate: float
    sample_pv: tuple[str, ...]
    _raw_cand: Any = None

    def get_leaf_states(self) -> list[dict[str, Any]]:
        """共通決定化ワールド（最大3件）のホライゾン到達葉ノード辞書リストを遅延取得する。"""
        if self._raw_cand is not None and hasattr(self._raw_cand, "get_leaf_states"):
            return list(self._raw_cand.get_leaf_states())
        return []


@dataclass(frozen=True)
class CombatSearchOutput:
    """不完全情報・複数ターン先読み戦闘探索の全体出力。"""

    best_action_index: int
    determinizations: int
    nodes_expanded: int
    candidates: tuple[CombatCandidate, ...]


class SpireEnvironment:
    """Slay the Spire シミュレーターの Python インターフェース。"""

    def __init__(
        self,
        character: str = "IRONCLAD",
        seed: int = 1,
        ascension: int = 0,
        _core: spire_core.SpireEnv | None = None,
    ) -> None:
        if _core is not None:
            self._core = _core
        else:
            self._core = spire_core.SpireEnv(character, seed, ascension)

    def reset(
        self,
        character: str = "IRONCLAD",
        seed: int = 1,
        ascension: int = 0,
    ) -> dict[str, Any]:
        """新しいランを開始し、初期状態を返す。"""
        self._core.reset(character, seed, ascension)
        return self.get_state()

    def clone(self) -> SpireEnvironment:
        """現在の環境状態を高速ディープコピーする（先読み探索用）。"""
        return SpireEnvironment(_core=self._core.clone())

    def determinize_battle(self, rng_seed: int) -> None:
        """戦闘中の未観測情報（山札順・未来 RNG）のみを指定シードで再サンプリングする。"""
        self._core.determinize_battle(rng_seed)

    def encode_policy_frame(
        self,
        target_heart: bool = True,
        include_privileged: bool = False,
        combat_id: int = 0,
    ) -> dict[str, Any]:
        """現在の環境状態を Pointer-Style Policy 用のバッチ長 1 NumPy フレーム辞書へ変換する。"""
        return self._core.encode_policy_frame(
            target_heart=target_heart,
            include_privileged=include_privileged,
            combat_id=combat_id,
        )

    def search_battle(
        self,
        determinizations: int = 8,
        lookahead_turns: int = 1,
        intra_turn_beam: int = 16,
        inter_turn_beam: int = 4,
        max_actions_per_turn: int = 14,
        rng_seed: int = 42,
        eval_weights: list[float] | None = None,
    ) -> CombatSearchOutput:
        """C++ ネイティブの不完全情報・複数ターン先読み戦闘探索を実行する。"""
        raw = self._core.search_battle(
            determinizations=determinizations,
            lookahead_turns=lookahead_turns,
            intra_turn_beam=intra_turn_beam,
            inter_turn_beam=inter_turn_beam,
            max_actions_per_turn=max_actions_per_turn,
            rng_seed=rng_seed,
            eval_weights=list(eval_weights) if eval_weights is not None else [],
        )
        candidates = tuple(
            CombatCandidate(
                action_index=int(c.action_index),
                bits=int(c.bits),
                kind=str(c.kind),
                label=str(c.label),
                mean_score=float(c.mean_score),
                expected_hp=float(c.expected_hp),
                expected_damage=float(c.expected_damage),
                win_rate=float(c.win_rate),
                lethal_rate=float(c.lethal_rate),
                sample_pv=tuple(str(s) for s in c.sample_pv),
                _raw_cand=c,
            )
            for c in raw.candidates
        )
        return CombatSearchOutput(
            best_action_index=int(raw.best_action_index),
            determinizations=int(raw.determinizations),
            nodes_expanded=int(raw.nodes_expanded),
            candidates=candidates,
        )

    @property
    def is_in_battle(self) -> bool:
        return bool(self._core.is_in_battle())

    @property
    def is_done(self) -> bool:
        return bool(self._core.is_done())

    @property
    def outcome(self) -> str:
        return str(self._core.outcome())

    @property
    def screen_state(self) -> str:
        return str(self._core.screen_state())

    @property
    def act(self) -> int:
        return int(self._core.act())

    @property
    def floor_num(self) -> int:
        return int(self._core.floor_num())

    @property
    def cur_hp(self) -> int:
        return int(self._core.cur_hp())

    @property
    def max_hp(self) -> int:
        return int(self._core.max_hp())

    @property
    def gold(self) -> int:
        return int(self._core.gold())

    @property
    def ascension(self) -> int:
        return int(self._core.ascension())

    @property
    def turn(self) -> int:
        return int(self._core.turn())

    @property
    def steps(self) -> int:
        return int(self._core.steps())

    def num_legal_actions(self) -> int:
        return int(self._core.num_legal_actions())

    def get_legal_actions(self) -> list[LegalAction]:
        """現在の合法手一覧を人間可読なラベル付きで返す。"""
        raw = self._core.get_legal_actions()
        return [
            LegalAction(
                index=int(a.index),
                bits=int(a.bits),
                is_battle=bool(a.is_battle),
                kind=str(a.kind),
                label=str(a.label),
            )
            for a in raw
        ]

    def step(self, action_index: int) -> dict[str, Any]:
        """指定インデックスの合法手を 1 手実行し、遷移後の状態を返す。"""
        self._core.step(action_index)
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """現在状態の構造化辞書を返す。"""
        return dict(self._core.get_state_dict())

    def playout_battle(
        self,
        determinizations: int = 4,
        lookahead_turns: int = 2,
        intra_turn_beam: int = 24,
        inter_turn_beam: int = 4,
        max_actions_per_turn: int = 14,
        rng_seed: int = 42,
        eval_weights: list[float] | None = None,
        max_steps: int = 400,
        fast_proxy: bool = False,
    ) -> dict[str, Any]:
        """現在の戦闘盤面から戦闘終了まで C++ 内部で一括プレイアウトする（戦闘評価重み学習用）。"""
        return dict(
            self._core.playout_battle(
                determinizations=determinizations,
                lookahead_turns=lookahead_turns,
                intra_turn_beam=intra_turn_beam,
                inter_turn_beam=inter_turn_beam,
                max_actions_per_turn=max_actions_per_turn,
                rng_seed=rng_seed,
                eval_weights=list(eval_weights) if eval_weights is not None else [],
                max_steps=max_steps,
                fast_proxy=fast_proxy,
            )
        )

    def rollout_random(self, rng_seed: int = 42, max_steps: int = 50000) -> dict[str, Any]:
        """C++ ネイティブのランダムプレイアウトを実行する（速度計測・検証用）。"""
        return dict(self._core.rollout_random(rng_seed, max_steps))
