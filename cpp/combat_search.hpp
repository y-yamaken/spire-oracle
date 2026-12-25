// 戦闘特化・不完全情報先読み探索エンジン（Determinized Multi-Turn Beam Search）
// 山札の並び順と未来 RNG を複数ワールドで再サンプリング（シード非依存）し、
// ターン内の状態重複排除付きビームサーチ＋複数ターン先読みで各合法手の期待値を算出する。

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "combat/BattleContext.h"
#include "constants/MonsterEncounters.h"
#include "constants/PlayerStatusEffects.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/Rooms.h"
#include "sim/PrintHelpers.h"
#include "sim/search/Action.h"
#include "sim/search/ExpertKnowledge.h"

namespace spire {

using namespace sts;

// 戦闘盤面評価関数の連続学習可能重みベクトル（すべて 1.0 のとき初期ベースラインと完全一致）
struct CombatEvalWeights {
    static constexpr std::size_t kDim = 16;

    double hp_linear_scale = 1.0;          // [0] 現在HP・被弾差分の基本価値倍率
    double low_hp_crisis_scale = 1.0;      // [1] 低HP危機域 (<20 HP) の追加保護倍率
    double victory_bonus_scale = 1.0;      // [2] 戦闘確定勝利ボーナスの倍率
    double enemy_hp_normal_scale = 1.0;    // [3] 通常・エリート・ボス戦の敵残HP削り倍率
    double enemy_hp_heart_scale = 1.0;     // [4] 心臓戦のダメージレース敵残HP削り倍率
    double alive_monster_scale = 1.0;      // [5] 生存敵頭数ペナルティ（各個撃破優先度）倍率
    double enemy_debuff_scale = 1.0;       // [6] 敵への Vulnerable / Weak 付与価値倍率
    double enemy_str_disarm_scale = 1.0;   // [7] 敵の永続筋力脅威・Disarm 価値倍率
    double status_pollution_scale = 1.0;   // [8] 手札・山札・捨て札の状態異常/呪い汚染ペナルティ倍率
    double card_burn_protect_scale = 1.0;  // [9] 長期戦での未プレイパワー・主力札焼却保護倍率
    double midturn_unblocked_scale = 1.0;  // [10] ターン途中ビーム枝刈り時の未軽減被ダメ見込み倍率
    double player_str_dex_scale = 1.0;     // [11] プレイヤー永続筋力・敏捷スケーリング倍率
    double player_power_scale = 1.0;       // [12] プレイヤー設置パワー群のスケーリング価値倍率
    double buff_cap_scale = 1.0;           // [13] 残敵脅威に対するバフ上限キャップ倍率
    double player_debuff_scale = 1.0;      // [14] プレイヤー被デバフ（Vulnerable/Weak/Frail/NoBlock）減点倍率
    double potion_preserve_scale = 1.0;    // [15] ポーション温存価値倍率

    static std::vector<std::string> names() {
        return {
            "hp_linear_scale",
            "low_hp_crisis_scale",
            "victory_bonus_scale",
            "enemy_hp_normal_scale",
            "enemy_hp_heart_scale",
            "alive_monster_scale",
            "enemy_debuff_scale",
            "enemy_str_disarm_scale",
            "status_pollution_scale",
            "card_burn_protect_scale",
            "midturn_unblocked_scale",
            "player_str_dex_scale",
            "player_power_scale",
            "buff_cap_scale",
            "player_debuff_scale",
            "potion_preserve_scale",
        };
    }

    std::vector<double> toVector() const {
        return {
            hp_linear_scale,
            low_hp_crisis_scale,
            victory_bonus_scale,
            enemy_hp_normal_scale,
            enemy_hp_heart_scale,
            alive_monster_scale,
            enemy_debuff_scale,
            enemy_str_disarm_scale,
            status_pollution_scale,
            card_burn_protect_scale,
            midturn_unblocked_scale,
            player_str_dex_scale,
            player_power_scale,
            buff_cap_scale,
            player_debuff_scale,
            potion_preserve_scale,
        };
    }

    static CombatEvalWeights fromVector(const std::vector<double> &v) {
        CombatEvalWeights w;
        if (v.empty()) {
            return w;
        }
        if (v.size() != kDim) {
            throw std::invalid_argument(
                "CombatEvalWeights の次元が不正です: expected " +
                std::to_string(kDim) + ", got " + std::to_string(v.size())
            );
        }
        w.hp_linear_scale = v[0];
        w.low_hp_crisis_scale = v[1];
        w.victory_bonus_scale = v[2];
        w.enemy_hp_normal_scale = v[3];
        w.enemy_hp_heart_scale = v[4];
        w.alive_monster_scale = v[5];
        w.enemy_debuff_scale = v[6];
        w.enemy_str_disarm_scale = v[7];
        w.status_pollution_scale = v[8];
        w.card_burn_protect_scale = v[9];
        w.midturn_unblocked_scale = v[10];
        w.player_str_dex_scale = v[11];
        w.player_power_scale = v[12];
        w.buff_cap_scale = v[13];
        w.player_debuff_scale = v[14];
        w.potion_preserve_scale = v[15];
        return w;
    }
};

inline CombatEvalWeights &mutableDefaultCombatEvalWeights() {
    static CombatEvalWeights g_weights{};
    return g_weights;
}

inline CombatEvalWeights getDefaultCombatEvalWeights() {
    return mutableDefaultCombatEvalWeights();
}

inline void setDefaultCombatEvalWeights(const CombatEvalWeights &w) {
    mutableDefaultCombatEvalWeights() = w;
}

// 探索設定パラメータ
struct CombatSearchConfig {
    int determinizations = 8;      // 山札・RNG 再サンプリングのワールド数
    int lookahead_turns = 1;       // 現在ターン終了後、さらに何ターン先まで読むか
    int intra_turn_beam = 24;      // 1ターン内の各手数ごとのビーム幅
    int inter_turn_beam = 4;       // ターンを跨いで保持する上位盤面数
    int max_actions_per_turn = 14; // 無限ループ防止のための1ターン最大行動数
    bool is_elite = false;
    bool is_boss = false;
    bool is_heart = false;
    bool allow_heart_budget_boost = true;
    std::uint64_t rng_seed = 42;
    CombatEvalWeights weights = getDefaultCombatEvalWeights();
};

// 1 つの候補手に対する探索統計（思考可視化＆意思決定＆実ゲームコマンド変換用）
struct CandidateEval {
    int action_index = 0;
    std::uint32_t bits = 0;
    std::string kind;
    int source_idx = -1; // CARD: 手札 0-based idx / POTION: スロット idx
    int target_idx = -1; // 敵 0-based idx（ターゲット不要なら -1）
    std::string label;
    double mean_score = 0.0;
    double expected_hp = 0.0;
    double expected_damage = 0.0;
    double win_rate = 0.0;
    double lethal_rate = 0.0;
    bool is_elite = false;
    bool is_boss = false;
    bool is_heart = false;
    std::vector<std::string> sample_pv; // 代表ワールドでの読み筋（次以降の行動列）
    std::vector<BattleContext> sample_leaves; // 共通決定化ワールド（最大3件）のホライゾン到達葉ノード盤面
};

// 戦闘探索の全体結果
struct CombatSearchResult {
    int best_action_index = 0;
    int determinizations = 0;
    std::int64_t nodes_expanded = 0;
    std::vector<CandidateEval> candidates; // mean_score 降順でソート済み
};

// 戦闘行動の人間可読ラベルを生成
inline std::string describeBattleAction(const BattleContext &bc, const search::Action &a) {
    std::ostringstream oss;
    a.printDesc(oss, bc);
    return oss.str();
}

// 戦闘行動の種類文字列を取得
inline std::string battleActionKind(const search::Action &a) {
    switch (a.getActionType()) {
        case search::ActionType::CARD: return "CARD";
        case search::ActionType::POTION: return "POTION";
        case search::ActionType::SINGLE_CARD_SELECT: return "SINGLE_CARD_SELECT";
        case search::ActionType::MULTI_CARD_SELECT: return "MULTI_CARD_SELECT";
        case search::ActionType::END_TURN: return "END_TURN";
    }
    return "UNKNOWN";
}

// 同点タイブレーク・展開優先度用のカード使用順序（小さいほど先に出す）
// sts_lightspeed の Expert::getPlayOrdering では FLEX 等が default(10000) 落ちしているため補完する
inline int getCardPlayOrdering(CardId id) {
    switch (id) {
        case CardId::FLEX:
            // Limit Break(10) や攻撃カード(25〜55)より必ず先に評価する
            return 8;
        case CardId::TERROR:
        case CardId::BURST:
        case CardId::AMPLIFY:
        case CardId::PHANTASMAL_KILLER:
        case CardId::CRESCENDO:
        case CardId::ERUPTION:
        case CardId::TANTRUM:
        case CardId::INDIGNATION:
            return 12;
        default:
            return search::Expert::getPlayOrdering(id);
    }
}

// 0 コストの Flex / Flex+ が手札にあり、スキル／プレイ枚数ペナルティ要素が無い安全な盤面か判定する
// （真のとき、Fiend Fire / Flechettes を除く通常攻撃を Flex より先に打つ手は厳密な下位互換になる）
inline bool canSafelyForceFlexBeforeAttack(const BattleContext &bc) {
    if (bc.outcome != Outcome::UNDECIDED ||
        bc.inputState != InputState::PLAYER_NORMAL ||
        !bc.isCardPlayAllowed()) {
        return false;
    }

    // プレイヤー側のスキル使用・枚数制限・廃棄変化ペナルティがある場合は介入しない
    if (bc.player.hasStatus<PlayerStatus::HEX>() ||
        bc.player.hasStatus<PlayerStatus::CORRUPTION>() ||
        bc.player.hasRelic<RelicId::VELVET_CHOKER>() ||
        bc.player.hasRelic<RelicId::POCKETWATCH>()) {
        return false;
    }
    if (bc.player.hasRelic<RelicId::INK_BOTTLE>() && bc.player.inkBottleCounter >= 9) {
        return false;
    }

    // 敵側のスキル反応・枚数カウント・被ダメペナルティがある場合は介入しない
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isDeadOrEscaped() || m.isHalfDead()) {
            continue;
        }
        if (m.hasStatus<MonsterStatus::ENRAGE>() ||
            m.hasStatus<MonsterStatus::TIME_WARP>() ||
            m.hasStatus<MonsterStatus::BEAT_OF_DEATH>()) {
            return false;
        }
    }

    bool hasFreePlayableFlex = false;
    bool hasPlayableAttack = false;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        const auto &c = bc.cards.hand[i];
        if (c.id == CardId::PAIN || c.id == CardId::NORMALITY) {
            return false;
        }
        if (!c.canUseOnAnyTarget(bc)) {
            continue;
        }
        if (c.id == CardId::FLEX && (c.isFreeToPlay(bc) || c.costForTurn == 0)) {
            hasFreePlayableFlex = true;
        } else if (c.getType() == CardType::ATTACK) {
            hasPlayableAttack = true;
        }
    }
    return hasFreePlayableFlex && hasPlayableAttack;
}

// Flex より先に打つと厳密に損する通常攻撃カードか判定する（手札枚数依存攻撃は除外）
inline bool isAttackDominatedByFlex(const BattleContext &bc, const search::Action &act) {
    if (act.getActionType() != search::ActionType::CARD) {
        return false;
    }
    const int handIdx = act.getSourceIdx();
    if (handIdx < 0 || handIdx >= bc.cards.cardsInHand) {
        return false;
    }
    const auto &c = bc.cards.hand[handIdx];
    if (c.getType() != CardType::ATTACK) {
        return false;
    }
    if (c.id == CardId::FIEND_FIRE || c.id == CardId::FLECHETTES) {
        return false;
    }
    return true;
}

// EXHAUST_MANY（Elixir Potion / Purity）および GAMBLE（Gambler's Brew 等）の意味のある手札ビットマスク候補を列挙する
// sts_lightspeed 本家は 0（空選択＝ポーション無駄消費）しか返さないため、ここで実用候補を展開する
inline std::vector<search::Action> enumerateMultiCardSelectActions(const BattleContext &bc) {
    std::vector<search::Action> out;
    const int n = std::min(10, static_cast<int>(bc.cards.cardsInHand));
    if (n <= 0) {
        out.emplace_back(search::ActionType::MULTI_CARD_SELECT, 0);
        return out;
    }

    const auto task = bc.cardSelectInfo.cardSelectTask;
    const int maxPick = (task == CardSelectTask::EXHAUST_MANY)
        ? std::min(n, std::max(0, static_cast<int>(bc.cardSelectInfo.pickCount)))
        : n;
    if (maxPick <= 0) {
        out.emplace_back(search::ActionType::MULTI_CARD_SELECT, 0);
        return out;
    }

    auto trimMask = [&](int mask) -> int {
        int res = 0;
        int cnt = 0;
        for (int b = 0; b < n && cnt < maxPick; ++b) {
            if (mask & (1 << b)) {
                res |= (1 << b);
                ++cnt;
            }
        }
        return res;
    };

    auto addUniqueMask = [&](int rawMask) {
        const int mask = trimMask(rawMask);
        if (mask <= 0) return;
        const search::Action act(search::ActionType::MULTI_CARD_SELECT, mask);
        if (!act.isValidAction(bc)) return;
        for (const auto &existing : out) {
            if (existing.bits == act.bits) return;
        }
        out.push_back(act);
    };
    int nonEtherealJunkMask = 0;
    int allJunkMask = 0;
    int starterMask = 0;
    int unplayableMask = 0;

    for (int i = 0; i < n; ++i) {
        const auto &c = bc.cards.hand[i];
        const auto ctype = c.getType();
        const bool isJunk = (ctype == CardType::STATUS || ctype == CardType::CURSE);
        if (isJunk) {
            allJunkMask |= (1 << i);
            if (c.id != CardId::DAZED && c.id != CardId::VOID &&
                c.id != CardId::ASCENDERS_BANE && c.id != CardId::CLUMSY) {
                nonEtherealJunkMask |= (1 << i);
            }
        }
        if (isStarterStrikeOrDefend(c.id) && !c.isUpgraded()) {
            starterMask |= (1 << i);
        }
        if (!c.canUseOnAnyTarget(bc)) {
            unplayableMask |= (1 << i);
        }
    }

    const int allHandMask = (1 << n) - 1;
    const bool hasExhaustSynergy = (
        bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>() ||
        bc.player.hasStatus<PlayerStatus::DARK_EMBRACE>() ||
        bc.player.hasRelic<RelicId::CHARONS_ASHES>() ||
        bc.player.hasRelic<RelicId::DEAD_BRANCH>()
    );
    if (task == CardSelectTask::EXHAUST_MANY) {
        addUniqueMask(nonEtherealJunkMask);
        addUniqueMask(allJunkMask);
        addUniqueMask(nonEtherealJunkMask | starterMask);
        if (hasExhaustSynergy) {
            addUniqueMask(allHandMask);
        }
        for (int i = 0; i < n; ++i) {
            const auto &c = bc.cards.hand[i];
            if (i > 0 && c.id == bc.cards.hand[i - 1].id &&
                c.getUpgradeCount() == bc.cards.hand[i - 1].getUpgradeCount()) {
                continue;
            }
            const auto ct = c.getType();
            const bool isDisposable = (
                ct == CardType::STATUS || ct == CardType::CURSE || isStarterStrikeOrDefend(c.id)
            );
            // 廃棄シナジーが無いときは主力攻撃・パワー等を自ら Elixir で単体廃棄しない
            if (isDisposable || hasExhaustSynergy) {
                addUniqueMask(1 << i);
            }
        }
        // 廃棄したい対象が 1 枚も無い場合：0 枚選択が合法なら 0 枚、必須選択なら合法な単体マスクへフォールバック
        if (out.empty()) {
            const search::Action zeroAct(search::ActionType::MULTI_CARD_SELECT, 0);
            if (zeroAct.isValidAction(bc)) {
                out.push_back(zeroAct);
            } else {
                for (int i = 0; i < n; ++i) {
                    addUniqueMask(1 << i);
                }
            }
        }
    } else if (task == CardSelectTask::GAMBLE) {
        addUniqueMask(allHandMask);
        addUniqueMask(allJunkMask | unplayableMask);
        addUniqueMask(allJunkMask | unplayableMask | starterMask);
        for (int i = 0; i < n; ++i) {
            if ((allJunkMask | unplayableMask | starterMask) & (1 << i)) {
                addUniqueMask(1 << i);
            }
        }
    }

    if (out.empty()) {
        out.emplace_back(search::ActionType::MULTI_CARD_SELECT, 0);
    }
    return out;
}

inline int calcTotalIncomingDamage(const BattleContext &bc);

// 戦闘中の全合法手を列挙する（同一カード手札の重複は枝刈り）
inline std::vector<search::Action> enumerateBattleActions(const BattleContext &bc) {
    std::vector<search::Action> actions;
    if (bc.outcome != Outcome::UNDECIDED) {
        return actions;
    }

    if (bc.inputState == InputState::CARD_SELECT) {
        if (bc.cardSelectInfo.cardSelectTask == CardSelectTask::EXHAUST_MANY ||
            bc.cardSelectInfo.cardSelectTask == CardSelectTask::GAMBLE) {
            return enumerateMultiCardSelectActions(bc);
        }
        return search::Action::enumerateCardSelectActions(bc);
    }

    if (bc.inputState != InputState::PLAYER_NORMAL) {
        return actions;
    }

    // 1. カード使用行動
    if (bc.isCardPlayAllowed()) {
        fixed_list<std::pair<int, int>, 10> playableHandIdxs;
        for (int handIdx = 0; handIdx < bc.cards.cardsInHand; ++handIdx) {
            const auto &c = bc.cards.hand[handIdx];
            if (!c.canUseOnAnyTarget(bc)) {
                continue;
            }
            // エナジー 0 かつ Chemical X 非所持時の X コストカード 0 回空撃ち（RNG サーフィンノイズ）を除外
            if (c.cost == -1 && bc.player.energy == 0 && !c.freeToPlayOnce &&
                !bc.player.hasRelic<RelicId::CHEMICAL_X>()) {
                continue;
            }
            // Chosen の Hex デバフ中に Medical Kit で Dazed を空撃ちすると新たな Dazed が山札に生成され無限ループになるのを防止
            if (c.getType() == CardType::STATUS && bc.player.hasStatus<PlayerStatus::HEX>()) {
                const bool dealsExhaustDamage = (
                    bc.player.hasRelic<RelicId::CHARONS_ASHES>() ||
                    bc.player.hasRelic<RelicId::DEAD_BRANCH>() ||
                    (bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>() &&
                     bc.player.hasStatus<PlayerStatus::JUGGERNAUT>())
                );
                if (!dealsExhaustDamage) {
                    const bool gainsUsefulBlock =
                        bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>() && bc.player.block < 80;
                    if (!gainsUsefulBlock && c.id == CardId::DAZED) {
                        continue;
                    }
                }
            }
            // 1 ターン 45 枚以上の非攻撃 0 コスト無限空回りループ安全弁
            if (bc.player.cardsPlayedThisTurn >= 45 && c.getType() != CardType::ATTACK) {
                continue;
            }
            // Panic Button は次ターン終了まで全ブロック獲得を封印する重い副作用があるため、
            // 今ターンの敵攻撃を既に現在のブロックで完全に防ぎ切っている状態でのドロー誘発空撃ち自殺を防止
            if (c.id == CardId::PANIC_BUTTON &&
                !bc.player.hasStatus<PlayerStatus::BARRICADE>() &&
                !bc.player.hasRelic<RelicId::CALIPERS>()) {
                if (calcTotalIncomingDamage(bc) <= bc.player.block) {
                    continue;
                }
            }

            bool isUniqueAction = true;
            if (handIdx > 0) {
                const auto &lastCard = bc.cards.hand[handIdx - 1];
                const bool isEqualToLast =
                    c.id == lastCard.id &&
                    c.getUpgradeCount() == lastCard.getUpgradeCount() &&
                    c.costForTurn == lastCard.costForTurn &&
                    c.cost == lastCard.cost &&
                    c.freeToPlayOnce == lastCard.freeToPlayOnce &&
                    c.specialData == lastCard.specialData;
                if (isEqualToLast) {
                    isUniqueAction = false;
                }
            }

            if (isUniqueAction) {
                playableHandIdxs.push_back({handIdx, getCardPlayOrdering(c.getId())});
            }
        }

        std::sort(playableHandIdxs.begin(), playableHandIdxs.end(),
                  [](const auto &a, const auto &b) { return a.second < b.second; });

        for (const auto &pair : playableHandIdxs) {
            const int handIdx = pair.first;
            const auto &c = bc.cards.hand[handIdx];
            if (c.requiresTarget()) {
                for (int tIdx = bc.monsters.monsterCount - 1; tIdx >= 0; --tIdx) {
                    if (!bc.monsters.arr[tIdx].isTargetable()) {
                        continue;
                    }
                    actions.emplace_back(search::ActionType::CARD, handIdx, tIdx);
                }
            } else {
                actions.emplace_back(search::ActionType::CARD, handIdx);
            }
        }
    }

    // 2. ポーション使用行動（効果を発揮できない空飲みは事前除外して探索ノイズと敗北同点浪費を防ぐ）
    const bool hasValidTarget = bc.monsters.getTargetableCount() > 0;
    bool hasPlayableAttackNow = false;
    bool hasPlayableSkillNow = false;
    bool hasJunkInHandNow = false;
    if (bc.isCardPlayAllowed()) {
        for (int hIdx = 0; hIdx < bc.cards.cardsInHand; ++hIdx) {
            const auto &hc = bc.cards.hand[hIdx];
            const auto hType = hc.getType();
            if (hType == CardType::STATUS || hType == CardType::CURSE) {
                hasJunkInHandNow = true;
            }
            if (hc.canUseOnAnyTarget(bc)) {
                if (hType == CardType::ATTACK) hasPlayableAttackNow = true;
                if (hType == CardType::SKILL) hasPlayableSkillNow = true;
            }
        }
    }
    const bool hasExhaustPayoffNow = (
        bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>() ||
        bc.player.hasStatus<PlayerStatus::DARK_EMBRACE>() ||
        bc.player.hasRelic<RelicId::CHARONS_ASHES>() ||
        bc.player.hasRelic<RelicId::DEAD_BRANCH>()
    );

    for (int pIdx = 0; pIdx < bc.potionCapacity; ++pIdx) {
        const auto p = bc.potions[pIdx];
        if (p == Potion::EMPTY_POTION_SLOT) {
            continue;
        }
        if (p == Potion::FAIRY_POTION) {
            // フェアリーポーションは破棄する意味がないため探索からは除外
            continue;
        }
        if (p == Potion::FLEX_POTION && !hasPlayableAttackNow) {
            // 今ターンもう攻撃カードをプレイできない状態で Flex Potion（1ターン限定筋力+5）を空飲みしない
            continue;
        }
        if (p == Potion::SPEED_POTION && !hasPlayableSkillNow) {
            // 今ターンもうスキルをプレイできない状態で Speed Potion（1ターン限定敏捷+5）を空飲みしない
            continue;
        }
        if (p == Potion::ELIXIR_POTION && !hasJunkInHandNow && !hasExhaustPayoffNow) {
            // 手札に状態異常・呪いが無く廃棄シナジーも無いときに Elixir Potion で主力札を焼かない
            continue;
        }
        if (!potionRequiresTarget(p)) {
            actions.emplace_back(search::ActionType::POTION, pIdx);
            continue;
        }
        if (!hasValidTarget) {
            continue;
        }
        for (int tIdx = 0; tIdx < bc.monsters.monsterCount; ++tIdx) {
            if (bc.monsters.arr[tIdx].isTargetable()) {
                actions.emplace_back(search::ActionType::POTION, pIdx, tIdx);
            }
        }
    }

    // 3. ターン終了
    actions.emplace_back(search::ActionType::END_TURN);
    return actions;
}

// 戦闘中の未観測情報（山札順・未来 RNG）のみを指定シードで再サンプリングする
// ※CARD_SELECT 中（Secret Weapon / Seek 等で山札インデックスを参照中）は山札をシャッフルしない
inline void determinizeBattleContext(BattleContext &bc, std::uint64_t rngSeed) {
    std::mt19937_64 rng(rngSeed);

    if (bc.inputState != InputState::CARD_SELECT &&
        !bc.player.hasRelic<RelicId::FROZEN_EYE>() &&
        bc.cards.drawPile.size() > 1) {
        std::shuffle(bc.cards.drawPile.begin(), bc.cards.drawPile.end(), rng);
    }

    bc.aiRng = sts::Random(rng());
    bc.cardRandomRng = sts::Random(rng());
    bc.miscRng = sts::Random(rng());
    bc.monsterHpRng = sts::Random(rng());
    bc.potionRng = sts::Random(rng());
    bc.shuffleRng = sts::Random(rng());
}

// 所持ポーション数を数える
inline int countPotions(const BattleContext &bc) {
    int cnt = 0;
    for (int i = 0; i < bc.potionCapacity; ++i) {
        if (bc.potions[i] != Potion::EMPTY_POTION_SLOT) {
            ++cnt;
        }
    }
    return cnt;
}

// 瓶詰の妖精（Fairy in a Bottle）の所持数を数える
inline int countFairyPotions(const BattleContext &bc) {
    int cnt = 0;
    for (int i = 0; i < bc.potionCapacity; ++i) {
        if (bc.potions[i] == Potion::FAIRY_POTION) {
            ++cnt;
        }
    }
    return cnt;
}

// 探索開始時のプレイヤー残資源スナップショット（復活系リソースの自殺ハック防止・未プレイ主力焼却検出用）
struct RootResources {
    int turn = 0;
    int hp = 0;
    int block = 0;
    int potions = 0;
    int fairies = 0;
    bool hasLizardTail = false;
    int exhaustSize = 0;
    int liveAttacks = 0;
    int monsterPermStrSum = 0;
    int monsterArtifactSum = 0;
    int enemyHpBlockSum = 0;
    int tempStr = 0;
    int tempDex = 0;
    int aliveMonsters = 0;
};

// 敵の今ターン予定被ダメージ合計を計算する
inline int calcTotalIncomingDamage(const BattleContext &bc) {
    int total = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isDeadOrEscaped() || m.isHalfDead() || !m.isAttacking()) {
            continue;
        }
        const auto info = m.getMoveBaseDamage(bc);
        total += m.calculateDamageToPlayer(bc, info.damage) * info.attackCount;
    }
    return total;
}

// CARD_SELECT（Headbutt / Warcry 等）で選ぶカードの質を軽量に評価するタイブレーク用スコア
// （同じ今ターン盤面スコアなら基本 Strike/Defend より Rare/Uncommon/強化済みカードを優先的に残す）
inline double scoreCardQuality(const CardInstance &c) {
    double q = 0.0;
    const auto rarity = getCardRarity(c.id);
    switch (rarity) {
        case CardRarity::RARE:     q = 3.0; break;
        case CardRarity::UNCOMMON: q = 2.0; break;
        case CardRarity::SPECIAL:  q = 1.5; break;
        case CardRarity::COMMON:   q = 1.2; break;
        case CardRarity::BASIC:    q = 0.5; break;
        default:                   q = -2.0; break;
    }
    const auto ctype = c.getType();
    if (ctype == CardType::CURSE || ctype == CardType::STATUS) {
        q = -3.0;
    }
    if (isStarterStrikeOrDefend(c.id)) {
        q -= 0.4;
    }
    if (c.isUpgraded()) {
        q += 0.6;
    }
    return q;
}

// ターン内重複排除用の軽量盤面ハッシュ
inline std::uint64_t hashBattleState(const BattleContext &bc, bool includeTopDraw = false) {
    auto mix = [](std::uint64_t h, std::uint64_t v) -> std::uint64_t {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    };

    std::uint64_t h = 0x123456789abcdef0ULL;
    h = mix(h, static_cast<std::uint64_t>(bc.outcome));
    h = mix(h, static_cast<std::uint64_t>(bc.inputState));
    h = mix(h, static_cast<std::uint64_t>(bc.turn));
    h = mix(h, static_cast<std::uint64_t>(bc.player.curHp));
    h = mix(h, static_cast<std::uint64_t>(bc.player.block));
    h = mix(h, static_cast<std::uint64_t>(bc.player.energy));
    h = mix(h, static_cast<std::uint64_t>(bc.player.strength + 1000));
    h = mix(h, static_cast<std::uint64_t>(bc.player.dexterity + 1000));
    h = mix(h, bc.player.statusBits0);
    h = mix(h, static_cast<std::uint64_t>(bc.player.statusBits1));
    h = mix(h, static_cast<std::uint64_t>(bc.player.getStatus<PlayerStatus::LOSE_STRENGTH>() + 100));
    h = mix(h, static_cast<std::uint64_t>(bc.player.getStatus<PlayerStatus::DOUBLE_TAP>()));
    h = mix(h, static_cast<std::uint64_t>(bc.player.getStatus<PlayerStatus::VIGOR>()));
    h = mix(h, static_cast<std::uint64_t>(bc.cards.cardsInHand));
    h = mix(h, static_cast<std::uint64_t>(bc.cards.drawPile.size()));
    if (includeTopDraw && !bc.cards.drawPile.empty()) {
        const auto &topDraw = bc.cards.drawPile.back();
        h = mix(h, (static_cast<std::uint64_t>(topDraw.id) << 8) ^
                       static_cast<std::uint64_t>(topDraw.getUpgradeCount()));
    }
    h = mix(h, static_cast<std::uint64_t>(bc.cards.exhaustPile.size()));
    h = mix(h, static_cast<std::uint64_t>(countPotions(bc)));

    // 手札の順序に依存しない集合ハッシュ（コスト変化・アップグレード含む）
    std::uint64_t handAcc = 0;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        const auto &c = bc.cards.hand[i];
        const std::uint64_t cid =
            (static_cast<std::uint64_t>(c.id) << 16) ^
            (static_cast<std::uint64_t>(c.getUpgradeCount()) << 8) ^
            (static_cast<std::uint64_t>(c.costForTurn & 0xF) << 4) ^
            (c.freeToPlayOnce ? 1ULL : 0ULL);
        handAcc += mix(0x517cc1b727220a95ULL, cid);
    }
    h = mix(h, handAcc);

    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        h = mix(h, static_cast<std::uint64_t>(m.curHp + 1));
        h = mix(h, static_cast<std::uint64_t>(m.block));
        h = mix(h, static_cast<std::uint64_t>(m.vulnerable));
        h = mix(h, static_cast<std::uint64_t>(m.weak));
        h = mix(h, static_cast<std::uint64_t>(m.strength + 1000));
    }
    return h;
}

// 戦闘盤面のヒューリスティック評価関数
// （将来 Phase 2 ではここをニューラルネットの盤面 Value 予測に差し替え可能）
inline double evaluateBattleState(
    const BattleContext &bc,
    const RootResources &root,
    const CombatSearchConfig &cfg,
    bool midTurn
) {
    const CombatEvalWeights &w = cfg.weights;
    // ポーション 1 個あたりの温存価値（HP 1 点 ≒ 14〜15 点のスケールに整合させる初期補助輪）
    // 雑魚戦で 2〜3 ダメージ防ぐためだけに切り札ポーションを即消費するのを防ぎ、エリート・ボスへ温存する
    double potionValue = (
        cfg.is_heart ? 8.0 :
        cfg.is_boss  ? 35.0 :
        cfg.is_elite ? 75.0 : 185.0
    ) * w.potion_preserve_scale;
    const int rootNonFairyCount = root.potions - root.fairies;
    // Act 4 盾槍戦（floorNum >= 54 のエリート戦＝次フロアが即心臓戦）で残 HP に余裕がある場合は、
    // 数点の軽微な被弾を防ぐためだけに切り札ポーションを全消費して心臓戦へ丸腰で臨むのを防ぐ
    if (cfg.is_elite && !cfg.is_heart && bc.floorNum >= 54 && root.hp >= 50) {
        potionValue = std::max(potionValue, 165.0 * w.potion_preserve_scale);
    }
    if (rootNonFairyCount >= bc.potionCapacity && !cfg.is_boss && !cfg.is_heart && bc.floorNum < 54) {
        potionValue *= 0.60; // ポーション枠満杯時は次報酬の溢れを防ぐため使用基準を緩和（Act 4 盾槍戦は最終報酬後に心臓のみなので除外）
    }
    if (root.hp * 100 <= std::max(1, bc.player.maxHp) * 40 || root.hp <= 22) {
        potionValue *= 0.40; // HP 40% 以下または残 HP 22 以下の危機時は生存最優先で使用を許容
    }

    const int curPotions = countPotions(bc);
    const int curFairies = countFairyPotions(bc);
    const bool curHasLizardTail = bc.player.hasRelic<RelicId::LIZARD_TAIL>();

    // 通常ポーションの増減（妖精ポーションは別枠で重く評価するため除外）
    const int curNonFairy = curPotions - curFairies;
    const int rootNonFairy = root.potions - root.fairies;
    double potionScore = (curNonFairy - rootNonFairy) * potionValue;

    // 瓶詰の妖精 / トカゲの尻尾の消費は、復活で増える HP 評価を確実に上回る大幅ペナルティを課す
    // （あえて無防備で死亡して復活 HP を稼ぐ報酬ハッキングを完全防止しつつ、真の敗北 -10000 は回避する）
    const double maxHp = std::max(1, bc.player.maxHp);
    const int fairiesUsed = std::max(0, root.fairies - curFairies);
    if (fairiesUsed > 0) {
        const double reviveHp = maxHp * (bc.player.hasRelic<RelicId::SACRED_BARK>() ? 0.6 : 0.3);
        potionScore -= fairiesUsed * std::max(450.0, reviveHp * 22.0);
    }
    if (root.hasLizardTail && !curHasLizardTail) {
        potionScore -= std::max(700.0, maxHp * 0.5 * 22.0);
    }

    if (bc.outcome == Outcome::PLAYER_LOSS) {
        // 先読みホライゾン内で全候補が敗北になる苦境でも、20〜30ダメージ多く削るためにブロックを捨てて1〜2ターン早く自殺突撃しないよう、
        // 「1ターンでも長く生き延びること（bc.turn * 120.0）」を最優先にしつつ、同ターン敗北間をポーション温存・敵残HP削りでタイブレークする
        double remEnemyHp = 0.0;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (m.id == MonsterId::AWAKENED_ONE && m.miscInfo == 0 && !m.isDeadOrEscaped()) {
                remEnemyHp += (bc.ascension >= 9 ? 320.0 : 300.0);
            }
            if (!m.isDeadOrEscaped() && !m.isHalfDead()) {
                remEnemyHp += m.curHp;
                if (cfg.is_boss) {
                    if (m.id == MonsterId::SLIME_BOSS) {
                        remEnemyHp += m.curHp * 3.0;
                    } else if (m.id == MonsterId::ACID_SLIME_L || m.id == MonsterId::SPIKE_SLIME_L) {
                        remEnemyHp += m.curHp;
                    }
                }
            }
        }
        double lossBurnPen = 0.0;
        const int exSz = static_cast<int>(bc.cards.exhaustPile.size());
        for (int i = std::max(0, root.exhaustSize); i < exSz; ++i) {
            if (bc.cards.exhaustPile[i].getType() == CardType::POWER) {
                lossBurnPen += 25.0;
            }
        }
        return -10000.0 + bc.turn * 120.0 + potionScore * 0.25 - remEnemyHp * 0.20 - lossBurnPen;
    }

    const double hpRatio = static_cast<double>(bc.player.curHp) / maxHp;

    // 共通のプレイヤー HP 評価（勝利時と継続中で単価を揃え、
    // 短期先読みで「HP を大きく削ってでも 1 ターン早く勝利ボーナスを取る」ホライゾン効果を防ぐ）
    double hpScore = (bc.player.curHp * 12.0 + hpRatio * 80.0) * w.hp_linear_scale;
    if (bc.player.curHp < 20) {
        hpScore -= (20 - bc.player.curHp) * 4.0 * w.low_hp_crisis_scale;
    }
    hpScore -= std::max(0, root.hp - bc.player.curHp) * 2.0 * w.hp_linear_scale;

    if (bc.outcome == Outcome::PLAYER_VICTORY) {
        // 勝利時は残 HP を最重視しつつ、確定勝利の安心料（HP 約 6〜7 点相当）・ポーション温存・短ターン決着を加点
        return hpScore
            + 85.0 * w.victory_bonus_scale
            + potionScore
            - bc.turn * 0.4;
    }

    // 戦闘継続中
    double score = hpScore;

    // 2. 敵の生存数・残 HP・脅威度ペナルティ
    // 最終戦である心臓戦（cfg.is_heart）は次フロアへの HP 持ち越しが不要なうえ Invincible 200 キャップ＆無限スケーリングの
    // ダメージレースであるため、安全圏（残 HP > 26）では Beat of Death の軽微な通行税を恐れず毎ターン着実に削る重みを用いる
    const double enemyHpUnitWeight = (cfg.is_heart && bc.player.curHp > 26)
        ? (2.85 * w.enemy_hp_heart_scale)
        : (1.15 * w.enemy_hp_normal_scale);
    int aliveMonsters = 0;
    int totalEnemyHp = 0;
    double enemyThreat = 0.0;
    double splitPotential = 0.0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isDeadOrEscaped()) {
            continue;
        }
        // Awakened One の第 1 形態（miscInfo == 0）は撃破後に第 2 形態（HP 300/320）として蘇生するため、
        // 潜在第 2 形態 HP を最初から計上して「トドメを刺すと HP 300 の敵が出現して大損に見えるホライゾン崖」を完全に防ぐ
        if (m.id == MonsterId::AWAKENED_ONE && m.miscInfo == 0) {
            const int stage2Hp = (bc.ascension >= 9) ? 320 : 300;
            totalEnemyHp += stage2Hp;
            enemyThreat += stage2Hp * enemyHpUnitWeight + 25.0;
            if (!m.isHalfDead()) {
                enemyThreat += 20.0; // 第 1 形態を撃破して形態移行させること自体を明確に前進評価
            }
        }
        if (m.isHalfDead()) {
            continue;
        }
        ++aliveMonsters;
        totalEnemyHp += m.curHp;
        // 敵の残 HP（比率と絶対値の両方で削りを評価。瀕死を倒しきるのを強く促進）
        const double mMax = std::max(1, m.maxHp);
        const double mRatio = static_cast<double>(m.curHp) / mMax;
        enemyThreat += m.curHp * enemyHpUnitWeight + m.block * 0.35 + mRatio * 25.0;

        // Slime Boss 戦（cfg.is_boss）では HP 50% 以下で大型 2 体->中型 4 体へ 2 段階分裂するため、
        // 潜在分裂 HP と個体数増分を splitPotential として計上し「分裂させると総 HP・個体数が急増して大損に見えるホライゾン崖（寸止め自滅）」を防ぐ。
        // 注意: enemyThreat に加算すると maxBuffCredit（Demon Form 等のバフ上限）が膨張してファーミングハックを誘発するため必ず別変数で減点する
        if (cfg.is_boss) {
            if (m.id == MonsterId::SLIME_BOSS) {
                splitPotential += m.curHp * 3.0 * enemyHpUnitWeight + 180.0;
            } else if (m.id == MonsterId::ACID_SLIME_L || m.id == MonsterId::SPIKE_SLIME_L) {
                splitPotential += m.curHp * enemyHpUnitWeight + 60.0;
            }
        }

        // 敵に付いているデバフの恩恵
        if (m.vulnerable > 0) {
            score += std::min(m.vulnerable, 4) * (cfg.is_heart ? 6.5 : 3.5) * w.enemy_debuff_scale;
        }
        if (m.weak > 0) {
            score += std::min(m.weak, 4) * (cfg.is_heart ? 6.5 : 4.0) * w.enemy_debuff_scale;
        }
        // 敵の永続筋力（心臓戦では正のバフ中も負のデバフ中も連続した傾き 18.0 で評価し、バフ済み心臓への Disarm 過小評価を防ぐ）
        const int permMonsterStr = m.strength + m.getStatus<MonsterStatus::SHACKLED>();
        if (permMonsterStr > 0) {
            const double strWeight = (
                cfg.is_heart ? 18.0 :
                (m.hasStatus<MonsterStatus::ENRAGE>() ? 9.5 : 5.0)
            ) * w.enemy_str_disarm_scale;
            enemyThreat += permMonsterStr * strWeight;
        } else if (permMonsterStr < 0) {
            const int hits = m.isAttacking() ? m.getMoveBaseDamage(bc).attackCount : 1;
            const double disarmWeight = (cfg.is_heart ? 18.0 : (hits >= 3 ? 11.0 : 5.0)) * w.enemy_str_disarm_scale;
            score += std::min(-permMonsterStr, 8) * disarmWeight;
        }
        if (m.hasStatus<MonsterStatus::RITUAL>()) {
            enemyThreat += m.getStatus<MonsterStatus::RITUAL>() * 10.0 * w.enemy_str_disarm_scale;
        }
        if (m.metallicize > 0) {
            enemyThreat += m.metallicize * 2.5;
        }
        if (m.platedArmor > 0) {
            enemyThreat += m.platedArmor * 2.0;
        }
        if (m.hasStatus<MonsterStatus::STASIS>()) {
            // 主力カードを拘束しているミニオン（Bronze Orb 等）は撃破して奪還する価値を加味
            enemyThreat += 35.0;
        }
    }
    score -= enemyThreat;
    score -= splitPotential;
    score -= aliveMonsters * 24.0 * w.alive_monster_scale;

    // 2b. 状態異常・呪いによる手札詰まり（特に Runic Pyramid 所持時）および将来ドロー汚染ペナルティ
    const bool hasPyramid = bc.player.hasRelic<RelicId::RUNIC_PYRAMID>();
    const bool hasMedKit = bc.player.hasRelic<RelicId::MEDICAL_KIT>();
    const bool hasBlueCandle = bc.player.hasRelic<RelicId::BLUE_CANDLE>();
    const int evolveAmt = bc.player.getStatus<PlayerStatus::EVOLVE>();
    const int fireBreathAmt = bc.player.getStatus<PlayerStatus::FIRE_BREATHING>();
    const double statusSynergyRelief = evolveAmt * 2.2 + fireBreathAmt * 0.25;

    double statusPenAcc = 0.0;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        const auto &c = bc.cards.hand[i];
        const auto ctype = c.getType();
        if (ctype == CardType::STATUS) {
            if (c.id == CardId::WOUND) {
                if (!hasMedKit) {
                    const double clog = hasPyramid
                        ? (bc.cards.cardsInHand >= 7 ? 22.0 : 16.0)
                        : std::max(0.5, 2.5 - statusSynergyRelief);
                    statusPenAcc += clog;
                }
            } else if (c.id == CardId::BURN) {
                if (midTurn) {
                    // ターン途中の手札 Burn は廃棄できなければターン終了時に 2/4 ダメージ＋デッキ汚染
                    statusPenAcc += (c.isUpgraded() ? 16.0 : 9.0);
                } else {
                    statusPenAcc += std::max(0.5, (c.isUpgraded() ? 5.0 : 3.2) - statusSynergyRelief);
                }
            } else if (c.id == CardId::SLIMED) {
                statusPenAcc += hasPyramid ? 7.5 : std::max(0.4, 2.0 - statusSynergyRelief);
            } else if (c.id == CardId::VOID) {
                statusPenAcc += std::max(0.5, 3.5 - statusSynergyRelief);
            } else if (c.id == CardId::DAZED) {
                statusPenAcc += std::max(0.2, 1.0 - statusSynergyRelief);
            }
        } else if (ctype == CardType::CURSE) {
            const bool isEtherealCurse = (c.id == CardId::ASCENDERS_BANE || c.id == CardId::CLUMSY);
            if (!isEtherealCurse && !hasBlueCandle) {
                const bool harmfulInHand = (
                    c.id == CardId::PAIN || c.id == CardId::REGRET ||
                    c.id == CardId::DOUBT || c.id == CardId::SHAME || c.id == CardId::NORMALITY
                );
                if (hasPyramid) {
                    statusPenAcc += harmfulInHand ? 24.0 : 17.0;
                } else {
                    statusPenAcc += harmfulInHand ? 4.5 : 2.5;
                }
            }
        }
    }

    auto scorePilePollution = [&](const std::vector<CardInstance> &pile) {
        double pen = 0.0;
        for (const auto &c : pile) {
            if (c.getType() != CardType::STATUS) continue;
            double basePen = 0.0;
            if (c.id == CardId::VOID) {
                basePen = 4.5;
            } else if (c.id == CardId::BURN) {
                basePen = c.isUpgraded() ? 5.5 : 3.5;
            } else if (c.id == CardId::WOUND && !hasMedKit) {
                basePen = hasPyramid ? 8.5 : 2.2;
            } else if (c.id == CardId::SLIMED) {
                basePen = 1.8;
            } else if (c.id == CardId::DAZED) {
                basePen = 1.0;
            }
            pen += std::max(0.0, basePen - statusSynergyRelief);
        }
        return pen;
    };
    statusPenAcc += scorePilePollution(bc.cards.drawPile);
    statusPenAcc += scorePilePollution(bc.cards.discardPile);
    score -= statusPenAcc * w.status_pollution_scale;

    // 2c. 長期戦（エリート・ボス・心臓：残敵HP >= 65）における主力カードの未プレイ焼却損失・完全火力枯渇防止
    // True Grit+ / Burning Pact / Second Wind / Fiend Fire 等で基本 Strike/Defend や通常カードを圧縮するのは一切阻害せず（ペナルティ 0）、
    // 未プレイの POWER・未プレイの Disarm・核となる主力打点/脆弱源を丸焼きにする悪手だけをピンポイントで抑止する
    if (totalEnemyHp >= 65) {
        const double remScale = std::min(2.0, static_cast<double>(totalEnemyHp) / 100.0) * w.card_burn_protect_scale;
        const bool hasCorruption = bc.player.hasStatus<PlayerStatus::CORRUPTION>();

        int curMonsterPermStrSum = 0;
        int curMonsterArtifactSum = 0;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (!m.isDeadOrEscaped() && !m.isHalfDead()) {
                curMonsterPermStrSum += m.strength + m.getStatus<MonsterStatus::SHACKLED>();
                curMonsterArtifactSum += m.artifact;
            }
        }
        const bool disarmTookEffect =
            (curMonsterPermStrSum < root.monsterPermStrSum) ||
            (curMonsterArtifactSum < root.monsterArtifactSum);

        const int exSz = static_cast<int>(bc.cards.exhaustPile.size());
        for (int i = std::max(0, root.exhaustSize); i < exSz; ++i) {
            const auto &c = bc.cards.exhaustPile[i];
            const auto ctype = c.getType();
            if (ctype == CardType::POWER) {
                // パワーは通常プレイでは exhaustPile に入らないため 100% 未プレイ焼却
                switch (c.id) {
                    case CardId::DEMON_FORM:
                    case CardId::CORRUPTION:
                    case CardId::BARRICADE:
                    case CardId::ECHO_FORM:
                    case CardId::WRAITH_FORM:
                    case CardId::DEVA_FORM:
                        score -= 70.0 * remScale;
                        break;
                    case CardId::FEEL_NO_PAIN:
                    case CardId::DARK_EMBRACE:
                    case CardId::INFLAME:
                    case CardId::EVOLVE:
                    case CardId::METALLICIZE:
                    case CardId::JUGGERNAUT:
                    case CardId::RUPTURE:
                        score -= 42.0 * remScale;
                        break;
                    default:
                        score -= 18.0 * remScale;
                        break;
                }
            } else if (ctype == CardType::ATTACK) {
                // Strike や一般コモン攻撃の圧縮廃棄は一切罰しない（default は 0）
                switch (c.id) {
                    case CardId::WHIRLWIND:
                    case CardId::BASH:
                    case CardId::IMMOLATE:
                    case CardId::UPPERCUT:
                    case CardId::HEAVY_BLADE:
                    case CardId::BLUDGEON:
                    case CardId::RAMPAGE:
                    case CardId::SEARING_BLOW:
                        score -= 24.0 * remScale;
                        break;
                    default:
                        break;
                }
            } else if (ctype == CardType::SKILL) {
                if (c.id == CardId::DISARM) {
                    if (!disarmTookEffect) {
                        score -= 50.0 * remScale;
                    }
                } else if (!hasCorruption) {
                    const bool isPyramidCleaner =
                        hasPyramid && !hasMedKit &&
                        (c.id == CardId::TRUE_GRIT || c.id == CardId::BURNING_PACT);
                    if (c.id == CardId::SPOT_WEAKNESS || c.id == CardId::ENTRENCH ||
                        c.id == CardId::SECOND_WIND || isPyramidCleaner ||
                        (cfg.is_heart && c.id == CardId::FLAME_BARRIER) ||
                        (c.id == CardId::LIMIT_BREAK && c.isUpgraded())) {
                        score -= 24.0 * remScale;
                    }
                } else {
                    // Corruption 発動中にドロー効果のない純ブロック札を被ダメ 0 ターンにタダだから空撃ちして枯渇させるのを微調整で抑止
                    // （実際に 1 点でもダメージ/Beat of Death を防ぐか Barricade があれば実利 +12〜+300 点が大きく上回るため自然にプレイされる）
                    if (!bc.player.hasStatus<PlayerStatus::BARRICADE>() &&
                        !bc.player.hasRelic<RelicId::CALIPERS>()) {
                        switch (c.id) {
                            case CardId::IMPERVIOUS:
                            case CardId::PANIC_BUTTON:
                                score -= 7.0;
                                break;
                            case CardId::DEFEND_RED:
                            case CardId::POWER_THROUGH:
                            case CardId::FLAME_BARRIER:
                            case CardId::GHOSTLY_ARMOR:
                                score -= 3.2;
                                break;
                            default:
                                break;
                        }
                    }
                }
            }
        }

        // 敵残 HP がまだ 80 以上あるのに生存デッキ全体の攻撃カードが 1 枚以下に全滅する真の火力詰みだけ防止
        if (totalEnemyHp >= 80 && root.liveAttacks >= 2) {
            int curLiveAttacks = 0;
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                if (bc.cards.hand[i].getType() == CardType::ATTACK) ++curLiveAttacks;
            }
            for (const auto &c : bc.cards.drawPile) {
                if (c.getType() == CardType::ATTACK) ++curLiveAttacks;
            }
            for (const auto &c : bc.cards.discardPile) {
                if (c.getType() == CardType::ATTACK) ++curLiveAttacks;
            }
            if (curLiveAttacks < 2) {
                score -= (2 - curLiveAttacks) * 35.0 * remScale;
            }
        }
    }

    // 3. ターン途中での評価時は未軽減の被ダメージ見込みを減点し、ターン内一時バフも加点する
    if (midTurn) {
        const int incoming = calcTotalIncomingDamage(bc);
        const int unblocked = std::max(0, incoming - bc.player.block);
        score -= unblocked * 11.5 * w.midturn_unblocked_scale;
        // エナジー残余は少しだけ加点（同点ならまだ動ける盤面を優先）
        score += bc.player.energy * 1.5;

        // ターン途中限定の攻撃/防御バフ（Flex / Double Tap / Vigor 等）は
        // 手札に恩恵を受ける使用可能カードが残っている間だけ加点し、
        // 1手目のビーム枝刈りで攻撃カードより先に落ちるのを防ぐ
        // （ターン終了時 midTurn=false では加点されないため最終評価にはバイアスを与えない）
        int playableAttacks = 0;
        int playableSkills = 0;
        int playablePowers = 0;
        if (bc.isCardPlayAllowed()) {
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                const auto &c = bc.cards.hand[i];
                if (!c.canUseOnAnyTarget(bc)) {
                    continue;
                }
                const auto ctype = c.getType();
                if (ctype == CardType::ATTACK) {
                    ++playableAttacks;
                } else if (ctype == CardType::SKILL) {
                    ++playableSkills;
                } else if (ctype == CardType::POWER) {
                    ++playablePowers;
                }
            }
        }
        if (playableAttacks > 0) {
            const int atkFactor = std::min(playableAttacks, 3);
            const int tempStr = bc.player.getStatus<PlayerStatus::LOSE_STRENGTH>();
            if (tempStr > 0) {
                score += tempStr * atkFactor * 1.8;
            }
            const int vigor = bc.player.getStatus<PlayerStatus::VIGOR>();
            if (vigor > 0) {
                score += vigor * 1.2;
            }
            const int dblTap = bc.player.getStatus<PlayerStatus::DOUBLE_TAP>();
            if (dblTap > 0) {
                score += std::min(dblTap, playableAttacks) * 10.0;
            }
            const int freeAtk = bc.player.getStatus<PlayerStatus::FREE_ATTACK_POWER>();
            if (freeAtk > 0) {
                score += std::min(freeAtk, playableAttacks) * 6.0;
            }
            if (bc.player.hasStatus<PlayerStatus::PEN_NIB>()) {
                score += 7.0;
            }
        }
        if (playableSkills > 0) {
            const int skillFactor = std::min(playableSkills, 3);
            const int tempDex = bc.player.getStatus<PlayerStatus::LOSE_DEXTERITY>();
            if (tempDex > 0) {
                score += tempDex * skillFactor * 1.5;
            }
            const int burst = bc.player.getStatus<PlayerStatus::BURST>();
            if (burst > 0) {
                score += std::min(burst, playableSkills) * 9.0;
            }
        }
        if (playablePowers > 0) {
            const int amp = bc.player.getStatus<PlayerStatus::AMPLIFY>();
            if (amp > 0) {
                score += std::min(amp, playablePowers) * 10.0;
            }
        }
        const int dup = bc.player.getStatus<PlayerStatus::DUPLICATION>();
        const int totalPlayable = playableAttacks + playableSkills + playablePowers;
        if (dup > 0 && totalPlayable > 0) {
            score += std::min(dup, totalPlayable) * 10.0;
        }
    }

    // 4. プレイヤーの永続スケーリング・パワー価値（短期探索の近視眼を防ぐ）
    // ※ 戦闘終了時に消滅するバフ群が「残っている敵の脅威」を上回って敵をわざと殺さず無限にバフを稼ぐ
    //    報酬ハッキング（Demon Form 筋力ファーミング等）を起こさないよう、残敵脅威に応じた上限キャップを設ける
    const int permStr = std::clamp(bc.player.strength - bc.player.getStatus<PlayerStatus::LOSE_STRENGTH>(), -20, 20);
    const int permDex = std::clamp(bc.player.dexterity - bc.player.getStatus<PlayerStatus::LOSE_DEXTERITY>(), -20, 20);
    double buffScore = 0.0;
    buffScore += (permStr * 9.0 + permDex * 8.0) * w.player_str_dex_scale;

    const bool activeCorruption = bc.player.hasStatus<PlayerStatus::CORRUPTION>();
    double powerScore = 0.0;
    powerScore += bc.player.getStatus<PlayerStatus::METALLICIZE>() * 7.0;
    powerScore += bc.player.getStatus<PlayerStatus::PLATED_ARMOR>() * 6.5;
    powerScore += bc.player.getStatus<PlayerStatus::DEMON_FORM>() * 26.0;
    powerScore += bc.player.getStatus<PlayerStatus::FEEL_NO_PAIN>() * ((activeCorruption || cfg.is_heart) ? 17.0 : 11.0);
    powerScore += bc.player.getStatus<PlayerStatus::DARK_EMBRACE>() * (activeCorruption ? 44.0 : 20.0);
    powerScore += bc.player.getStatus<PlayerStatus::EVOLVE>() * (cfg.is_heart ? 26.0 : 14.0);
    powerScore += bc.player.getStatus<PlayerStatus::FIRE_BREATHING>() * 7.0;
    powerScore += bc.player.getStatus<PlayerStatus::JUGGERNAUT>() * 9.0;
    powerScore += bc.player.getStatus<PlayerStatus::BRUTALITY>() * 14.0;
    powerScore += bc.player.getStatus<PlayerStatus::COMBUST>() * 8.0;
    powerScore += bc.player.getStatus<PlayerStatus::RUPTURE>() * 10.0;
    powerScore += bc.player.getStatus<PlayerStatus::BUFFER>() * 18.0;
    powerScore += bc.player.getStatus<PlayerStatus::INTANGIBLE>() * 25.0;
    powerScore += bc.player.artifact * 7.0;

    if (bc.player.hasStatus<PlayerStatus::BARRICADE>()) {
        powerScore += 28.0 + std::min(bc.player.block, 60) * 1.2;
    }
    if (bc.player.hasStatus<PlayerStatus::CORRUPTION>()) {
        powerScore += 28.0;
    }
    buffScore += powerScore * w.player_power_scale;
    const double maxBuffCredit = (enemyThreat * 0.85 + 45.0) * w.buff_cap_scale;
    score += std::min(buffScore, maxBuffCredit);

    // プレイヤーへのデバフ減点（No Block は次ターン防御不能の重大リスク）
    double playerDebuffPen = 0.0;
    playerDebuffPen += std::min(bc.player.getStatus<PlayerStatus::VULNERABLE>(), 4) * 5.0;
    playerDebuffPen += std::min(bc.player.getStatus<PlayerStatus::WEAK>(), 4) * 4.5;
    playerDebuffPen += std::min(bc.player.getStatus<PlayerStatus::FRAIL>(), 4) * 4.5;
    if (bc.player.hasStatus<PlayerStatus::NO_BLOCK>()) {
        playerDebuffPen += std::min(bc.player.getStatus<PlayerStatus::NO_BLOCK>(), 3) * 35.0;
    }
    score -= playerDebuffPen * w.player_debuff_scale;

    // ポーション温存価値
    score += potionScore;

    return score;
}

namespace detail {

struct BeamNode {
    BattleContext bc;
    double score = -1e18;
    double carryPenalty = 0.0; // ルートターンでの一時ポーション空飲み等の確定減点を先読み葉まで伝播
    std::vector<std::string> pv; // 最初のターンの読み筋のみ記録
};

// 単一ターン（現在のターンの終了まで、または勝利/敗北まで）をビームサーチで展開し、
// ターン終了後の上位候補盤面（＋途中勝利盤面）を返す
inline std::vector<BeamNode> expandSingleTurn(
    const BeamNode &startNode,
    const RootResources &root,
    const CombatSearchConfig &cfg,
    bool recordPv,
    std::int64_t &nodesExpanded
) {
    std::vector<BeamNode> finished;
    if (startNode.bc.outcome != Outcome::UNDECIDED) {
        BeamNode done = startNode;
        done.score = evaluateBattleState(done.bc, root, cfg, false) - done.carryPenalty;
        finished.push_back(std::move(done));
        return finished;
    }

    const int startTurn = startNode.bc.turn;
    std::vector<BeamNode> frontier;
    frontier.push_back(startNode);
    std::unordered_set<std::uint64_t> visitedTurnStates;
    visitedTurnStates.reserve(256);
    visitedTurnStates.insert(hashBattleState(startNode.bc));

    for (int depth = 0; depth < cfg.max_actions_per_turn && !frontier.empty(); ++depth) {
        std::vector<BeamNode> nextFrontier;
        nextFrontier.reserve(frontier.size() * 6);

        for (const auto &node : frontier) {
            const auto actions = enumerateBattleActions(node.bc);
            if (actions.empty()) {
                continue;
            }

            const bool isCardSelect = (node.bc.inputState == InputState::CARD_SELECT);
            const bool forceFlexFirst = !isCardSelect && canSafelyForceFlexBeforeAttack(node.bc);
            std::vector<BeamNode> selectChildren;
            if (isCardSelect) {
                selectChildren.reserve(actions.size());
            }

            for (const auto &act : actions) {
                if (forceFlexFirst && isAttackDominatedByFlex(node.bc, act)) {
                    continue;
                }
                BeamNode child;
                child.bc = node.bc;
                child.carryPenalty = node.carryPenalty;
                if (startTurn == root.turn &&
                    act.getActionType() == search::ActionType::END_TURN &&
                    countPotions(node.bc) < root.potions) {
                    // ルートターンに Flex Potion / Speed Potion を飲んだのに与ダメ0/ブロック増加0のままターン終了する空飲みを厳密排除
                    int curEnemyHpBlk = 0;
                    for (int mIdx = 0; mIdx < node.bc.monsters.monsterCount; ++mIdx) {
                        const auto &m = node.bc.monsters.arr[mIdx];
                        if (!m.isDeadOrEscaped() && !m.isHalfDead()) {
                            curEnemyHpBlk += m.curHp + m.block;
                        }
                    }
                    const bool wastedFlexPotion =
                        node.bc.player.getStatus<PlayerStatus::LOSE_STRENGTH>() > root.tempStr &&
                        curEnemyHpBlk >= root.enemyHpBlockSum;
                    const bool wastedSpeedPotion =
                        node.bc.player.getStatus<PlayerStatus::LOSE_DEXTERITY>() > root.tempDex &&
                        node.bc.player.block <= root.block;
                    if (wastedFlexPotion || wastedSpeedPotion) {
                        child.carryPenalty += 500.0;
                    }
                }
                if (recordPv && node.pv.size() < 6) {
                    child.pv = node.pv;
                    child.pv.push_back(describeBattleAction(node.bc, act));
                }
                act.execute(child.bc);
                ++nodesExpanded;

                if (child.bc.outcome != Outcome::UNDECIDED ||
                    child.bc.turn != startTurn ||
                    act.getActionType() == search::ActionType::END_TURN) {
                    child.score = evaluateBattleState(child.bc, root, cfg, false) - child.carryPenalty;
                    finished.push_back(std::move(child));
                    continue;
                }

                if (isCardSelect) {
                    child.score = evaluateBattleState(child.bc, root, cfg, true) - child.carryPenalty;
                    selectChildren.push_back(std::move(child));
                } else {
                    const std::uint64_t h = hashBattleState(child.bc, false);
                    if (visitedTurnStates.insert(h).second) {
                        child.score = evaluateBattleState(child.bc, root, cfg, true) - child.carryPenalty;
                        nextFrontier.push_back(std::move(child));
                    }
                }
            }

            // CARD_SELECT（Headbutt / Seek 等）の大量分岐がターン内ビーム枠を食い潰さないよう、
            // 1 つの選択ノードから次階層へ送る候補は上位 2 件（異なるトップカード）までに制限する。
            // 山札トップ配置系（Headbutt / Warcry）は今ターン盤面スコアが全候補で同点になるため、
            // トップカードのレア度・強化状況でタイブレークして強カード（Reaper 等）を取りこぼさない。
            if (isCardSelect && !selectChildren.empty()) {
                constexpr int kMaxSelectFanout = 2;
                auto selectRank = [](const BeamNode &n) {
                    double s = n.score;
                    if (!n.bc.cards.drawPile.empty()) {
                        s += scoreCardQuality(n.bc.cards.drawPile.back()) * 0.25;
                    }
                    return s;
                };
                std::sort(
                    selectChildren.begin(),
                    selectChildren.end(),
                    [&](const BeamNode &a, const BeamNode &b) { return selectRank(a) > selectRank(b); }
                );
                int pushed = 0;
                for (auto &sc : selectChildren) {
                    const std::uint64_t h = hashBattleState(sc.bc, true);
                    if (visitedTurnStates.insert(h).second) {
                        nextFrontier.push_back(std::move(sc));
                        if (++pushed >= kMaxSelectFanout) {
                            break;
                        }
                    }
                }
            }
        }

        if (static_cast<int>(nextFrontier.size()) > cfg.intra_turn_beam) {
            std::partial_sort(
                nextFrontier.begin(),
                nextFrontier.begin() + cfg.intra_turn_beam,
                nextFrontier.end(),
                [](const BeamNode &a, const BeamNode &b) { return a.score > b.score; }
            );
            nextFrontier.resize(cfg.intra_turn_beam);
        }
        frontier = std::move(nextFrontier);
    }

    // 最大行動数に達したフロンティアがあれば強制ターン終了で評価
    for (auto &node : frontier) {
        if (node.bc.outcome == Outcome::UNDECIDED && node.bc.inputState == InputState::PLAYER_NORMAL) {
            search::Action(search::ActionType::END_TURN).execute(node.bc);
            ++nodesExpanded;
        }
        node.score = evaluateBattleState(node.bc, root, cfg, false) - node.carryPenalty;
        finished.push_back(std::move(node));
    }

    if (finished.empty()) {
        BeamNode fallback = startNode;
        fallback.score = evaluateBattleState(fallback.bc, root, cfg, false) - fallback.carryPenalty;
        finished.push_back(std::move(fallback));
    }

    // 終了盤面をスコア降順で上位 inter_turn_beam 件に絞る（重複排除あり）
    // 同点時は山札トップのカード質（Headbutt 等の成果）を微小タイブレークにする
    auto endRank = [](const BeamNode &n) {
        double s = n.score;
        if (n.bc.outcome == Outcome::UNDECIDED && !n.bc.cards.drawPile.empty()) {
            s += scoreCardQuality(n.bc.cards.drawPile.back()) * 0.05;
        }
        return s;
    };
    std::sort(finished.begin(), finished.end(),
              [&](const BeamNode &a, const BeamNode &b) { return endRank(a) > endRank(b); });

    std::vector<BeamNode> pruned;
    pruned.reserve(cfg.inter_turn_beam);
    std::unordered_set<std::uint64_t> seenEnd;
    for (auto &n : finished) {
        const std::uint64_t h = hashBattleState(n.bc, false);
        if (seenEnd.insert(h).second) {
            pruned.push_back(std::move(n));
            if (static_cast<int>(pruned.size()) >= cfg.inter_turn_beam) {
                break;
            }
        }
    }
    return pruned;
}

// あるルート手適用後の盤面から、複数ターン先読みして最良結果を得る
struct SubtreeOutcome {
    double bestScore = -1e18;
    int finalHp = 0;
    bool won = false;
    bool lethalThisTurn = false;
    std::vector<std::string> pv;
    BattleContext leafBc;
};

inline SubtreeOutcome evaluateSubtreeMultiTurn(
    const BattleContext &afterFirstAction,
    const std::string &firstActionLabel,
    bool firstActionEndedTurn,
    int rootTurn,
    int rootEnergy,
    const RootResources &root,
    const CombatSearchConfig &cfg,
    bool recordPv,
    std::int64_t &nodesExpanded
) {
    SubtreeOutcome res;

    // 1 手目で即終了した場合
    if (afterFirstAction.outcome != Outcome::UNDECIDED) {
        res.bestScore = evaluateBattleState(afterFirstAction, root, cfg, false);
        res.finalHp = afterFirstAction.player.curHp;
        res.won = (afterFirstAction.outcome == Outcome::PLAYER_VICTORY);
        res.lethalThisTurn = res.won && (afterFirstAction.turn == rootTurn);
        res.leafBc = afterFirstAction;
        if (recordPv) {
            res.pv.push_back(firstActionLabel);
        }
        return res;
    }

    std::vector<BeamNode> currentBeam;
    BeamNode initNode;
    initNode.bc = afterFirstAction;
    if (recordPv) {
        initNode.pv.push_back(firstActionLabel);
    }

    if (firstActionEndedTurn || afterFirstAction.turn != rootTurn) {
        initNode.score = evaluateBattleState(initNode.bc, root, cfg, false);
        currentBeam.push_back(std::move(initNode));
    } else {
        // まず現在ターンの残りを展開
        // 0 コスト手（Flex 等）やエナジー増加手は残り探索空間が広いため、
        // 1 コスト手よりビーム枠が希釈されないよう初ターンの保持幅を少し広げる
        CombatSearchConfig firstTurnCfg = cfg;
        if (afterFirstAction.player.energy >= rootEnergy) {
            firstTurnCfg.inter_turn_beam = cfg.inter_turn_beam + 2;
        }
        currentBeam = expandSingleTurn(initNode, root, firstTurnCfg, recordPv, nodesExpanded);
    }

    // 今ターン中にリーサルできる手があるかチェック
    for (const auto &n : currentBeam) {
        if (n.bc.outcome == Outcome::PLAYER_VICTORY && n.bc.turn == rootTurn) {
            res.lethalThisTurn = true;
            break;
        }
    }

    // 追加の先読みターンを展開（スケーリング・次ターン防御・連続ターン決着を評価）
    // 単体のエリート・ボス戦（Lagavulin睡眠->起床->Siphon Soul、Champ 50%激怒->処刑、Hexaghost、Heart 3T周期など）は
    // ターゲット分岐が1体のみで軽量なため、lookahead>=2 指定時は自動的に 3 ターン先読みへ深掘りしてホライゾン効果を防ぐ
    int effectiveLookahead = cfg.lookahead_turns;
    if (cfg.lookahead_turns >= 2 && (cfg.is_elite || cfg.is_boss || cfg.is_heart)) {
        int aliveNow = 0;
        for (int mIdx = 0; mIdx < afterFirstAction.monsters.monsterCount; ++mIdx) {
            const auto &mon = afterFirstAction.monsters.arr[mIdx];
            if (!mon.isDeadOrEscaped() && !mon.isHalfDead()) {
                ++aliveNow;
            }
        }
        if (aliveNow <= 1) {
            effectiveLookahead = std::max(effectiveLookahead, 3);
        }
    }

    for (int t = 0; t < effectiveLookahead; ++t) {
        std::vector<BeamNode> nextBeam;
        for (const auto &n : currentBeam) {
            if (n.bc.outcome != Outcome::UNDECIDED) {
                nextBeam.push_back(n);
                continue;
            }
            // 先読み2ターン目以降はビーム幅をやや絞って高速化
            CombatSearchConfig subCfg = cfg;
            subCfg.intra_turn_beam = std::max(6, cfg.intra_turn_beam / 2);
            subCfg.inter_turn_beam = std::max(2, cfg.inter_turn_beam / 2);
            auto expanded = expandSingleTurn(n, root, subCfg, false, nodesExpanded);
            for (auto &e : expanded) {
                // PV は初ターンのものを引き継ぐ
                if (recordPv) {
                    e.pv = n.pv;
                }
                nextBeam.push_back(std::move(e));
            }
        }
        if (nextBeam.empty()) {
            break;
        }
        std::sort(nextBeam.begin(), nextBeam.end(),
                  [](const BeamNode &a, const BeamNode &b) { return a.score > b.score; });
        if (static_cast<int>(nextBeam.size()) > cfg.inter_turn_beam) {
            nextBeam.resize(cfg.inter_turn_beam);
        }
        currentBeam = std::move(nextBeam);
    }

    const auto &best = currentBeam.front();
    res.bestScore = best.score;
    res.finalHp = best.bc.player.curHp;
    res.won = (best.bc.outcome == Outcome::PLAYER_VICTORY);
    res.pv = best.pv;
    res.leafBc = best.bc;
    return res;
}

}  // namespace detail

// メインエントリ：不完全情報・複数ターン先読み戦闘探索を実行する
inline CombatSearchResult searchBattleDeterminized(
    const BattleContext &rootBc,
    const CombatSearchConfig &rawCfg
) {
    CombatSearchConfig cfg = rawCfg;
    if (cfg.is_heart && cfg.allow_heart_budget_boost) {
        // 最終決戦である F56 心臓戦（1ランに最大1戦のみ）は探索予算を引き上げて 3T 周期読みの精度を最大化する
        cfg.determinizations = std::max(cfg.determinizations, 8);
        cfg.lookahead_turns = std::max(cfg.lookahead_turns, 3);
        cfg.intra_turn_beam = std::max(cfg.intra_turn_beam, 24);
        cfg.inter_turn_beam = std::max(cfg.inter_turn_beam, 5);
    }
    CombatSearchResult result;
    result.determinizations = std::max(1, cfg.determinizations);

    const auto rootActions = enumerateBattleActions(rootBc);
    if (rootActions.empty()) {
        return result;
    }

    // 合法手が 1 つだけ（例: End Turn のみ）なら探索不要で即返却
    if (rootActions.size() == 1) {
        CandidateEval ce;
        ce.action_index = 0;
        ce.bits = rootActions[0].bits;
        ce.kind = battleActionKind(rootActions[0]);
        if (rootActions[0].getActionType() == search::ActionType::CARD ||
            rootActions[0].getActionType() == search::ActionType::POTION) {
            ce.source_idx = rootActions[0].getSourceIdx();
            ce.target_idx = rootActions[0].getTargetIdx();
        }
        ce.label = describeBattleAction(rootBc, rootActions[0]);
        ce.expected_hp = static_cast<double>(rootBc.player.curHp);
        ce.is_elite = cfg.is_elite;
        ce.is_boss = cfg.is_boss;
        ce.is_heart = cfg.is_heart;
        ce.sample_pv = {ce.label};
        result.candidates.push_back(std::move(ce));
        result.best_action_index = 0;
        return result;
    }

    const int numActions = static_cast<int>(rootActions.size());
    int rootLiveAttacks = 0;
    for (int i = 0; i < rootBc.cards.cardsInHand; ++i) {
        if (rootBc.cards.hand[i].getType() == CardType::ATTACK) ++rootLiveAttacks;
    }
    for (const auto &c : rootBc.cards.drawPile) {
        if (c.getType() == CardType::ATTACK) ++rootLiveAttacks;
    }
    for (const auto &c : rootBc.cards.discardPile) {
        if (c.getType() == CardType::ATTACK) ++rootLiveAttacks;
    }
    int rootMonsterPermStrSum = 0;
    int rootMonsterArtifactSum = 0;
    int rootEnemyHpBlockSum = 0;
    int rootAliveMonsters = 0;
    for (int i = 0; i < rootBc.monsters.monsterCount; ++i) {
        const auto &m = rootBc.monsters.arr[i];
        if (!m.isDeadOrEscaped() && !m.isHalfDead()) {
            ++rootAliveMonsters;
            rootMonsterPermStrSum += m.strength + m.getStatus<MonsterStatus::SHACKLED>();
            rootMonsterArtifactSum += m.artifact;
            rootEnemyHpBlockSum += m.curHp + m.block;
        }
    }
    const RootResources root{
        rootBc.turn,
        rootBc.player.curHp,
        rootBc.player.block,
        countPotions(rootBc),
        countFairyPotions(rootBc),
        rootBc.player.hasRelic<RelicId::LIZARD_TAIL>(),
        static_cast<int>(rootBc.cards.exhaustPile.size()),
        rootLiveAttacks,
        rootMonsterPermStrSum,
        rootMonsterArtifactSum,
        rootEnemyHpBlockSum,
        rootBc.player.getStatus<PlayerStatus::LOSE_STRENGTH>(),
        rootBc.player.getStatus<PlayerStatus::LOSE_DEXTERITY>(),
        rootAliveMonsters,
    };
    const int rootTurn = rootBc.turn;

    result.candidates.resize(numActions);
    for (int i = 0; i < numActions; ++i) {
        auto &ce = result.candidates[i];
        ce.action_index = i;
        ce.bits = rootActions[i].bits;
        ce.kind = battleActionKind(rootActions[i]);
        if (rootActions[i].getActionType() == search::ActionType::CARD ||
            rootActions[i].getActionType() == search::ActionType::POTION) {
            ce.source_idx = rootActions[i].getSourceIdx();
            ce.target_idx = rootActions[i].getTargetIdx();
        }
        ce.label = describeBattleAction(rootBc, rootActions[i]);
        ce.is_elite = cfg.is_elite;
        ce.is_boss = cfg.is_boss;
        ce.is_heart = cfg.is_heart;
        ce.sample_leaves.reserve(std::min(std::max(1, result.determinizations), 3));
    }

    std::mt19937_64 masterRng(cfg.rng_seed);
    std::vector<double> bestWorldScore(numActions, -1e18);

    const int D = result.determinizations;
    for (int w = 0; w < D; ++w) {
        BattleContext worldBc = rootBc;
        determinizeBattleContext(worldBc, masterRng());

        for (int i = 0; i < numActions; ++i) {
            const auto &act = rootActions[i];
            BattleContext after = worldBc;
            act.execute(after);
            ++result.nodes_expanded;

            const bool endedTurn = (act.getActionType() == search::ActionType::END_TURN);
            const auto sub = detail::evaluateSubtreeMultiTurn(
                after,
                result.candidates[i].label,
                endedTurn,
                rootTurn,
                worldBc.player.energy,
                root,
                cfg,
                true,
                result.nodes_expanded
            );

            auto &ce = result.candidates[i];
            ce.mean_score += sub.bestScore;
            ce.expected_hp += static_cast<double>(sub.finalHp);
            ce.expected_damage += static_cast<double>(std::max(0, root.hp - sub.finalHp));
            ce.win_rate += sub.won ? 1.0 : 0.0;
            ce.lethal_rate += sub.lethalThisTurn ? 1.0 : 0.0;
            if (w < 3) {
                ce.sample_leaves.push_back(sub.leafBc);
            }

            if (w == 0 || sub.bestScore > bestWorldScore[i]) {
                bestWorldScore[i] = sub.bestScore;
                ce.sample_pv = sub.pv;
            }
        }
    }

    const double invD = 1.0 / static_cast<double>(D);
    for (auto &ce : result.candidates) {
        ce.mean_score *= invD;
        ce.expected_hp *= invD;
        ce.expected_damage *= invD;
        ce.win_rate *= invD;
        ce.lethal_rate *= invD;
    }

    // 安全に 0 コスト Flex を先行できる盤面では、2 ターン先リシャッフルの乱数ノイズで
    // 攻撃カード先行（完全下位互換）が Flex 先行を逆転しないよう上限クランプする
    if (canSafelyForceFlexBeforeAttack(rootBc)) {
        double bestFlexScore = -1e18;
        bool hasFlexCand = false;
        for (int i = 0; i < numActions; ++i) {
            const auto &act = rootActions[i];
            if (act.getActionType() == search::ActionType::CARD) {
                const int hIdx = act.getSourceIdx();
                if (hIdx >= 0 && hIdx < rootBc.cards.cardsInHand &&
                    rootBc.cards.hand[hIdx].id == CardId::FLEX) {
                    bestFlexScore = std::max(bestFlexScore, result.candidates[i].mean_score);
                    hasFlexCand = true;
                }
            }
        }
        if (hasFlexCand) {
            for (int i = 0; i < numActions; ++i) {
                if (isAttackDominatedByFlex(rootBc, rootActions[i]) &&
                    result.candidates[i].mean_score >= bestFlexScore) {
                    result.candidates[i].mean_score = bestFlexScore - 0.01;
                }
            }
        }
    }

    std::stable_sort(result.candidates.begin(), result.candidates.end(),
                     [](const CandidateEval &a, const CandidateEval &b) {
                         if (std::abs(a.mean_score - b.mean_score) > 1e-6) {
                             return a.mean_score > b.mean_score;
                         }
                         return false;
                     });

    result.best_action_index = result.candidates.front().action_index;
    return result;
}

}  // namespace spire
