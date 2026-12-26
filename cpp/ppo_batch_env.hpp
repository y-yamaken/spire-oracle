// SpireNet / AlphaDefect 型 End-to-End Actor-Critic (PPO) 向け
// C++ 並列ベクタ環境 (BatchSpireEnv) & Pointer-Style リッチ特徴フレームエンコーダ
//
// 特徴:
// 1. 固定トークン座標系 [GLOBAL(0), BOSS(1), CARDS(2..65), RELICS(66..89), POTIONS(90..94), MONSTERS(95..100), OPTIONS(101..117)]
//    と各合法手の Pointer インデックス (act_src_tok, act_dst_tok) をゼロアロケーションで直接 NumPy 配列へ書き出す。
// 2. ドメイン計算特徴 (16段 Map DAG DP、閉形式5枚ドロー超幾何事故確率、デッキ所持枚数クロス、手札バフ先行 Producer フラグ、
//    レリック発火直前フラグ、A20H 3鍵物理制約マスク) を C++ ネイティブで厳密算出する。
// 3. 学習専用の非対称山札順情報 priv_draw_order[24] を出力し、本番評価・実機推論時 (include_privileged=false) は物理的に -1 マスクする。
// 4. AUTO_SINGLE (合法手1つの自明フレーム自動送り)、3成分ポテンシャル報酬 (R_WIN, R_PROG, R_SURV)、
//    Macro/Micro 分離 GAE 用の combat_id、および C++ スレッド並列 ExIt 戦闘探索教師分布生成を提供する。

#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace spire::ppo {

namespace py = pybind11;
using namespace sts;

// 固定トークン座標系定数 (TOTAL_TOKENS = 118)
static constexpr int kTokGlobal = 0;
static constexpr int kTokBoss = 1;
static constexpr int kTokCardBase = 2;
static constexpr int kMaxCards = 64;        // 2..65
static constexpr int kTokRelicBase = 66;
static constexpr int kMaxRelics = 24;       // 66..89
static constexpr int kTokPotionBase = 90;
static constexpr int kMaxPotions = 5;       // 90..94
static constexpr int kTokMonsterBase = 95;
static constexpr int kMaxMonsters = 6;      // 95..100
static constexpr int kTokOptionBase = 101;
static constexpr int kMaxOptions = 17;      // 101..117
static constexpr int kTotalTokens = 118;

static constexpr int kMaxActions = 64;
static constexpr int kPrivDrawK = 24;

// 各エンティティの特徴次元
static constexpr int kCondDim = 4;
static constexpr int kGlobalDim = 64;
static constexpr int kCardFeatDim = 16;
static constexpr int kRelicFeatDim = 4;
static constexpr int kPotionFeatDim = 4;
static constexpr int kMonsterFeatDim = 16;
static constexpr int kOptionFeatDim = 20;
static constexpr int kActFeatDim = 8;

// カードゾーン定義 (0..7)
enum CardZoneId : std::int64_t {
    ZONE_PAD = 0,
    ZONE_MASTER_DECK = 1,
    ZONE_HAND = 2,
    ZONE_DRAW = 3,
    ZONE_DISCARD = 4,
    ZONE_EXHAUST = 5,
    ZONE_ACTIVE_POWER = 6,
    ZONE_OFFER_CHOICE = 7,
};

// 行動動詞 (Verb) 定義 (0..18)
enum ActionVerbId : std::int64_t {
    VERB_PAD = 0,
    VERB_PLAY_CARD = 1,
    VERB_USE_POTION = 2,
    VERB_END_TURN = 3,
    VERB_COMBAT_SELECT = 4,
    VERB_MAP_MOVE = 5,
    VERB_REWARD_PICK_CARD = 6,
    VERB_REWARD_GOLD = 7,
    VERB_REWARD_RELIC = 8,
    VERB_REWARD_POTION = 9,
    VERB_REWARD_KEY = 10,
    VERB_SKIP_PROCEED = 11,
    VERB_BOSS_RELIC = 12,
    VERB_REST_ACTION = 13,
    VERB_SHOP_BUY_CARD = 14,
    VERB_SHOP_BUY_RELIC = 15,
    VERB_SHOP_BUY_POTION = 16,
    VERB_SHOP_REMOVE = 17,
    VERB_EVENT_OPTION = 18,
    VERB_DECK_SELECT = 19,
};

// 画面種別整数 ID (StateEncoder.SCREEN_TO_ID と完全互換)
inline int screenStateToId(ScreenState s, bool inBattle) {
    if (inBattle) return 9;
    switch (s) {
        case ScreenState::EVENT_SCREEN: return 1;
        case ScreenState::REWARDS: return 2;
        case ScreenState::BOSS_RELIC_REWARDS: return 3;
        case ScreenState::CARD_SELECT: return 4;
        case ScreenState::MAP_SCREEN: return 5;
        case ScreenState::TREASURE_ROOM: return 6;
        case ScreenState::REST_ROOM: return 7;
        case ScreenState::SHOP_ROOM: return 8;
        case ScreenState::BATTLE: return 9;
        default: return 0;
    }
}

// 閉形式の超幾何分布 P(成功カード k 枚の母集団 N 枚から d=5 枚引いて 0 枚になる確率)
inline float hypergeomZeroProb(int N, int K, int draws = 5) {
    if (N <= 0 || draws <= 0) return 0.0f;
    if (K <= 0) return 1.0f;
    const int d = std::min(N, draws);
    if (N - K < d) return 0.0f;
    double p = 1.0;
    for (int i = 0; i < d; ++i) {
        p *= static_cast<double>(N - K - i) / static_cast<double>(N - i);
    }
    return static_cast<float>(std::clamp(p, 0.0, 1.0));
}

// 閉形式の超幾何分布 P(汚染カード K 枚の母集団 N 枚から d=5 枚引いて 2 枚以上引く事故確率)
inline float hypergeomAtLeastTwoProb(int N, int K, int draws = 5) {
    if (N <= 0 || K < 2 || draws < 2) return 0.0f;
    const int d = std::min(N, draws);
    const double p0 = static_cast<double>(hypergeomZeroProb(N, K, d));
    // P(X == 1) = K * C(N-K, d-1) / C(N, d)
    double p1 = 0.0;
    if (N - K >= d - 1) {
        double prod = static_cast<double>(d) * static_cast<double>(K) / static_cast<double>(N);
        for (int i = 0; i < d - 1; ++i) {
            prod *= static_cast<double>(N - K - i) / static_cast<double>(N - 1 - i);
        }
        p1 = prod;
    }
    return static_cast<float>(std::clamp(1.0 - p0 - p1, 0.0, 1.0));
}

// Map DAG DP 結果テーブル (15 x 7 ノード)
struct MapDpTable {
    bool valid = false;
    int maxElites[15][7]{};
    int maxRests[15][7]{};
    int maxShops[15][7]{};
    int distRest[15][7]{};
    bool canReachBurning[15][7]{};
};

inline MapDpTable computeMapDp(const GameContext &gc) {
    MapDpTable t;
    if (gc.map == nullptr) return t;
    t.valid = true;
    for (int y = 0; y < 15; ++y) {
        for (int x = 0; x < 7; ++x) {
            t.distRest[y][x] = 15;
        }
    }
    const int bx = gc.map->burningEliteX;
    const int by = gc.map->burningEliteY;

    for (int y = 14; y >= 0; --y) {
        for (int x = 0; x < 7; ++x) {
            const auto &node = gc.map->nodes[y][x];
            if (node.room == Room::NONE) continue;
            const int isE = (node.room == Room::ELITE) ? 1 : 0;
            const int isR = (node.room == Room::REST) ? 1 : 0;
            const int isS = (node.room == Room::SHOP) ? 1 : 0;
            const bool isB = (x == bx && y == by);
            if (y == 14 || node.edgeCount <= 0) {
                t.maxElites[y][x] = isE;
                t.maxRests[y][x] = isR;
                t.maxShops[y][x] = isS;
                t.distRest[y][x] = isR ? 0 : 15;
                t.canReachBurning[y][x] = isB;
            } else {
                int bestE = 0, bestR = 0, bestS = 0, bestD = 15;
                bool reachB = isB;
                for (int ei = 0; ei < node.edgeCount; ++ei) {
                    const int nx = node.edges[ei];
                    if (nx < 0 || nx >= 7) continue;
                    bestE = std::max(bestE, t.maxElites[y + 1][nx]);
                    bestR = std::max(bestR, t.maxRests[y + 1][nx]);
                    bestS = std::max(bestS, t.maxShops[y + 1][nx]);
                    bestD = std::min(bestD, t.distRest[y + 1][nx]);
                    reachB = reachB || t.canReachBurning[y + 1][nx];
                }
                t.maxElites[y][x] = isE + bestE;
                t.maxRests[y][x] = isR + bestR;
                t.maxShops[y][x] = isS + bestS;
                t.distRest[y][x] = isR ? 0 : std::min(15, 1 + bestD);
                t.canReachBurning[y][x] = reachB;
            }
        }
    }
    return t;
}

// 先行バフ・デバフ・スケーリング Producer カード判定 (dominated_and_power_first_v1 相当特徴)
inline bool isSetupProducerCard(CardId id) {
    switch (id) {
        case CardId::FLEX:
        case CardId::INFLAME:
        case CardId::SPOT_WEAKNESS:
        case CardId::LIMIT_BREAK:
        case CardId::DEMON_FORM:
        case CardId::CORRUPTION:
        case CardId::FEEL_NO_PAIN:
        case CardId::DARK_EMBRACE:
        case CardId::BARRICADE:
        case CardId::JUGGERNAUT:
        case CardId::RUPTURE:
        case CardId::EVOLVE:
        case CardId::BASH:
        case CardId::SHOCKWAVE:
        case CardId::UPPERCUT:
        case CardId::THUNDERCLAP:
        case CardId::INTIMIDATE:
        case CardId::DISARM:
        case CardId::DOUBLE_TAP:
        case CardId::BATTLE_TRANCE:
        case CardId::OFFERING:
        case CardId::SEEING_RED:
        case CardId::BLOODLETTING:
        case CardId::APOTHEOSIS:
            return true;
        default:
            return false;
    }
}

// ブロック獲得カードの簡易判定（超幾何ドロー事故率計算 & 戦術特徴用）
inline int estimateBaseCardBlock(CardId id, bool upg) {
    switch (id) {
        case CardId::DEFEND_RED: return upg ? 8 : 5;
        case CardId::SHRUG_IT_OFF: return upg ? 11 : 8;
        case CardId::TRUE_GRIT: return upg ? 9 : 7;
        case CardId::ARMAMENTS: return 5;
        case CardId::IRON_WAVE: return upg ? 7 : 5;
        case CardId::GHOSTLY_ARMOR: return upg ? 13 : 10;
        case CardId::FLAME_BARRIER: return upg ? 16 : 12;
        case CardId::POWER_THROUGH: return upg ? 20 : 15;
        case CardId::IMPERVIOUS: return upg ? 40 : 30;
        case CardId::SENTINEL: return upg ? 8 : 5;
        case CardId::SECOND_WIND: return upg ? 7 : 5;
        case CardId::ENTRENCH: return 10;
        case CardId::RAGE: return upg ? 5 : 3;
        case CardId::PANIC_BUTTON: return upg ? 40 : 30;
        case CardId::FINESSE: return upg ? 4 : 2;
        case CardId::GOOD_INSTINCTS: return upg ? 9 : 6;
        default: return 0;
    }
}

// レリック発火直前フラグ (PublicInputsV2 TriggerArmed 相当)
inline float isRelicTriggerArmed(RelicId id, int counter) {
    switch (id) {
        case RelicId::PEN_NIB: return (counter >= 9) ? 1.0f : 0.0f;
        case RelicId::NUNCHAKU: return (counter >= 9) ? 1.0f : 0.0f;
        case RelicId::INK_BOTTLE: return (counter >= 9) ? 1.0f : 0.0f;
        case RelicId::INCENSE_BURNER: return (counter == 5) ? 1.0f : 0.0f;
        case RelicId::HAPPY_FLOWER: return (counter == 2) ? 1.0f : 0.0f;
        case RelicId::SUNDIAL: return (counter == 2) ? 1.0f : 0.0f;
        case RelicId::ORNAMENTAL_FAN: return (counter == 2) ? 1.0f : 0.0f;
        case RelicId::KUNAI: return (counter == 2) ? 1.0f : 0.0f;
        case RelicId::SHURIKEN: return (counter == 2) ? 1.0f : 0.0f;
        case RelicId::LETTER_OPENER: return (counter == 2) ? 1.0f : 0.0f;
        default: return 0.0f;
    }
}

// 1 スロット分の書き込み先ポインタ束
struct FrameSlotPtrs {
    std::int64_t *cond;          // [4]
    float *global_feats;         // [64]
    std::int64_t *boss_id;       // [1]
    std::int64_t *card_ids;      // [64]
    std::int64_t *card_zones;    // [64]
    float *card_feats;           // [64 * 16]
    bool *card_mask;             // [64]
    std::int64_t *relic_ids;     // [24]
    float *relic_feats;          // [24 * 4]
    bool *relic_mask;            // [24]
    std::int64_t *potion_ids;    // [5]
    float *potion_feats;         // [5 * 4]
    bool *potion_mask;           // [5]
    std::int64_t *monster_ids;   // [6]
    float *monster_feats;        // [6 * 16]
    bool *monster_mask;          // [6]
    float *option_feats;         // [17 * 20]
    bool *option_mask;           // [17]
    std::int64_t *act_verbs;     // [64]
    std::int64_t *act_src_tok;   // [64]
    std::int64_t *act_dst_tok;   // [64]
    float *act_feats;            // [64 * 8]
    bool *act_mask;              // [64]
    std::int64_t *priv_draw;     // [24]
    bool *in_combat;             // [1]
    std::int32_t *combat_id;     // [1]
};

// バッチ確保済み配列束
struct BatchFrameArrays {
    int B = 1;
    py::array_t<std::int64_t> cond;
    py::array_t<float> global_feats;
    py::array_t<std::int64_t> boss_id;
    py::array_t<std::int64_t> card_ids;
    py::array_t<std::int64_t> card_zones;
    py::array_t<float> card_feats;
    py::array_t<bool> card_mask;
    py::array_t<std::int64_t> relic_ids;
    py::array_t<float> relic_feats;
    py::array_t<bool> relic_mask;
    py::array_t<std::int64_t> potion_ids;
    py::array_t<float> potion_feats;
    py::array_t<bool> potion_mask;
    py::array_t<std::int64_t> monster_ids;
    py::array_t<float> monster_feats;
    py::array_t<bool> monster_mask;
    py::array_t<float> option_feats;
    py::array_t<bool> option_mask;
    py::array_t<std::int64_t> act_verbs;
    py::array_t<std::int64_t> act_src_tok;
    py::array_t<std::int64_t> act_dst_tok;
    py::array_t<float> act_feats;
    py::array_t<bool> act_mask;
    py::array_t<std::int64_t> priv_draw_order;
    py::array_t<bool> in_combat;
    py::array_t<std::int32_t> combat_id;

    explicit BatchFrameArrays(int batchSize)
        : B(batchSize),
          cond({batchSize, kCondDim}),
          global_feats({batchSize, kGlobalDim}),
          boss_id({batchSize}),
          card_ids({batchSize, kMaxCards}),
          card_zones({batchSize, kMaxCards}),
          card_feats({batchSize, kMaxCards, kCardFeatDim}),
          card_mask({batchSize, kMaxCards}),
          relic_ids({batchSize, kMaxRelics}),
          relic_feats({batchSize, kMaxRelics, kRelicFeatDim}),
          relic_mask({batchSize, kMaxRelics}),
          potion_ids({batchSize, kMaxPotions}),
          potion_feats({batchSize, kMaxPotions, kPotionFeatDim}),
          potion_mask({batchSize, kMaxPotions}),
          monster_ids({batchSize, kMaxMonsters}),
          monster_feats({batchSize, kMaxMonsters, kMonsterFeatDim}),
          monster_mask({batchSize, kMaxMonsters}),
          option_feats({batchSize, kMaxOptions, kOptionFeatDim}),
          option_mask({batchSize, kMaxOptions}),
          act_verbs({batchSize, kMaxActions}),
          act_src_tok({batchSize, kMaxActions}),
          act_dst_tok({batchSize, kMaxActions}),
          act_feats({batchSize, kMaxActions, kActFeatDim}),
          act_mask({batchSize, kMaxActions}),
          priv_draw_order({batchSize, kPrivDrawK}),
          in_combat({batchSize}),
          combat_id({batchSize}) {}

    FrameSlotPtrs slotPtrs(int i) {
        return FrameSlotPtrs{
            cond.mutable_data() + i * kCondDim,
            global_feats.mutable_data() + i * kGlobalDim,
            boss_id.mutable_data() + i,
            card_ids.mutable_data() + i * kMaxCards,
            card_zones.mutable_data() + i * kMaxCards,
            card_feats.mutable_data() + i * (kMaxCards * kCardFeatDim),
            card_mask.mutable_data() + i * kMaxCards,
            relic_ids.mutable_data() + i * kMaxRelics,
            relic_feats.mutable_data() + i * (kMaxRelics * kRelicFeatDim),
            relic_mask.mutable_data() + i * kMaxRelics,
            potion_ids.mutable_data() + i * kMaxPotions,
            potion_feats.mutable_data() + i * (kMaxPotions * kPotionFeatDim),
            potion_mask.mutable_data() + i * kMaxPotions,
            monster_ids.mutable_data() + i * kMaxMonsters,
            monster_feats.mutable_data() + i * (kMaxMonsters * kMonsterFeatDim),
            monster_mask.mutable_data() + i * kMaxMonsters,
            option_feats.mutable_data() + i * (kMaxOptions * kOptionFeatDim),
            option_mask.mutable_data() + i * kMaxOptions,
            act_verbs.mutable_data() + i * kMaxActions,
            act_src_tok.mutable_data() + i * kMaxActions,
            act_dst_tok.mutable_data() + i * kMaxActions,
            act_feats.mutable_data() + i * (kMaxActions * kActFeatDim),
            act_mask.mutable_data() + i * kMaxActions,
            priv_draw_order.mutable_data() + i * kPrivDrawK,
            in_combat.mutable_data() + i,
            combat_id.mutable_data() + i,
        };
    }

    py::dict toPyDict() const {
        py::dict d;
        d["cond"] = cond;
        d["global_feats"] = global_feats;
        d["boss_id"] = boss_id;
        d["card_ids"] = card_ids;
        d["card_zones"] = card_zones;
        d["card_feats"] = card_feats;
        d["card_mask"] = card_mask;
        d["relic_ids"] = relic_ids;
        d["relic_feats"] = relic_feats;
        d["relic_mask"] = relic_mask;
        d["potion_ids"] = potion_ids;
        d["potion_feats"] = potion_feats;
        d["potion_mask"] = potion_mask;
        d["monster_ids"] = monster_ids;
        d["monster_feats"] = monster_feats;
        d["monster_mask"] = monster_mask;
        d["option_feats"] = option_feats;
        d["option_mask"] = option_mask;
        d["act_verbs"] = act_verbs;
        d["act_src_tok"] = act_src_tok;
        d["act_dst_tok"] = act_dst_tok;
        d["act_feats"] = act_feats;
        d["act_mask"] = act_mask;
        d["priv_draw_order"] = priv_draw_order;
        d["in_combat"] = in_combat;
        d["combat_id"] = combat_id;
        return d;
    }
};

// 1 環境の現在状態を FrameSlotPtrs へ高速ゼロアロケーション書き出しする
inline void encodeEnvSlotFrame(
    const SpireEnv &env,
    int curCombatId,
    bool targetHeart,
    bool includePrivileged,
    FrameSlotPtrs p
) {
    // バッファ初期化
    std::memset(p.cond, 0, sizeof(std::int64_t) * kCondDim);
    std::memset(p.global_feats, 0, sizeof(float) * kGlobalDim);
    std::memset(p.card_ids, 0, sizeof(std::int64_t) * kMaxCards);
    std::memset(p.card_zones, 0, sizeof(std::int64_t) * kMaxCards);
    std::memset(p.card_feats, 0, sizeof(float) * kMaxCards * kCardFeatDim);
    std::memset(p.card_mask, 0, sizeof(bool) * kMaxCards);
    std::memset(p.relic_ids, 0, sizeof(std::int64_t) * kMaxRelics);
    std::memset(p.relic_feats, 0, sizeof(float) * kMaxRelics * kRelicFeatDim);
    std::memset(p.relic_mask, 0, sizeof(bool) * kMaxRelics);
    std::memset(p.potion_ids, 0, sizeof(std::int64_t) * kMaxPotions);
    std::memset(p.potion_feats, 0, sizeof(float) * kMaxPotions * kPotionFeatDim);
    std::memset(p.potion_mask, 0, sizeof(bool) * kMaxPotions);
    std::memset(p.monster_ids, 0, sizeof(std::int64_t) * kMaxMonsters);
    std::memset(p.monster_feats, 0, sizeof(float) * kMaxMonsters * kMonsterFeatDim);
    std::memset(p.monster_mask, 0, sizeof(bool) * kMaxMonsters);
    std::memset(p.option_feats, 0, sizeof(float) * kMaxOptions * kOptionFeatDim);
    std::memset(p.option_mask, 0, sizeof(bool) * kMaxOptions);
    std::memset(p.act_verbs, 0, sizeof(std::int64_t) * kMaxActions);
    std::fill(p.act_src_tok, p.act_src_tok + kMaxActions, static_cast<std::int64_t>(-1));
    std::fill(p.act_dst_tok, p.act_dst_tok + kMaxActions, static_cast<std::int64_t>(-1));
    std::memset(p.act_feats, 0, sizeof(float) * kMaxActions * kActFeatDim);
    std::memset(p.act_mask, 0, sizeof(bool) * kMaxActions);
    std::fill(p.priv_draw, p.priv_draw + kPrivDrawK, static_cast<std::int64_t>(-1));

    const auto &gc = env.gc;
    const auto &bc = env.bc;
    const bool inB = env.inBattle;
    const int scrId = screenStateToId(gc.screenState, inB);

    *p.in_combat = inB;
    *p.combat_id = inB ? static_cast<std::int32_t>(curCombatId) : static_cast<std::int32_t>(-1);
    *p.boss_id = std::clamp(static_cast<std::int64_t>(gc.boss), std::int64_t(0), std::int64_t(79));

    p.cond[0] = std::clamp(gc.ascension, 0, 20);
    p.cond[1] = std::clamp(gc.act, 1, 4);
    p.cond[2] = std::clamp(scrId, 0, 11);
    p.cond[3] = targetHeart ? 1 : 0;

    const float curHp = static_cast<float>(env.curHp());
    const float maxHp = static_cast<float>(std::max(1, env.maxHp()));
    const float gold = static_cast<float>(env.gold());
    const int potCap = std::clamp(
        inB ? static_cast<int>(bc.potionCapacity) : static_cast<int>(gc.potionCapacity),
        1,
        kMaxPotions
    );
    const auto &pots = inB ? bc.potions : gc.potions;
    int heldPotions = 0;
    for (int i = 0; i < potCap; ++i) {
        if (pots[i] != Potion::EMPTY_POTION_SLOT && pots[i] != Potion::INVALID) {
            ++heldPotions;
        }
    }

    // マスターデッキ集計 & 所持枚数テーブル (OfferOwned クロス + 超幾何ドロー事故率)
    std::array<int, 420> deckCopies{};
    std::array<int, 420> deckUpgCopies{};
    int nDeck = static_cast<int>(gc.deck.size());
    int nAtk = 0, nSkl = 0, nPwr = 0, nJunk = 0, nUpg = 0;
    int nBlockCards = 0, nUnupgStrikes = 0, nUnupgDefends = 0;
    for (int i = 0; i < nDeck; ++i) {
        const auto &dc = gc.deck.cards[i];
        const int cid = std::clamp(static_cast<int>(dc.id), 0, 419);
        ++deckCopies[cid];
        if (dc.isUpgraded()) {
            ++deckUpgCopies[cid];
            ++nUpg;
        }
        const auto ct = dc.getType();
        if (ct == CardType::ATTACK) ++nAtk;
        else if (ct == CardType::SKILL) ++nSkl;
        else if (ct == CardType::POWER) ++nPwr;
        else ++nJunk;

        if (estimateBaseCardBlock(dc.id, dc.isUpgraded()) > 0) {
            ++nBlockCards;
        }
        if (dc.isStarterStrike() && !dc.isUpgraded()) {
            ++nUnupgStrikes;
        } else if (dc.isStarterStrikeOrDefend() && !dc.isStarterStrike() && !dc.isUpgraded()) {
            ++nUnupgDefends;
        }
    }

    const bool hasSacredBark = gc.hasRelic(RelicId::SACRED_BARK);
    const bool hasChemX = gc.hasRelic(RelicId::CHEMICAL_X);
    const float nextRemoveCost = static_cast<float>(Shop::getRemoveCost(gc));

    // Map DAG DP 計算
    const MapDpTable mapDp = computeMapDp(gc);
    int curMaxElites = 0, curMaxRests = 0, curMaxShops = 0, curDistRest = 15;
    bool curReachBurn = false;
    if (mapDp.valid) {
        if (gc.curMapNodeY >= 0 && gc.curMapNodeY < 15 && gc.curMapNodeX >= 0 && gc.curMapNodeX < 7 &&
            gc.map->nodes[gc.curMapNodeY][gc.curMapNodeX].room != Room::NONE) {
            curMaxElites = mapDp.maxElites[gc.curMapNodeY][gc.curMapNodeX];
            curMaxRests = mapDp.maxRests[gc.curMapNodeY][gc.curMapNodeX];
            curMaxShops = mapDp.maxShops[gc.curMapNodeY][gc.curMapNodeX];
            curDistRest = mapDp.distRest[gc.curMapNodeY][gc.curMapNodeX];
            curReachBurn = mapDp.canReachBurning[gc.curMapNodeY][gc.curMapNodeX];
        } else {
            for (int x = 0; x < 7; ++x) {
                if (gc.map->nodes[0][x].room != Room::NONE) {
                    curMaxElites = std::max(curMaxElites, mapDp.maxElites[0][x]);
                    curMaxRests = std::max(curMaxRests, mapDp.maxRests[0][x]);
                    curMaxShops = std::max(curMaxShops, mapDp.maxShops[0][x]);
                    curDistRest = std::min(curDistRest, mapDp.distRest[0][x]);
                    curReachBurn = curReachBurn || mapDp.canReachBurning[0][x];
                }
            }
        }
    }

    // 1. Global Features (64 dims)
    float *g = p.global_feats;
    g[0] = curHp / 100.0f;
    g[1] = maxHp / 100.0f;
    g[2] = curHp / maxHp;
    g[3] = std::min(gold, 1000.0f) / 400.0f;
    g[4] = static_cast<float>(gc.act) / 4.0f;
    g[5] = static_cast<float>(gc.floorNum) / 56.0f;
    g[6] = static_cast<float>(gc.ascension) / 20.0f;
    g[7] = inB ? 1.0f : 0.0f;
    if (scrId >= 0 && scrId < 10) {
        g[8 + scrId] = 1.0f; // [8..17] 画面種別 One-Hot
    }
    g[18] = gc.redKey ? 1.0f : 0.0f;
    g[19] = gc.greenKey ? 1.0f : 0.0f;
    g[20] = gc.blueKey ? 1.0f : 0.0f;
    g[21] = targetHeart ? 1.0f : 0.0f;
    g[22] = std::min(static_cast<float>(nDeck), 50.0f) / 30.0f;
    g[23] = std::min(static_cast<float>(gc.relics.size()), 30.0f) / 15.0f;
    g[24] = static_cast<float>(heldPotions) / static_cast<float>(potCap);
    g[25] = static_cast<float>(std::max(0, potCap - heldPotions)) / 5.0f;
    g[26] = hasSacredBark ? 1.0f : 0.0f;
    g[27] = std::clamp((gold - nextRemoveCost) / 150.0f, -1.0f, 3.0f);

    // デッキマクロ＆超幾何ドロー事故率 [28..38]
    const float invDeck = 1.0f / static_cast<float>(std::max(1, nDeck));
    g[28] = static_cast<float>(nAtk) * invDeck;
    g[29] = static_cast<float>(nSkl) * invDeck;
    g[30] = static_cast<float>(nPwr) * invDeck;
    g[31] = std::min(static_cast<float>(nJunk), 10.0f) / 5.0f;
    g[32] = static_cast<float>(nUpg) * invDeck;
    g[33] = std::min(static_cast<float>(nUnupgStrikes), 6.0f) / 5.0f;
    g[34] = std::min(static_cast<float>(nUnupgDefends), 6.0f) / 5.0f;
    g[35] = hypergeomZeroProb(nDeck, nBlockCards, 5);
    g[36] = hypergeomZeroProb(nDeck, nAtk, 5);
    g[37] = hypergeomAtLeastTwoProb(nDeck, nJunk + nUnupgStrikes + nUnupgDefends, 5);
    g[38] = nextRemoveCost / 150.0f;

    // マップ DP & 3鍵緊急度 [39..45]
    g[39] = std::min(static_cast<float>(curMaxElites), 6.0f) / 4.0f;
    g[40] = std::min(static_cast<float>(curMaxRests), 6.0f) / 4.0f;
    g[41] = std::min(static_cast<float>(curMaxShops), 5.0f) / 3.0f;
    g[42] = std::min(static_cast<float>(curDistRest), 15.0f) / 15.0f;
    g[43] = curReachBurn ? 1.0f : 0.0f;
    g[44] = (targetHeart && gc.act == 3 && !gc.redKey && curMaxRests <= 1) ? 1.0f : 0.0f;
    g[45] = (targetHeart && gc.act == 3 && !gc.greenKey) ? 1.0f : 0.0f;

    // 2. Relics (24 slots: tok 66..89)
    const int nRel = std::min(kMaxRelics, static_cast<int>(gc.relics.size()));
    for (int i = 0; i < nRel; ++i) {
        const auto &r = gc.relics.relics[i];
        p.relic_ids[i] = std::clamp(static_cast<std::int64_t>(r.id), std::int64_t(0), std::int64_t(219));
        p.relic_mask[i] = true;
        float *rf = p.relic_feats + i * kRelicFeatDim;
        rf[0] = std::clamp(static_cast<float>(r.data) / 10.0f, -1.0f, 3.0f);
        rf[1] = isRelicTriggerArmed(r.id, r.data);
        rf[2] = (r.id == RelicId::SNECKO_EYE || r.id == RelicId::RUNIC_PYRAMID) ? 1.0f : 0.0f;
        rf[3] = (r.id == RelicId::COFFEE_DRIPPER || r.id == RelicId::FUSION_HAMMER ||
                 r.id == RelicId::SOZU || r.id == RelicId::PHILOSOPHERS_STONE ||
                 r.id == RelicId::VELVET_CHOKER || r.id == RelicId::CURSED_KEY) ? 1.0f : 0.0f;
    }

    // 3. Potions (5 slots: tok 90..94, slot 番号を保持して Pointer index を直結)
    for (int i = 0; i < std::min(kMaxPotions, potCap); ++i) {
        const auto pot = pots[i];
        if (pot == Potion::EMPTY_POTION_SLOT || pot == Potion::INVALID) continue;
        p.potion_ids[i] = std::clamp(static_cast<std::int64_t>(pot), std::int64_t(0), std::int64_t(63));
        p.potion_mask[i] = true;
        float *pf = p.potion_feats + i * kPotionFeatDim;
        pf[0] = hasSacredBark ? 1.0f : 0.0f;
        pf[1] = (inB && pot != Potion::FAIRY_POTION) ? 1.0f : 0.0f;
        pf[2] = potionRequiresTarget(pot) ? 1.0f : 0.0f;
        pf[3] = static_cast<float>(i) / 4.0f;
    }

    // カード特徴ヘルパー
    auto writeCardSlot = [&](int slotIdx, const CardInstance &ci, CardZoneId zone, bool playableNow, int strVal, int dexVal, bool frailNow, bool penNibArmed) {
        if (slotIdx < 0 || slotIdx >= kMaxCards) return;
        const int cid = std::clamp(static_cast<int>(ci.id), 0, 419);
        p.card_ids[slotIdx] = cid;
        p.card_zones[slotIdx] = static_cast<std::int64_t>(zone);
        p.card_mask[slotIdx] = true;
        float *cf = p.card_feats + slotIdx * kCardFeatDim;
        cf[0] = ci.isUpgraded() ? 1.0f : 0.0f;
        const bool isX = ci.isXCost() || (ci.cost == -1);
        int effCost = ci.freeToPlayOnce ? 0 : static_cast<int>(ci.costForTurn);
        if (isX) {
            effCost = (inB ? bc.player.energy : 3) + (hasChemX ? 2 : 0);
        }
        cf[1] = std::clamp(static_cast<float>(std::max(0, effCost)) / 4.0f, 0.0f, 2.0f);
        cf[2] = isX ? 1.0f : 0.0f;
        cf[3] = playableNow ? 1.0f : 0.0f;
        const auto ct = ci.getType();
        if (ct == CardType::ATTACK) cf[4] = 1.0f;
        else if (ct == CardType::SKILL) cf[5] = 1.0f;
        else if (ct == CardType::POWER) cf[6] = 1.0f;
        else cf[7] = 1.0f;

        const auto rar = getCardRarity(ci.id);
        cf[8] = (rar == CardRarity::RARE) ? 1.0f :
                (rar == CardRarity::UNCOMMON) ? 0.67f :
                (rar == CardRarity::COMMON || rar == CardRarity::SPECIAL) ? 0.33f : 0.0f;
        cf[9] = std::min(static_cast<float>(deckCopies[cid]), 6.0f) / 4.0f;
        cf[10] = std::min(static_cast<float>(deckUpgCopies[cid]), 6.0f) / 4.0f;
        cf[11] = isStarterStrikeOrDefend(ci.id) ? 1.0f : 0.0f;
        cf[12] = isSetupProducerCard(ci.id) ? 1.0f : 0.0f;
        cf[13] = (ci.doesExhaust() || ci.isEthereal()) ? 1.0f : 0.0f;

        float estDmg = 0.0f;
        if (ct == CardType::ATTACK) {
            Card tmpC(ci.id, ci.getUpgradeCount());
            int baseD = std::max(0, tmpC.getBaseDamage());
            if (baseD == 0) baseD = ci.isUpgraded() ? 9 : 6;
            estDmg = static_cast<float>(std::max(0, baseD + strVal)) * (penNibArmed ? 2.0f : 1.0f);
        }
        int baseB = estimateBaseCardBlock(ci.id, ci.isUpgraded());
        float estBlk = 0.0f;
        if (baseB > 0) {
            estBlk = static_cast<float>(std::max(0, baseB + dexVal)) * (frailNow ? 0.75f : 1.0f);
        }
        cf[14] = std::min(estDmg, 120.0f) / 40.0f;
        cf[15] = std::min(estBlk, 90.0f) / 30.0f;
    };

    // =========================================================================
    // A. 戦闘フレームのエンコード (Cards / Monsters / Combat Globals / Actions / PrivDraw)
    // =========================================================================
    if (inB) {
        const int pStr = bc.player.strength + bc.player.getStatus<PlayerStatus::VIGOR>();
        const int pDex = bc.player.dexterity;
        const bool pFrail = bc.player.getStatus<PlayerStatus::FRAIL>() > 0;
        const bool penNib = bc.player.hasStatus<PlayerStatus::PEN_NIB>();

        // Monsters (6 slots: tok 95..100)
        int totalIncoming = 0;
        int aliveCount = 0;
        int totalEnemyHp = 0;
        for (int i = 0; i < std::min(kMaxMonsters, bc.monsters.monsterCount); ++i) {
            const auto &m = bc.monsters.arr[i];
            if (m.isDeadOrEscaped()) continue;
            p.monster_ids[i] = std::clamp(static_cast<std::int64_t>(m.id), std::int64_t(0), std::int64_t(99));
            p.monster_mask[i] = true;
            if (!m.isHalfDead()) {
                ++aliveCount;
                totalEnemyHp += m.curHp;
            }
            int intentDmg = 0;
            int intentHits = 0;
            if (!m.isHalfDead() && m.isAttacking()) {
                const auto info = m.getMoveBaseDamage(bc);
                intentDmg = m.calculateDamageToPlayer(bc, info.damage);
                intentHits = info.attackCount;
                totalIncoming += intentDmg * intentHits;
            }
            float *mf = p.monster_feats + i * kMonsterFeatDim;
            const float mMax = static_cast<float>(std::max(1, m.maxHp));
            mf[0] = static_cast<float>(std::max(0, m.curHp)) / mMax;
            mf[1] = std::min(static_cast<float>(std::max(0, m.curHp)), 900.0f) / 300.0f;
            mf[2] = std::min(static_cast<float>(m.block), 150.0f) / 50.0f;
            mf[3] = (!m.isHalfDead() && m.isAttacking()) ? 1.0f : 0.0f;
            mf[4] = std::min(static_cast<float>(intentDmg), 100.0f) / 40.0f;
            mf[5] = std::min(static_cast<float>(intentHits), 15.0f) / 6.0f;
            mf[6] = std::min(static_cast<float>(intentDmg * intentHits), 150.0f) / 60.0f;
            mf[7] = std::clamp(static_cast<float>(m.strength) / 10.0f, -2.0f, 4.0f);
            mf[8] = std::min(static_cast<float>(m.vulnerable), 8.0f) / 4.0f;
            mf[9] = std::min(static_cast<float>(m.weak), 8.0f) / 4.0f;
            mf[10] = std::min(static_cast<float>(m.artifact), 5.0f) / 3.0f;
            const int metPlate = m.getStatus<MonsterStatus::METALLICIZE>() + m.getStatus<MonsterStatus::PLATED_ARMOR>();
            mf[11] = std::min(static_cast<float>(metPlate), 30.0f) / 15.0f;
            const float invinc = static_cast<float>(std::max<int>(0, m.getStatus<MonsterStatus::INVINCIBLE>()));
            mf[12] = std::min(invinc, 300.0f) / 200.0f;
            const int thornsBeat = m.getStatus<MonsterStatus::THORNS>() + m.getStatus<MonsterStatus::BEAT_OF_DEATH>();
            mf[13] = std::min(static_cast<float>(thornsBeat), 10.0f) / 5.0f;
            const int twEnrage = m.getStatus<MonsterStatus::TIME_WARP>() + m.getStatus<MonsterStatus::ENRAGE>();
            mf[14] = std::min(static_cast<float>(twEnrage), 15.0f) / 12.0f;
            mf[15] = ((m.id == MonsterId::AWAKENED_ONE && m.miscInfo == 0) || m.id == MonsterId::SLIME_BOSS) ? 1.0f : 0.0f;
        }

        // Combat Globals [46..63]
        g[46] = std::min(static_cast<float>(bc.turn), 20.0f) / 10.0f;
        g[47] = std::min(static_cast<float>(bc.player.energy), 10.0f) / 4.0f;
        g[48] = std::min(static_cast<float>(bc.player.energyPerTurn), 6.0f) / 4.0f;
        g[49] = std::min(static_cast<float>(bc.player.block), 150.0f) / 40.0f;
        g[50] = std::min(static_cast<float>(totalIncoming), 150.0f) / 40.0f;
        const float unblocked = static_cast<float>(std::max(0, totalIncoming - bc.player.block));
        g[51] = std::min(unblocked / std::max(1.0f, curHp), 2.5f);
        g[52] = static_cast<float>(aliveCount) / 4.0f;
        g[53] = std::min(static_cast<float>(totalEnemyHp), 1000.0f) / 300.0f;
        g[54] = std::clamp(static_cast<float>(bc.player.strength) / 10.0f, -2.0f, 4.0f);
        g[55] = std::clamp(static_cast<float>(bc.player.dexterity) / 10.0f, -2.0f, 4.0f);
        g[56] = std::min(static_cast<float>(bc.player.getStatus<PlayerStatus::VULNERABLE>()), 5.0f) / 3.0f;
        g[57] = std::min(static_cast<float>(bc.player.getStatus<PlayerStatus::WEAK>()), 5.0f) / 3.0f;
        g[58] = pFrail ? 1.0f : 0.0f;
        g[59] = bc.player.hasStatus<PlayerStatus::CORRUPTION>() ? 1.0f : 0.0f;
        g[60] = bc.player.hasStatus<PlayerStatus::BARRICADE>() ? 1.0f : 0.0f;
        g[61] = std::min(static_cast<float>(bc.player.getStatus<PlayerStatus::FEEL_NO_PAIN>()), 12.0f) / 6.0f;
        g[62] = std::min(static_cast<float>(bc.player.getStatus<PlayerStatus::DARK_EMBRACE>()), 4.0f) / 2.0f;
        g[63] = std::min(static_cast<float>(bc.player.getStatus<PlayerStatus::DEMON_FORM>()), 8.0f) / 4.0f;

        // Cards in Battle:
        // [0..cardsInHand-1] => HAND (Pointer 直結!)
        int cursor = 0;
        std::array<int, 10> handSlotToCardTok{};
        handSlotToCardTok.fill(-1);
        for (int i = 0; i < std::min(10, static_cast<int>(bc.cards.cardsInHand)); ++i) {
            const auto &hc = bc.cards.hand[i];
            const bool canPlay = (bc.inputState == InputState::PLAYER_NORMAL && bc.isCardPlayAllowed() && hc.canUseOnAnyTarget(bc));
            writeCardSlot(cursor, hc, ZONE_HAND, canPlay, pStr, pDex, pFrail, penNib);
            handSlotToCardTok[i] = kTokCardBase + cursor;
            ++cursor;
        }

        // Active Powers (主要な永続設置パワーをトークン化)
        auto pushActivePower = [&](CardId cid, int amt) {
            if (amt > 0 && cursor < kMaxCards - 4) {
                CardInstance pci(cid, false);
                writeCardSlot(cursor, pci, ZONE_ACTIVE_POWER, false, pStr, pDex, pFrail, false);
                p.card_feats[cursor * kCardFeatDim + 14] = std::min(static_cast<float>(amt), 12.0f) / 4.0f;
                ++cursor;
            }
        };
        pushActivePower(CardId::CORRUPTION, bc.player.hasStatus<PlayerStatus::CORRUPTION>() ? 1 : 0);
        pushActivePower(CardId::BARRICADE, bc.player.hasStatus<PlayerStatus::BARRICADE>() ? 1 : 0);
        pushActivePower(CardId::FEEL_NO_PAIN, bc.player.getStatus<PlayerStatus::FEEL_NO_PAIN>());
        pushActivePower(CardId::DARK_EMBRACE, bc.player.getStatus<PlayerStatus::DARK_EMBRACE>());
        pushActivePower(CardId::DEMON_FORM, bc.player.getStatus<PlayerStatus::DEMON_FORM>());
        pushActivePower(CardId::EVOLVE, bc.player.getStatus<PlayerStatus::EVOLVE>());

        // Draw Pile: Actor へのトークン順序リークを厳密遮断するため、(CardId, upgraded) 昇順でソートして配置し、
        // 元の drawPile インデックス (back が次に引く1枚目) -> ソート後トークン番号の逆引きで priv_draw_order のみを構築する！
        const int drawSz = static_cast<int>(bc.cards.drawPile.size());
        std::vector<int> drawOrderIdx(drawSz);
        for (int i = 0; i < drawSz; ++i) drawOrderIdx[i] = i;
        std::sort(drawOrderIdx.begin(), drawOrderIdx.end(), [&](int a, int b) {
            const auto &ca = bc.cards.drawPile[a];
            const auto &cb = bc.cards.drawPile[b];
            if (ca.id != cb.id) return static_cast<int>(ca.id) < static_cast<int>(cb.id);
            return ca.getUpgradeCount() < cb.getUpgradeCount();
        });
        std::vector<int> rawDrawIdxToTok(drawSz, -1);
        for (int si = 0; si < drawSz && cursor < kMaxCards; ++si) {
            const int origIdx = drawOrderIdx[si];
            writeCardSlot(cursor, bc.cards.drawPile[origIdx], ZONE_DRAW, false, pStr, pDex, pFrail, false);
            rawDrawIdxToTok[origIdx] = kTokCardBase + cursor;
            ++cursor;
        }
        if (includePrivileged) {
            // sts_lightspeed の drawPile は末尾 (drawSz - 1 - k) から順にドローされる
            for (int k = 0; k < std::min(kPrivDrawK, drawSz); ++k) {
                const int origIdx = drawSz - 1 - k;
                p.priv_draw[k] = rawDrawIdxToTok[origIdx];
            }
        }

        // Discard Pile
        const int discSz = static_cast<int>(bc.cards.discardPile.size());
        std::vector<int> discIdxToTok(discSz, -1);
        for (int i = 0; i < discSz && cursor < kMaxCards; ++i) {
            writeCardSlot(cursor, bc.cards.discardPile[i], ZONE_DISCARD, false, pStr, pDex, pFrail, false);
            discIdxToTok[i] = kTokCardBase + cursor;
            ++cursor;
        }
        // Exhaust Pile
        const int exhSz = static_cast<int>(bc.cards.exhaustPile.size());
        std::vector<int> exhIdxToTok(exhSz, -1);
        for (int i = 0; i < exhSz && cursor < kMaxCards; ++i) {
            writeCardSlot(cursor, bc.cards.exhaustPile[i], ZONE_EXHAUST, false, pStr, pDex, pFrail, false);
            exhIdxToTok[i] = kTokCardBase + cursor;
            ++cursor;
        }

        // 戦闘中の CARD_SELECT (Discovery / AttackPotion 等の一時選択候補 cards)
        std::array<int, 10> selectChoiceTok{};
        selectChoiceTok.fill(-1);
        if (bc.inputState == InputState::CARD_SELECT) {
            const auto task = bc.cardSelectInfo.cardSelectTask;
            if (task == CardSelectTask::DISCOVERY || task == CardSelectTask::CODEX) {
                for (int i = 0; i < 3 && cursor < kMaxCards; ++i) {
                    const CardId scId = bc.cardSelectInfo.cards[i];
                    if (scId != CardId::INVALID) {
                        CardInstance sci(scId, false);
                        writeCardSlot(cursor, sci, ZONE_OFFER_CHOICE, true, pStr, pDex, pFrail, penNib);
                        selectChoiceTok[i] = kTokCardBase + cursor;
                        ++cursor;
                    }
                }
            }
        }

        // Combat Legal Actions (Pointer mapping)
        const int nAct = std::min(kMaxActions, static_cast<int>(env.cachedBattleActions.size()));
        for (int ai = 0; ai < nAct; ++ai) {
            const auto &act = env.cachedBattleActions[ai];
            p.act_mask[ai] = true;
            float *af = p.act_feats + ai * kActFeatDim;
            switch (act.getActionType()) {
                case search::ActionType::CARD: {
                    p.act_verbs[ai] = VERB_PLAY_CARD;
                    const int hIdx = act.getSourceIdx();
                    const int tIdx = act.getTargetIdx();
                    if (hIdx >= 0 && hIdx < 10) {
                        p.act_src_tok[ai] = handSlotToCardTok[hIdx];
                    }
                    if (tIdx >= 0 && tIdx < kMaxMonsters && p.monster_mask[tIdx]) {
                        p.act_dst_tok[ai] = kTokMonsterBase + tIdx;
                    }
                    if (hIdx >= 0 && hIdx < bc.cards.cardsInHand) {
                        const auto &hc = bc.cards.hand[hIdx];
                        const int cCost = hc.isFreeToPlay(bc) ? 0 : (hc.isXCost() ? bc.player.energy : std::max<int>(0, hc.costForTurn));
                        af[0] = static_cast<float>(cCost) / 4.0f;
                        af[1] = static_cast<float>(std::max(0, bc.player.energy - cCost)) / 4.0f;
                        if (tIdx >= 0 && tIdx < bc.monsters.monsterCount && hc.getType() == CardType::ATTACK) {
                            const auto &mon = bc.monsters.arr[tIdx];
                            const float estD = (hIdx < 10 && handSlotToCardTok[hIdx] >= kTokCardBase)
                                ? p.card_feats[(handSlotToCardTok[hIdx] - kTokCardBase) * kCardFeatDim + 14] * 40.0f
                                : 0.0f;
                            const float effD = (mon.vulnerable > 0) ? (estD * 1.5f) : estD;
                            af[2] = (effD >= static_cast<float>(mon.curHp + mon.block)) ? 1.0f : 0.0f;
                        }
                    }
                    break;
                }
                case search::ActionType::POTION: {
                    p.act_verbs[ai] = VERB_USE_POTION;
                    const int pIdx = act.getSourceIdx();
                    const int tIdx = act.getTargetIdx();
                    if (pIdx >= 0 && pIdx < kMaxPotions && p.potion_mask[pIdx]) {
                        p.act_src_tok[ai] = kTokPotionBase + pIdx;
                    }
                    if (tIdx >= 0 && tIdx < kMaxMonsters && p.monster_mask[tIdx]) {
                        p.act_dst_tok[ai] = kTokMonsterBase + tIdx;
                    }
                    af[3] = 1.0f;
                    break;
                }
                case search::ActionType::END_TURN: {
                    p.act_verbs[ai] = VERB_END_TURN;
                    p.act_src_tok[ai] = kTokGlobal;
                    af[4] = 1.0f;
                    af[5] = std::min(static_cast<float>(bc.player.energy), 5.0f) / 4.0f; // 余りエナジー警告特徴
                    break;
                }
                case search::ActionType::SINGLE_CARD_SELECT: {
                    p.act_verbs[ai] = VERB_COMBAT_SELECT;
                    const int sIdx = act.getSourceIdx();
                    const auto task = bc.cardSelectInfo.cardSelectTask;
                    if ((task == CardSelectTask::DISCOVERY || task == CardSelectTask::CODEX) && sIdx >= 0 && sIdx < 10 && selectChoiceTok[sIdx] >= 0) {
                        p.act_src_tok[ai] = selectChoiceTok[sIdx];
                    } else if ((task == CardSelectTask::HEADBUTT || task == CardSelectTask::LIQUID_MEMORIES_POTION || task == CardSelectTask::HOLOGRAM) &&
                               sIdx >= 0 && sIdx < discSz && discIdxToTok[sIdx] >= 0) {
                        p.act_src_tok[ai] = discIdxToTok[sIdx];
                    } else if (task == CardSelectTask::EXHUME && sIdx >= 0 && sIdx < exhSz && exhIdxToTok[sIdx] >= 0) {
                        p.act_src_tok[ai] = exhIdxToTok[sIdx];
                    } else if (task == CardSelectTask::SECRET_TECHNIQUE || task == CardSelectTask::SECRET_WEAPON || task == CardSelectTask::SEEK) {
                        if (sIdx >= 0 && sIdx < drawSz && rawDrawIdxToTok[sIdx] >= 0) {
                            p.act_src_tok[ai] = rawDrawIdxToTok[sIdx];
                        }
                    } else if (sIdx >= 0 && sIdx < 10 && handSlotToCardTok[sIdx] >= 0) {
                        p.act_src_tok[ai] = handSlotToCardTok[sIdx];
                    }
                    break;
                }
                case search::ActionType::MULTI_CARD_SELECT: {
                    p.act_verbs[ai] = VERB_COMBAT_SELECT;
                    const int maskBits = act.getSourceIdx();
                    int cnt = 0;
                    for (int b = 0; b < 10; ++b) {
                        if (maskBits & (1 << b)) {
                            ++cnt;
                            if (p.act_src_tok[ai] < 0 && handSlotToCardTok[b] >= 0) {
                                p.act_src_tok[ai] = handSlotToCardTok[b];
                            }
                        }
                    }
                    af[6] = static_cast<float>(cnt) / 5.0f;
                    break;
                }
            }
        }
        return;
    }

    // =========================================================================
    // B. 非戦闘マクロフレームのエンコード (Master Deck + Screen Offers/Options + Actions)
    // =========================================================================
    int cardCursor = 0;
    // 画面オファーカード用に末尾 10 スロット (54..63) を予約できるよう、マスターデッキは最大 52 枚格納
    const int maxDeckSlots = (gc.screenState == ScreenState::CARD_SELECT) ? kMaxCards : 52;
    std::vector<int> deckIdxToTok(nDeck, -1);
    for (int i = 0; i < nDeck && cardCursor < maxDeckSlots; ++i) {
        CardInstance dci(gc.deck.cards[i]);
        writeCardSlot(cardCursor, dci, ZONE_MASTER_DECK, false, 0, 0, false, false);
        deckIdxToTok[i] = kTokCardBase + cardCursor;
        ++cardCursor;
    }

    int optCursor = 0;
    auto allocOption = [&]() -> int {
        if (optCursor >= kMaxOptions) return -1;
        const int idx = optCursor++;
        p.option_mask[idx] = true;
        return idx;
    };

    const int nAct = std::min(kMaxActions, static_cast<int>(env.cachedGameActions.size()));

    switch (gc.screenState) {
        case ScreenState::MAP_SCREEN: {
            // 燃焼エリート到達可能な分岐と不可能な分岐が同時に存在する最終ジャンクション判定
            bool anyReachBurn = false;
            bool anyMissBurn = false;
            std::array<bool, kMaxActions> actReachesBurn{};
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                p.act_mask[ai] = true;
                p.act_verbs[ai] = VERB_MAP_MOVE;
                const int oIdx = allocOption();
                if (oIdx >= 0) {
                    p.act_src_tok[ai] = kTokOptionBase + oIdx;
                    float *of = p.option_feats + oIdx * kOptionFeatDim;
                    of[0] = 1.0f; // MAP_NODE
                    if (gc.curMapNodeY == 14 || gc.map == nullptr) {
                        of[15] = 1.0f; // BOSS
                    } else {
                        const int ny = gc.curMapNodeY + 1;
                        const int nx = std::clamp(ga.getIdx1(), 0, 6);
                        const auto &nd = gc.map->getNode(nx, ny);
                        switch (nd.room) {
                            case Room::MONSTER: of[10] = 1.0f; break;
                            case Room::ELITE:   of[11] = 1.0f; break;
                            case Room::REST:    of[12] = 1.0f; break;
                            case Room::SHOP:    of[13] = 1.0f; break;
                            case Room::EVENT:   of[14] = 1.0f; break;
                            default:            of[15] = 1.0f; break;
                        }
                        if (mapDp.valid && ny >= 0 && ny < 15) {
                            of[16] = std::min(static_cast<float>(mapDp.maxElites[ny][nx]), 6.0f) / 4.0f;
                            of[17] = std::min(static_cast<float>(mapDp.maxRests[ny][nx]), 6.0f) / 4.0f;
                            of[18] = std::min(static_cast<float>(mapDp.distRest[ny][nx]), 15.0f) / 15.0f;
                            of[19] = mapDp.canReachBurning[ny][nx] ? 1.0f : 0.0f;
                            actReachesBurn[ai] = mapDp.canReachBurning[ny][nx];
                            if (actReachesBurn[ai]) anyReachBurn = true;
                            else anyMissBurn = true;
                        }
                    }
                }
            }
            // A20H (targetHeart): Act 3 でまだ緑鍵未所持かつ燃焼エリートへ行ける道と行けない道が分岐するとき、
            // 物理的に緑鍵回収不能（Act 4 進入不可＝確定敗北）になる非到達ルートをマスクする
            if (targetHeart && gc.act == 3 && !gc.greenKey && anyReachBurn && anyMissBurn) {
                for (int ai = 0; ai < nAct; ++ai) {
                    if (!actReachesBurn[ai]) p.act_mask[ai] = false;
                }
            }
            break;
        }

        case ScreenState::REWARDS: {
            using RT = search::GameAction::RewardsActionType;
            const auto &r = gc.info.rewardsContainer;
            bool hasFreeGold = false;
            bool hasMandatoryKey = false;
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                p.act_mask[ai] = true;
                float *af = p.act_feats + ai * kActFeatDim;
                switch (ga.getRewardsActionType()) {
                    case RT::GOLD: {
                        p.act_verbs[ai] = VERB_REWARD_GOLD;
                        p.act_src_tok[ai] = kTokGlobal;
                        af[2] = 1.0f;
                        hasFreeGold = true;
                        break;
                    }
                    case RT::CARD: {
                        p.act_verbs[ai] = VERB_REWARD_PICK_CARD;
                        const int ri = ga.getIdx1();
                        const int ci = ga.getIdx2();
                        if (ri < r.cardRewardCount && ci < r.cardRewards[ri].size() && cardCursor < kMaxCards) {
                            CardInstance oci(r.cardRewards[ri][ci]);
                            writeCardSlot(cardCursor, oci, ZONE_OFFER_CHOICE, true, 0, 0, false, false);
                            p.act_src_tok[ai] = kTokCardBase + cardCursor;
                            ++cardCursor;
                        }
                        break;
                    }
                    case RT::RELIC: {
                        p.act_verbs[ai] = VERB_REWARD_RELIC;
                        const int oIdx = allocOption();
                        if (oIdx >= 0) {
                            p.act_src_tok[ai] = kTokOptionBase + oIdx;
                            float *of = p.option_feats + oIdx * kOptionFeatDim;
                            of[5] = 1.0f;
                            of[13] = 1.0f; // relic gain
                        }
                        af[2] = 1.0f;
                        break;
                    }
                    case RT::POTION: {
                        p.act_verbs[ai] = VERB_REWARD_POTION;
                        const int oIdx = allocOption();
                        if (oIdx >= 0) {
                            p.act_src_tok[ai] = kTokOptionBase + oIdx;
                            float *of = p.option_feats + oIdx * kOptionFeatDim;
                            of[5] = 1.0f;
                        }
                        break;
                    }
                    case RT::KEY: {
                        p.act_verbs[ai] = VERB_REWARD_KEY;
                        const int oIdx = allocOption();
                        if (oIdx >= 0) {
                            p.act_src_tok[ai] = kTokOptionBase + oIdx;
                            float *of = p.option_feats + oIdx * kOptionFeatDim;
                            of[5] = 1.0f;
                            of[16] = 1.0f;
                        }
                        if (targetHeart && (r.emeraldKey || (r.sapphireKey && gc.floorNum >= 41))) {
                            hasMandatoryKey = true;
                            af[2] = 1.0f;
                        }
                        break;
                    }
                    case RT::SKIP:
                    default: {
                        p.act_verbs[ai] = VERB_SKIP_PROCEED;
                        p.act_src_tok[ai] = kTokGlobal;
                        af[4] = 1.0f;
                        break;
                    }
                }
            }
            // 無条件で得な Gold、または Act 3 最終箱 Sapphire Key / Emerald Key がある間は早すぎる SKIP をマスク
            if (hasFreeGold || hasMandatoryKey) {
                for (int ai = 0; ai < nAct; ++ai) {
                    if (p.act_verbs[ai] == VERB_SKIP_PROCEED) {
                        p.act_mask[ai] = false;
                    }
                }
            }
            break;
        }

        case ScreenState::BOSS_RELIC_REWARDS: {
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                p.act_mask[ai] = true;
                const int idx = ga.getIdx1();
                if (idx >= 0 && idx < 3) {
                    p.act_verbs[ai] = VERB_BOSS_RELIC;
                    const RelicId rid = gc.info.bossRelics[idx];
                    // 空いているレリックスロットがあればそこに候補レリックとして配置して ID 埋め込みを参照させる！
                    int rTok = -1;
                    for (int rs = 0; rs < kMaxRelics; ++rs) {
                        if (!p.relic_mask[rs]) {
                            p.relic_ids[rs] = std::clamp(static_cast<std::int64_t>(rid), std::int64_t(0), std::int64_t(219));
                            p.relic_mask[rs] = true;
                            p.relic_feats[rs * kRelicFeatDim + 0] = -1.0f; // OFFER マーカー
                            rTok = kTokRelicBase + rs;
                            break;
                        }
                    }
                    p.act_src_tok[ai] = (rTok >= 0) ? rTok : kTokGlobal;
                } else {
                    p.act_verbs[ai] = VERB_SKIP_PROCEED;
                    p.act_src_tok[ai] = kTokGlobal;
                    p.act_feats[ai * kActFeatDim + 4] = 1.0f;
                }
            }
            break;
        }

        case ScreenState::REST_ROOM: {
            const bool mustRecallNow = (targetHeart && gc.act == 3 && !gc.redKey && curMaxRests <= 1);
            bool hasRecallAct = false;
            for (int ai = 0; ai < nAct; ++ai) {
                if (env.cachedGameActions[ai].getIdx1() == 2) hasRecallAct = true;
            }
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                const int rIdx = ga.getIdx1();
                p.act_mask[ai] = (!mustRecallNow || !hasRecallAct || rIdx == 2);
                p.act_verbs[ai] = VERB_REST_ACTION;
                const int oIdx = allocOption();
                if (oIdx >= 0) {
                    p.act_src_tok[ai] = kTokOptionBase + oIdx;
                    float *of = p.option_feats + oIdx * kOptionFeatDim;
                    of[3] = 1.0f; // REST_OPT
                    if (rIdx == 0) {
                        int healAmt = static_cast<int>(maxHp * 0.30f);
                        if (gc.hasRelic(RelicId::REGAL_PILLOW)) healAmt += 15;
                        if (gc.hasRelic(RelicId::MARK_OF_THE_BLOOM)) healAmt = 0;
                        const float effHeal = std::min(static_cast<float>(healAmt), std::max(0.0f, maxHp - curHp));
                        of[6] = effHeal / maxHp;
                        of[10] = 1.0f;
                    } else if (rIdx == 1) {
                        of[11] = 1.0f; // Smith
                    } else if (rIdx == 2) {
                        of[12] = 1.0f; // Recall Ruby Key
                    } else {
                        of[13 + std::min(3, std::max(0, rIdx - 3))] = 1.0f; // Lift / Toke / Dig / Proceed
                    }
                }
            }
            break;
        }

        case ScreenState::SHOP_ROOM: {
            using RT = search::GameAction::RewardsActionType;
            const auto &s = gc.info.shop;
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                p.act_mask[ai] = true;
                float *af = p.act_feats + ai * kActFeatDim;
                switch (ga.getRewardsActionType()) {
                    case RT::CARD: {
                        p.act_verbs[ai] = VERB_SHOP_BUY_CARD;
                        const int ci = ga.getIdx1();
                        const float price = static_cast<float>(s.cardPrice(ci));
                        af[0] = price / 200.0f;
                        af[1] = std::max(0.0f, gold - price) / 300.0f;
                        if (ci >= 0 && ci < 7 && cardCursor < kMaxCards) {
                            CardInstance sci(s.cards[ci]);
                            writeCardSlot(cardCursor, sci, ZONE_OFFER_CHOICE, true, 0, 0, false, false);
                            p.act_src_tok[ai] = kTokCardBase + cardCursor;
                            ++cardCursor;
                        }
                        break;
                    }
                    case RT::RELIC: {
                        p.act_verbs[ai] = VERB_SHOP_BUY_RELIC;
                        const int ri = ga.getIdx1();
                        const float price = static_cast<float>(s.relicPrice(ri));
                        af[0] = price / 200.0f;
                        af[1] = std::max(0.0f, gold - price) / 300.0f;
                        int rTok = -1;
                        if (ri >= 0 && ri < 3) {
                            for (int rs = 0; rs < kMaxRelics; ++rs) {
                                if (!p.relic_mask[rs]) {
                                    p.relic_ids[rs] = std::clamp(static_cast<std::int64_t>(s.relics[ri]), std::int64_t(0), std::int64_t(219));
                                    p.relic_mask[rs] = true;
                                    p.relic_feats[rs * kRelicFeatDim + 0] = -0.5f;
                                    rTok = kTokRelicBase + rs;
                                    break;
                                }
                            }
                        }
                        p.act_src_tok[ai] = (rTok >= 0) ? rTok : kTokGlobal;
                        break;
                    }
                    case RT::POTION: {
                        p.act_verbs[ai] = VERB_SHOP_BUY_POTION;
                        const int pi = ga.getIdx1();
                        const float price = static_cast<float>(s.potionPrice(pi));
                        af[0] = price / 200.0f;
                        af[1] = std::max(0.0f, gold - price) / 300.0f;
                        const int oIdx = allocOption();
                        if (oIdx >= 0) {
                            p.act_src_tok[ai] = kTokOptionBase + oIdx;
                            float *of = p.option_feats + oIdx * kOptionFeatDim;
                            of[2] = 1.0f;
                            of[8] = -price / 200.0f;
                        }
                        break;
                    }
                    case RT::CARD_REMOVE: {
                        p.act_verbs[ai] = VERB_SHOP_REMOVE;
                        const float price = static_cast<float>(s.removeCost);
                        af[0] = price / 200.0f;
                        af[1] = std::max(0.0f, gold - price) / 300.0f;
                        const int oIdx = allocOption();
                        if (oIdx >= 0) {
                            p.act_src_tok[ai] = kTokOptionBase + oIdx;
                            float *of = p.option_feats + oIdx * kOptionFeatDim;
                            of[2] = 1.0f;
                            of[8] = -price / 200.0f;
                            of[11] = 1.0f; // remove flag
                        }
                        break;
                    }
                    case RT::SKIP:
                    default: {
                        p.act_verbs[ai] = VERB_SKIP_PROCEED;
                        p.act_src_tok[ai] = kTokGlobal;
                        af[4] = 1.0f;
                        break;
                    }
                }
            }
            break;
        }

        case ScreenState::CARD_SELECT: {
            const float selTypeNorm = static_cast<float>(gc.info.selectScreenType) / 8.0f;
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                p.act_mask[ai] = true;
                p.act_verbs[ai] = VERB_DECK_SELECT;
                const int sIdx = ga.getIdx1();
                p.act_feats[ai * kActFeatDim + 7] = selTypeNorm;
                if (sIdx >= 0 && sIdx < gc.info.toSelectCards.size()) {
                    const auto &sel = gc.info.toSelectCards[sIdx];
                    if (sel.deckIdx >= 0 && sel.deckIdx < nDeck && deckIdxToTok[sel.deckIdx] >= 0) {
                        p.act_src_tok[ai] = deckIdxToTok[sel.deckIdx];
                    } else if (cardCursor < kMaxCards) {
                        CardInstance tmpCi(sel.card);
                        writeCardSlot(cardCursor, tmpCi, ZONE_OFFER_CHOICE, true, 0, 0, false, false);
                        p.act_src_tok[ai] = kTokCardBase + cardCursor;
                        ++cardCursor;
                    }
                }
            }
            break;
        }

        case ScreenState::EVENT_SCREEN: {
            bool anySurvivable = false;
            std::array<bool, kMaxActions> fatalOpt{};
            for (int ai = 0; ai < nAct; ++ai) {
                const auto &ga = env.cachedGameActions[ai];
                p.act_mask[ai] = true;
                p.act_verbs[ai] = VERB_EVENT_OPTION;
                const EventOptionSpec spec = buildEventOptionSpec(gc, ga.getIdx1());
                if (curHp + static_cast<float>(spec.hp_delta) <= 0.0f) {
                    fatalOpt[ai] = true;
                } else {
                    anySurvivable = true;
                }
                const int oIdx = allocOption();
                if (oIdx >= 0) {
                    p.act_src_tok[ai] = kTokOptionBase + oIdx;
                    float *of = p.option_feats + oIdx * kOptionFeatDim;
                    of[4] = 1.0f; // EVENT_OPT
                    of[6] = static_cast<float>(spec.hp_delta) / maxHp;
                    of[7] = static_cast<float>(spec.max_hp_delta) / 20.0f;
                    of[8] = static_cast<float>(spec.gold_delta) / 200.0f;
                    of[9] = std::clamp((gold + static_cast<float>(spec.gold_delta) - nextRemoveCost) / 100.0f, -2.0f, 3.0f);
                    of[10] = static_cast<float>(spec.upgrade_count + (spec.upgrade_all_starters ? 4 : 0) + (spec.upgrade_all_cards ? 8 : 0)) / 4.0f;
                    of[11] = static_cast<float>(spec.remove_count + (spec.remove_deck_idx >= 0 ? 1 : 0) + (spec.remove_all_curses ? 2 : 0)) / 2.0f;
                    of[12] = static_cast<float>(spec.transform_count + spec.duplicate_count) / 2.0f;
                    of[13] = (spec.add_relic != RelicId::INVALID ? 1.0f : 0.0f) + static_cast<float>(spec.random_relic_prob);
                    float curseCnt = static_cast<float>(spec.random_curse_prob);
                    for (const auto &ac : spec.add_cards) {
                        if (ac.getType() == CardType::CURSE) curseCnt += 1.0f;
                    }
                    of[14] = curseCnt;
                    of[15] = spec.starts_combat ? (spec.combat_risk == "BOSS" ? 1.0f : (spec.combat_risk == "ELITE" ? 0.8f : 0.5f)) : 0.0f;
                    of[16] = static_cast<float>(spec.card_reward_count) / 3.0f;
                    of[17] = static_cast<float>(spec.potion_reward_count) / 3.0f;
                    of[18] = spec.is_leave ? 1.0f : 0.0f;
                    of[19] = (spec.lose_relic != RelicId::INVALID || spec.add_relic == RelicId::MARK_OF_THE_BLOOM) ? 1.0f : 0.0f;
                }
            }
            // 即死確定選択肢は生存可能な他選択肢がある限りマスク
            if (anySurvivable) {
                for (int ai = 0; ai < nAct; ++ai) {
                    if (fatalOpt[ai]) p.act_mask[ai] = false;
                }
            }
            break;
        }

        case ScreenState::TREASURE_ROOM:
        default: {
            for (int ai = 0; ai < nAct; ++ai) {
                p.act_mask[ai] = true;
                p.act_verbs[ai] = (ai == 0) ? VERB_REWARD_RELIC : VERB_SKIP_PROCEED;
                p.act_src_tok[ai] = kTokGlobal;
                // 宝箱部屋で箱を開けずに素通りする意味はない (A20H青鍵も報酬画面側で選択する)
                if (gc.screenState == ScreenState::TREASURE_ROOM && ai > 0 && nAct >= 2) {
                    p.act_mask[ai] = false;
                }
            }
            break;
        }
    }

    // 安全フォールバック: 万一すべてマスクされた場合は元の全合法手を復元
    bool anyLegal = false;
    for (int ai = 0; ai < nAct; ++ai) {
        if (p.act_mask[ai]) {
            anyLegal = true;
            break;
        }
    }
    if (!anyLegal) {
        for (int ai = 0; ai < nAct; ++ai) p.act_mask[ai] = true;
    }
}

// =========================================================================
// BatchSpireEnv: N 環境を C++ スレッド並列で回す高速 PPO / ExIt ベクタ環境
// =========================================================================
class BatchSpireEnv {
public:
    struct Slot {
        SpireEnv env;
        std::uint64_t curSeed = 1;
        int curAsc = 20;
        bool targetHeart = true;
        int episodeSteps = 0;
        int nextCombatId = 0;
        int activeCombatId = -1;
        bool activeCombatWasElite = false;
        bool activeCombatWasBoss = false;
        int prevFloor = 0;
        int prevKeyCount = 0;
        float prevHpPotential = 0.0f;
    };

    struct CombatEndEvent {
        int env_id = 0;
        int combat_id = 0;
        float post_hp_ratio = 0.0f;
    };

    int numEnvs = 16;
    std::string character = "IRONCLAD";
    std::uint64_t nextSeedCounter = 100000;
    std::vector<int> ascSchedule = {20};
    std::size_t schedCursor = 0;
    bool defaultTargetHeart = true;
    int numThreads = 8;
    bool autoSingle = true;
    float rewardGamma = 0.9998f;
    float hpPotentialCoef = 0.0f;

    std::vector<Slot> slots;

    BatchSpireEnv(
        int num_envs,
        const std::string &character_name = "IRONCLAD",
        std::uint64_t start_seed = 100000,
        const std::vector<int> &ascension_schedule = {20},
        bool target_heart = true,
        int num_threads = 8,
        bool auto_single = true
    )
        : numEnvs(std::max(1, num_envs)),
          character(character_name),
          nextSeedCounter(start_seed),
          ascSchedule(ascension_schedule.empty() ? std::vector<int>{20} : ascension_schedule),
          defaultTargetHeart(target_heart),
          numThreads(std::max(1, num_threads)),
          autoSingle(auto_single),
          slots(std::max(1, num_envs)) {
        for (int i = 0; i < numEnvs; ++i) {
            assignNewEpisode(i);
        }
    }

    // SplitMix64 で評価パネルシード (500..899, 3000..4999) を絶対回避したクリーン訓練シードを生成
    std::uint64_t drawCleanTrainSeed() {
        while (true) {
            std::uint64_t z = (nextSeedCounter += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            const std::uint64_t s = (z % 900000000ULL) + 50000ULL;
            if ((s >= 500 && s < 900) || (s >= 3000 && s < 5000)) continue;
            return s;
        }
    }

    void assignNewEpisode(int idx) {
        auto &sl = slots[idx];
        sl.curSeed = drawCleanTrainSeed();
        sl.curAsc = ascSchedule[schedCursor % ascSchedule.size()];
        ++schedCursor;
        // A20 は targetHeart=defaultTargetHeart、低アセンションでも学習設定に従う（A0基礎アンカー時のみ A0=False も選べるよう asc>=15 or default）
        sl.targetHeart = defaultTargetHeart && (sl.curAsc >= 15);
        sl.env.reset(character, sl.curSeed, sl.curAsc);
        sl.episodeSteps = 0;
        sl.nextCombatId = 0;
        sl.activeCombatId = -1;
        if (sl.env.inBattle) {
            sl.activeCombatId = sl.nextCombatId++;
            sl.activeCombatWasElite = (sl.env.gc.curRoom == Room::ELITE);
            sl.activeCombatWasBoss = isBossEncounter(sl.env.bc.encounter);
        }
        if (autoSingle) {
            fastForwardSingleActions(sl, nullptr, nullptr, idx);
        }
        sl.prevFloor = sl.env.floorNum();
        sl.prevKeyCount = countKeys(sl.env.gc);
        sl.prevHpPotential = hpPotential(sl.env);
    }

    static int countKeys(const GameContext &gc) {
        return (gc.redKey ? 1 : 0) + (gc.greenKey ? 1 : 0) + (gc.blueKey ? 1 : 0);
    }

    float hpPotential(const SpireEnv &e) const {
        if (e.isDone()) return 0.0f;
        const float ratio = std::clamp(
            static_cast<float>(e.curHp()) / static_cast<float>(std::max(1, e.maxHp())),
            0.0f,
            1.0f
        );
        return hpPotentialCoef * ratio;
    }

    // 合法手が1つしかない自明フレームを自動実行する
    void fastForwardSingleActions(
        Slot &sl,
        float *progAcc,
        std::vector<CombatEndEvent> *combatEvents,
        int envId
    ) {
        int guard = 0;
        while (!sl.env.isDone() && sl.env.numLegalActions() == 1 && guard < 128 && sl.episodeSteps < 2600) {
            const bool wasInBattle = sl.env.inBattle;
            const int finishingCid = sl.activeCombatId;
            const bool wasElite = sl.activeCombatWasElite;
            const bool wasBoss = sl.activeCombatWasBoss;
            const int flBefore = sl.env.floorNum();
            const int keysBefore = countKeys(sl.env.gc);

            sl.env.step(0);
            ++sl.episodeSteps;
            ++guard;

            const int flAfter = sl.env.floorNum();
            const int keysAfter = countKeys(sl.env.gc);
            if (progAcc != nullptr) {
                if (flAfter > flBefore) {
                    *progAcc += 0.01f * static_cast<float>(flAfter - flBefore);
                }
                if (sl.targetHeart && keysAfter > keysBefore) {
                    *progAcc += 0.035f * static_cast<float>(keysAfter - keysBefore);
                }
            }

            if (wasInBattle && !sl.env.inBattle) {
                const bool alive = (sl.env.gc.outcome != GameOutcome::PLAYER_LOSS && sl.env.curHp() > 0);
                const float postHp = alive
                    ? std::clamp(static_cast<float>(sl.env.curHp()) / static_cast<float>(std::max(1, sl.env.maxHp())), 0.0f, 1.0f)
                    : 0.0f;
                if (progAcc != nullptr && alive) {
                    if (wasBoss) *progAcc += 0.100f + 0.020f * postHp;
                    else if (wasElite) *progAcc += 0.025f + 0.015f * postHp;
                    else *progAcc += 0.008f + 0.012f * postHp;
                }
                if (combatEvents != nullptr && finishingCid >= 0) {
                    combatEvents->push_back(CombatEndEvent{envId, finishingCid, postHp});
                }
                sl.activeCombatId = -1;
            }
            if (!wasInBattle && sl.env.inBattle) {
                sl.activeCombatId = sl.nextCombatId++;
                sl.activeCombatWasElite = (sl.env.gc.curRoom == Room::ELITE);
                sl.activeCombatWasBoss = isBossEncounter(sl.env.bc.encounter);
            }
        }
    }

    py::dict observe(bool include_privileged = true) {
        BatchFrameArrays out(numEnvs);
        {
            py::gil_scoped_release release;
            parallelFor(numEnvs, [&](int i) {
                encodeEnvSlotFrame(
                    slots[i].env,
                    slots[i].activeCombatId,
                    slots[i].targetHeart,
                    include_privileged,
                    out.slotPtrs(i)
                );
            });
        }
        py::dict d = out.toPyDict();
        py::array_t<std::int64_t> seeds({numEnvs});
        py::array_t<std::int32_t> ascs({numEnvs});
        auto *sp = seeds.mutable_data();
        auto *ap = ascs.mutable_data();
        for (int i = 0; i < numEnvs; ++i) {
            sp[i] = static_cast<std::int64_t>(slots[i].curSeed);
            ap[i] = slots[i].curAsc;
        }
        d["seed"] = seeds;
        d["ascension"] = ascs;
        return d;
    }

    // 全環境を1ステップ並列実行し、(3成分報酬, done, ep_won, ep_floor, 戦闘決着イベント, 次フレーム観測) を返す
    py::dict step(const std::vector<int> &actions, bool include_privileged = true) {
        if (static_cast<int>(actions.size()) != numEnvs) {
            throw std::invalid_argument("BatchSpireEnv::step の actions 長が num_envs と一致しません");
        }

        py::array_t<float> rewards({numEnvs});
        py::array_t<float> rewardsComp({numEnvs, 3}); // [R_WIN, R_PROG, R_SURV]
        py::array_t<bool> dones({numEnvs});
        py::array_t<float> epWon({numEnvs});
        py::array_t<std::int32_t> epFloor({numEnvs});
        py::array_t<std::int32_t> epAsc({numEnvs});

        float *rewPtr = rewards.mutable_data();
        float *rcPtr = rewardsComp.mutable_data();
        bool *donePtr = dones.mutable_data();
        float *wonPtr = epWon.mutable_data();
        std::int32_t *flPtr = epFloor.mutable_data();
        std::int32_t *ascPtr = epAsc.mutable_data();

        std::vector<std::vector<CombatEndEvent>> perEnvCombatEvents(numEnvs);
        struct ResetReq {
            bool needReset = false;
        };
        std::vector<ResetReq> resets(numEnvs);

        {
            py::gil_scoped_release release;
            parallelFor(numEnvs, [&](int i) {
                auto &sl = slots[i];
                float rWin = 0.0f;
                float rProg = 0.0f;
                float rSurv = 0.0f;

                const int nLegal = sl.env.numLegalActions();
                int actIdx = actions[i];
                if (actIdx < 0 || actIdx >= nLegal) {
                    actIdx = 0;
                }

                if (!sl.env.isDone() && nLegal > 0) {
                    const bool wasInBattle = sl.env.inBattle;
                    const int finishingCid = sl.activeCombatId;
                    const bool wasElite = sl.activeCombatWasElite;
                    const bool wasBoss = sl.activeCombatWasBoss;
                    const int flBefore = sl.env.floorNum();
                    const int keysBefore = countKeys(sl.env.gc);

                    sl.env.step(actIdx);
                    ++sl.episodeSteps;

                    const int flAfter = sl.env.floorNum();
                    const int keysAfter = countKeys(sl.env.gc);
                    if (flAfter > flBefore) {
                        rProg += 0.01f * static_cast<float>(flAfter - flBefore);
                    }
                    if (sl.targetHeart && keysAfter > keysBefore) {
                        rProg += 0.035f * static_cast<float>(keysAfter - keysBefore);
                    }

                    if (wasInBattle && !sl.env.inBattle) {
                        const bool alive = (sl.env.gc.outcome != GameOutcome::PLAYER_LOSS && sl.env.curHp() > 0);
                        const float postHp = alive
                            ? std::clamp(static_cast<float>(sl.env.curHp()) / static_cast<float>(std::max(1, sl.env.maxHp())), 0.0f, 1.0f)
                            : 0.0f;
                        if (alive) {
                            if (wasBoss) rProg += 0.100f + 0.020f * postHp;
                            else if (wasElite) rProg += 0.025f + 0.015f * postHp;
                            else rProg += 0.008f + 0.012f * postHp;
                        }
                        if (finishingCid >= 0) {
                            perEnvCombatEvents[i].push_back(CombatEndEvent{i, finishingCid, postHp});
                        }
                        sl.activeCombatId = -1;
                    }
                    if (!wasInBattle && sl.env.inBattle) {
                        sl.activeCombatId = sl.nextCombatId++;
                        sl.activeCombatWasElite = (sl.env.gc.curRoom == Room::ELITE);
                        sl.activeCombatWasBoss = isBossEncounter(sl.env.bc.encounter);
                    }

                    if (autoSingle && !sl.env.isDone()) {
                        fastForwardSingleActions(sl, &rProg, &perEnvCombatEvents[i], i);
                    }
                }

                const bool hitCap = (sl.episodeSteps >= 2600) || (!sl.env.isDone() && sl.env.numLegalActions() <= 0);
                const bool finished = sl.env.isDone() || hitCap;

                if (finished) {
                    // A20H (targetHeart=true) では Act 4 心臓撃破 (floorNum >= 55 かつ PLAYER_VICTORY) のみを真の勝利とする
                    const bool rawWin = (sl.env.gc.outcome == GameOutcome::PLAYER_VICTORY);
                    const bool trueWin = rawWin && (!sl.targetHeart || sl.env.gc.act >= 4 || sl.env.floorNum() >= 54);
                    if (trueWin) {
                        rWin += 1.0f;
                    } else {
                        rSurv -= 0.10f;
                    }
                    // 終端状態のポテンシャル Φ(TERMINAL) = 0
                    rSurv += (0.0f - sl.prevHpPotential);

                    // 戦闘途中で死亡・打ち切りになった場合も hp_post=0 イベントを発行
                    if (sl.activeCombatId >= 0) {
                        const float endHpR = trueWin
                            ? std::clamp(static_cast<float>(sl.env.curHp()) / static_cast<float>(std::max(1, sl.env.maxHp())), 0.0f, 1.0f)
                            : 0.0f;
                        perEnvCombatEvents[i].push_back(CombatEndEvent{i, sl.activeCombatId, endHpR});
                        sl.activeCombatId = -1;
                    }

                    donePtr[i] = true;
                    wonPtr[i] = trueWin ? 1.0f : 0.0f;
                    flPtr[i] = sl.env.floorNum();
                    ascPtr[i] = sl.curAsc;
                    resets[i].needReset = true;
                } else {
                    const float newPhi = hpPotential(sl.env);
                    rSurv += (rewardGamma * newPhi - sl.prevHpPotential);
                    sl.prevHpPotential = newPhi;
                    sl.prevFloor = sl.env.floorNum();
                    sl.prevKeyCount = countKeys(sl.env.gc);

                    donePtr[i] = false;
                    wonPtr[i] = 0.0f;
                    flPtr[i] = sl.env.floorNum();
                    ascPtr[i] = sl.curAsc;
                }

                rcPtr[i * 3 + 0] = rWin;
                rcPtr[i * 3 + 1] = rProg;
                rcPtr[i * 3 + 2] = rSurv;
                rewPtr[i] = rWin + rProg + rSurv;
            });

            // 終了したスロットに新しいシード＆アセンションを割り当て（シードカウンタ競合を避けるため直列で割当後、並列エンコード）
            std::vector<int> resetIndices;
            for (int i = 0; i < numEnvs; ++i) {
                if (resets[i].needReset) {
                    resetIndices.push_back(i);
                }
            }
            for (int idx : resetIndices) {
                auto &sl = slots[idx];
                sl.curSeed = drawCleanTrainSeed();
                sl.curAsc = ascSchedule[schedCursor % ascSchedule.size()];
                ++schedCursor;
                sl.targetHeart = defaultTargetHeart && (sl.curAsc >= 15);
            }
            if (!resetIndices.empty()) {
                parallelFor(static_cast<int>(resetIndices.size()), [&](int k) {
                    const int idx = resetIndices[k];
                    auto &sl = slots[idx];
                    sl.env.reset(character, sl.curSeed, sl.curAsc);
                    sl.episodeSteps = 0;
                    sl.nextCombatId = 0;
                    sl.activeCombatId = -1;
                    if (sl.env.inBattle) {
                        sl.activeCombatId = sl.nextCombatId++;
                        sl.activeCombatWasElite = (sl.env.gc.curRoom == Room::ELITE);
                        sl.activeCombatWasBoss = isBossEncounter(sl.env.bc.encounter);
                    }
                    if (autoSingle) {
                        fastForwardSingleActions(sl, nullptr, nullptr, idx);
                    }
                    sl.prevFloor = sl.env.floorNum();
                    sl.prevKeyCount = countKeys(sl.env.gc);
                    sl.prevHpPotential = hpPotential(sl.env);
                });
            }
        }

        // 次状態の観測バッチを構築
        py::dict obs = observe(include_privileged);

        // 戦闘終了イベントを (M, 3) 配列化 [env_id, combat_id, post_hp_ratio_x10000_or_float]
        std::size_t totalEv = 0;
        for (const auto &v : perEnvCombatEvents) totalEv += v.size();
        py::array_t<std::int32_t> ceIds({static_cast<py::ssize_t>(totalEv), static_cast<py::ssize_t>(2)});
        py::array_t<float> ceHp({static_cast<py::ssize_t>(totalEv)});
        auto *ceIdPtr = ceIds.mutable_data();
        auto *ceHpPtr = ceHp.mutable_data();
        std::size_t curE = 0;
        for (const auto &v : perEnvCombatEvents) {
            for (const auto &ev : v) {
                ceIdPtr[curE * 2 + 0] = ev.env_id;
                ceIdPtr[curE * 2 + 1] = ev.combat_id;
                ceHpPtr[curE] = ev.post_hp_ratio;
                ++curE;
            }
        }

        py::dict res;
        res["obs"] = obs;
        res["reward"] = rewards;
        res["reward_components"] = rewardsComp;
        res["done"] = dones;
        res["ep_won"] = epWon;
        res["ep_floor"] = epFloor;
        res["ep_asc"] = epAsc;
        res["combat_end_ids"] = ceIds;
        res["combat_end_hp"] = ceHp;
        return res;
    }

    // 現在戦闘中の全スロットに対して C++ 並列で決定化先読み探索 (ExIt 教師) を実行し、
    // ボルツマン教師分布 teacher_probs[B, 64] と有効フラグ has_teacher[B] を一括返却する
    py::dict computeCombatExitTeacher(
        int det = 3,
        int elite_det = 4,
        int boss_det = 5,
        int intra_beam = 20,
        int inter_beam = 4,
        float temperature = 12.0f,
        std::uint64_t rng_seed = 77777
    ) const {
        py::array_t<float> probs({numEnvs, kMaxActions});
        py::array_t<bool> hasT({numEnvs});
        py::array_t<std::int64_t> bestAct({numEnvs});

        float *probPtr = probs.mutable_data();
        bool *hasPtr = hasT.mutable_data();
        std::int64_t *bestPtr = bestAct.mutable_data();
        std::memset(probPtr, 0, sizeof(float) * numEnvs * kMaxActions);
        std::memset(hasPtr, 0, sizeof(bool) * numEnvs);
        std::fill(bestPtr, bestPtr + numEnvs, static_cast<std::int64_t>(0));

        {
            py::gil_scoped_release release;
            parallelFor(numEnvs, [&](int i) {
                const auto &sl = slots[i];
                if (!sl.env.inBattle || sl.env.isDone()) return;
                const int nLegal = std::min(kMaxActions, sl.env.numLegalActions());
                if (nLegal <= 1) return;

                const bool isElite = (sl.env.gc.curRoom == Room::ELITE);
                const bool isBoss = isBossEncounter(sl.env.bc.encounter);
                const bool isHeart = (sl.env.bc.encounter == MonsterEncounter::THE_HEART);

                CombatSearchConfig cfg;
                cfg.determinizations = isBoss ? boss_det : (isElite ? elite_det : det);
                cfg.lookahead_turns = (isBoss || isElite) ? 2 : 1;
                cfg.intra_turn_beam = intra_beam;
                cfg.inter_turn_beam = inter_beam;
                cfg.max_actions_per_turn = 14;
                cfg.is_elite = isElite;
                cfg.is_boss = isBoss;
                cfg.is_heart = isHeart;
                cfg.allow_heart_budget_boost = false; // ExIt バッチ生成時は指定予算で高速回転
                cfg.rng_seed = rng_seed + static_cast<std::uint64_t>(i) * 1000003ULL + static_cast<std::uint64_t>(sl.episodeSteps) * 9176ULL;

                const auto res = searchBattleDeterminized(sl.env.bc, cfg);
                if (res.candidates.empty()) return;

                double maxSc = -1e18;
                for (const auto &c : res.candidates) {
                    if (c.action_index >= 0 && c.action_index < nLegal) {
                        maxSc = std::max(maxSc, c.mean_score);
                    }
                }
                const double invTau = 1.0 / std::max(0.5, static_cast<double>(temperature));
                double sumExp = 0.0;
                float *row = probPtr + i * kMaxActions;
                for (const auto &c : res.candidates) {
                    if (c.action_index >= 0 && c.action_index < nLegal) {
                        const double w = std::exp(std::clamp((c.mean_score - maxSc) * invTau, -40.0, 0.0));
                        row[c.action_index] = static_cast<float>(w);
                        sumExp += w;
                    }
                }
                if (sumExp > 1e-12) {
                    const float invS = static_cast<float>(1.0 / sumExp);
                    for (int a = 0; a < nLegal; ++a) {
                        row[a] *= invS;
                    }
                    hasPtr[i] = true;
                    bestPtr[i] = std::clamp(res.best_action_index, 0, nLegal - 1);
                }
            });
        }

        py::dict out;
        out["teacher_probs"] = probs;
        out["has_teacher"] = hasT;
        out["best_action"] = bestAct;
        return out;
    }

    SpireEnv cloneEnv(int idx) const {
        if (idx < 0 || idx >= numEnvs) {
            throw std::out_of_range("BatchSpireEnv::clone_env の idx が範囲外です");
        }
        return slots[idx].env.clone();
    }

    bool slotTargetHeart(int idx) const {
        if (idx < 0 || idx >= numEnvs) return defaultTargetHeart;
        return slots[idx].targetHeart;
    }

private:
    template <typename Fn>
    void parallelFor(int count, Fn &&fn) const {
        if (count <= 1 || numThreads <= 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        const int workers = std::min(numThreads, count);
        std::vector<std::thread> pool;
        pool.reserve(workers - 1);
        auto runChunk = [&](int tid) {
            for (int i = tid; i < count; i += workers) {
                fn(i);
            }
        };
        for (int t = 1; t < workers; ++t) {
            pool.emplace_back(runChunk, t);
        }
        runChunk(0);
        for (auto &th : pool) {
            th.join();
        }
    }
};

} // namespace spire::ppo
