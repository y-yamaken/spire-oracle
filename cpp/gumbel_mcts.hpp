// Amber Eye / Gumbel AlphaZero 型 C++ ネイティブ並列バッチ木探索エンジン (BatchGumbelEnv)
//
// 特徴:
// 1. 戦闘 (Micro) と非戦闘 (Macro: カードピック・マップ選択・ショップ・焚き火・ボスレリック・イベント) の
//    全意思決定を統一した Multi-World Determinized Gumbel AlphaZero (Sequential Halving + PUCT) で先読みする。
// 2. 未公開情報 (山札順・将来の敵編成・将来の報酬カード・イベント・レリック順・Act3第2ボス・未開封宝箱) を
//    ワールドごとに独立 SplitMix64 乱数で再サンプリング (determinizeSpireWorld) し、真のシード漏洩を物理的にゼロにする。
// 3. Virtual Loss を用いて B 環境 × W 並列シミュレーションの未展開葉ノードを一括収集 (最大 B*W 局面/バッチ) し、
//    Python 側の GPU (bf16/fp16) で単一バッチ推論して C++ へ書き戻すことで、Python-C++ 往復オーバーヘッドを極小化する。
// 4. 自己対戦モード (auto_reset=true) と固定シード一括評価モード (reset_fixed_panel / auto_reset=false) の双方を提供する。

#pragma once

#include "ppo_batch_env.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace spire::gumbel {

namespace py = pybind11;
using namespace sts;
using namespace spire::ppo;

// 高速 SplitMix64 乱数生成器
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}

    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double nextUnitOpen() {
        // (0, 1) 開区間の一様乱数 (Gumbel ノイズ生成で log(0) を防ぐ)
        const std::uint64_t u = (next() >> 11) | 1ULL;
        return std::clamp(static_cast<double>(u) * (1.0 / 9007199254740992.0), 1e-12, 1.0 - 1e-12);
    }
};

// 現在プレイヤーに見えている公開情報を 100% 保ったまま、未公開の将来 RNG・山札順・遭遇リストを再サンプリングする
inline void determinizeSpireWorld(SpireEnv &env, std::uint64_t worldSeed) {
    SplitMix64 sm(worldSeed ^ 0xD1B54A32D192ED03ULL);
    auto &gc = env.gc;

    // 1. 全 14 系統の隠し RNG ストリームを独立シードで置換
    gc.seed = sm.next();
    gc.aiRng = Random(sm.next());
    gc.cardRandomRng = Random(sm.next());
    gc.cardRng = Random(sm.next());
    gc.eventRng = Random(sm.next());
    gc.mathUtilRng = Random(sm.next());
    gc.merchantRng = Random(sm.next());
    gc.miscRng = Random(sm.next());
    gc.monsterHpRng = Random(sm.next());
    gc.monsterRng = Random(sm.next());
    gc.neowRng = Random(sm.next());
    gc.potionRng = Random(sm.next());
    gc.relicRng = Random(sm.next());
    gc.shuffleRng = Random(sm.next());
    gc.treasureRng = Random(sm.next());

    // 2. 未出現イベント・レリックプールをシャッフル（既に獲得済みのレリックはプールから消えているため重複しない）
    std::mt19937_64 rng(sm.next());
    std::shuffle(gc.eventList.begin(), gc.eventList.end(), rng);
    std::shuffle(gc.shrineList.begin(), gc.shrineList.end(), rng);
    std::shuffle(gc.specialOneTimeEventList.begin(), gc.specialOneTimeEventList.end(), rng);
    std::shuffle(gc.commonRelicPool.begin(), gc.commonRelicPool.end(), rng);
    std::shuffle(gc.uncommonRelicPool.begin(), gc.uncommonRelicPool.end(), rng);
    std::shuffle(gc.rareRelicPool.begin(), gc.rareRelicPool.end(), rng);
    std::shuffle(gc.shopRelicPool.begin(), gc.shopRelicPool.end(), rng);
    std::shuffle(gc.bossRelicPool.begin(), gc.bossRelicPool.end(), rng);
    std::shuffle(gc.colorlessCardPool.begin(), gc.colorlessCardPool.end(), rng);

    // 3. Act 1..3 の将来モンスター・エリート遭遇列を Easy/Hard プール境界と公開済み Act ボスを保ったまま再生成
    if (gc.act >= 1 && gc.act <= 3) {
        const MonsterEncounter visibleBoss = gc.boss;
        const int savedMonOff = gc.monsterListOffset;
        const int savedEliteOff = gc.eliteMonsterListOffset;

        gc.monsterList.clear();
        gc.eliteMonsterList.clear();
        gc.generateWeakMonsters();
        gc.generateStrongMonsters();
        gc.generateElites();

        gc.monsterListOffset = std::clamp(savedMonOff, 0, std::max(0, static_cast<int>(gc.monsterList.size()) - 1));
        gc.eliteMonsterListOffset = std::clamp(savedEliteOff, 0, std::max(0, static_cast<int>(gc.eliteMonsterList.size()) - 1));
        gc.boss = visibleBoss;

        // A20 Act 3 の未公開第 2 ボスを残り 2 種から一様再抽選
        if (gc.act == 3 && gc.ascension >= 20) {
            static constexpr MonsterEncounter act3Bosses[3] = {
                MonsterEncounter::AWAKENED_ONE,
                MonsterEncounter::TIME_EATER,
                MonsterEncounter::DONU_AND_DECA,
            };
            std::array<MonsterEncounter, 2> cands{};
            int cCnt = 0;
            for (auto b : act3Bosses) {
                if (b != visibleBoss && cCnt < 2) {
                    cands[cCnt++] = b;
                }
            }
            if (cCnt > 0) {
                gc.secondBoss = cands[static_cast<std::size_t>(sm.next() % static_cast<std::uint64_t>(cCnt))];
            }
        }
    }

    // 4. 宝箱部屋の未開封チェストの中身（事前ロール値）は未公開なので再ロール
    if (!env.inBattle && gc.screenState == ScreenState::TREASURE_ROOM) {
        gc.setupTreasureRoom();
    }

    // 5. 戦闘中なら山札の並び順と戦闘内 RNG も再サンプリング（手札・捨て札・廃棄・敵HP・公開インテントは保持）
    if (env.inBattle) {
        determinizeBattleContext(env.bc, sm.next());
    }
}

// 観測状態シグネチャ（Open-Loop 決定化木において同一の観測情報セットを共有し、異なる手札ドローは別枝に分ける）
inline std::uint64_t computeObservableSignature(const SpireEnv &env) {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](std::uint64_t v) {
        h ^= v;
        h *= 0x100000001B3ULL;
    };
    mix(env.inBattle ? 1ULL : 0ULL);
    mix(static_cast<std::uint64_t>(env.gc.screenState));
    mix(static_cast<std::uint64_t>(env.gc.act));
    mix(static_cast<std::uint64_t>(env.gc.floorNum));
    mix(static_cast<std::uint64_t>(env.numLegalActions()));

    if (env.inBattle) {
        const auto &bc = env.bc;
        mix(static_cast<std::uint64_t>(bc.turn));
        mix(static_cast<std::uint64_t>(bc.inputState));
        mix(static_cast<std::uint64_t>(bc.player.energy));
        mix(static_cast<std::uint64_t>(bc.cards.cardsInHand));
        for (int i = 0; i < std::min(10, static_cast<int>(bc.cards.cardsInHand)); ++i) {
            const auto &c = bc.cards.hand[i];
            mix((static_cast<std::uint64_t>(c.id) << 2) | (c.isUpgraded() ? 1ULL : 0ULL));
        }
        for (int i = 0; i < std::min(6, bc.monsters.monsterCount); ++i) {
            const auto &m = bc.monsters.arr[i];
            if (!m.isDeadOrEscaped()) {
                mix((static_cast<std::uint64_t>(m.id) << 8) ^ static_cast<std::uint64_t>(m.moveHistory[0]));
            }
        }
    } else if (env.gc.screenState == ScreenState::REWARDS) {
        const auto &r = env.gc.info.rewardsContainer;
        mix(static_cast<std::uint64_t>(r.cardRewardCount));
        if (r.cardRewardCount > 0) {
            for (int j = 0; j < r.cardRewards[0].size(); ++j) {
                mix(static_cast<std::uint64_t>(r.cardRewards[0][j].id));
            }
        }
    } else if (env.gc.screenState == ScreenState::EVENT_SCREEN) {
        mix(static_cast<std::uint64_t>(env.gc.curEvent));
        mix(static_cast<std::uint64_t>(env.gc.info.eventData));
    }
    return h;
}

struct GumbelSearchConfig {
    int num_sims = 64;
    int num_worlds = 8;
    int max_depth = 20;
    int gumbel_k = 16;
    int wave_size = 8;
    float c_puct = 1.5f;
    float c_scale = 4.0f;
    float discount = 0.998f;
    float hp_potential_coef = 0.10f;
    bool add_gumbel_noise = true;
};

struct ChildLink {
    int action = 0;
    std::uint64_t obsSig = 0;
    int nodeIdx = -1;
};

struct MctsNode {
    std::uint64_t obsSig = 0;
    bool expanded = false;
    int numActions = 0;
    float nnValue = 0.0f;
    std::array<bool, kMaxActions> legalMask{};
    std::array<float, kMaxActions> priorLogits{};
    std::array<float, kMaxActions> priorProbs{};
    std::array<int, kMaxActions> visits{};
    std::array<int, kMaxActions> vloss{};
    std::array<double, kMaxActions> valueSum{};
    std::vector<ChildLink> children;

    MctsNode() {
        priorLogits.fill(-1e9f);
    }
};

struct PendingSimPath {
    bool isRootOnly = false;
    int leafNodeIdx = 0;
    SpireEnv leafEnv;
    bool leafTargetHeart = true;
    std::vector<std::pair<int, int>> path; // (nodeIdx, actionIdx)
    std::vector<float> stepRewards;        // 各遷移の即時報酬
};

// GIL 解放中の C++ ワーカースレッド内で Python C-API (py::array_t) を一切触れずにフレーム・合法手マスクを計算するスタックバッファ
struct StackFrameScratch {
    std::int64_t cond[kCondDim]{};
    float global_feats[kGlobalDim]{};
    std::int64_t boss_id[1]{};
    std::int64_t card_ids[kMaxCards]{};
    std::int64_t card_zones[kMaxCards]{};
    float card_feats[kMaxCards * kCardFeatDim]{};
    bool card_mask[kMaxCards]{};
    std::int64_t relic_ids[kMaxRelics]{};
    float relic_feats[kMaxRelics * kRelicFeatDim]{};
    bool relic_mask[kMaxRelics]{};
    std::int64_t potion_ids[kMaxPotions]{};
    float potion_feats[kMaxPotions * kPotionFeatDim]{};
    bool potion_mask[kMaxPotions]{};
    std::int64_t monster_ids[kMaxMonsters]{};
    float monster_feats[kMaxMonsters * kMonsterFeatDim]{};
    bool monster_mask[kMaxMonsters]{};
    float option_feats[kMaxOptions * kOptionFeatDim]{};
    bool option_mask[kMaxOptions]{};
    std::int64_t act_verbs[kMaxActions]{};
    std::int64_t act_src_tok[kMaxActions]{};
    std::int64_t act_dst_tok[kMaxActions]{};
    float act_feats[kMaxActions * kActFeatDim]{};
    bool act_mask[kMaxActions]{};
    std::int64_t priv_draw[kPrivDrawK]{};
    bool in_combat[1]{};
    std::int32_t combat_id[1]{};

    FrameSlotPtrs ptrs() {
        return FrameSlotPtrs{
            cond, global_feats, boss_id,
            card_ids, card_zones, card_feats, card_mask,
            relic_ids, relic_feats, relic_mask,
            potion_ids, potion_feats, potion_mask,
            monster_ids, monster_feats, monster_mask,
            option_feats, option_mask,
            act_verbs, act_src_tok, act_dst_tok, act_feats, act_mask,
            priv_draw, in_combat, combat_id
        };
    }
};

// 1 環境スロット分の Gumbel AlphaZero 探索木
struct SlotTree {
    bool searchDone = true;
    int chosenAction = 0;
    float rootValue = 0.0f;
    std::array<float, kMaxActions> improvedProbs{};
    std::array<float, kMaxActions> gumbelNoise{};

    std::vector<SpireEnv> worlds;
    std::vector<MctsNode> arena;
    std::vector<int> activeRootActions;

    int simsCompleted = 0;
    int totalPhases = 1;
    int curPhase = 0;
    int phaseVisitTarget = 1;
    std::size_t rrCursor = 0;
    std::size_t worldCursor = 0;

    std::vector<PendingSimPath> pendingWave;

    void clear() {
        searchDone = true;
        chosenAction = 0;
        rootValue = 0.0f;
        improvedProbs.fill(0.0f);
        gumbelNoise.fill(0.0f);
        worlds.clear();
        arena.clear();
        activeRootActions.clear();
        simsCompleted = 0;
        totalPhases = 1;
        curPhase = 0;
        phaseVisitTarget = 1;
        rrCursor = 0;
        worldCursor = 0;
        pendingWave.clear();
    }
};

class BatchGumbelEnv {
public:
    BatchSpireEnv baseEnv;
    bool autoResetOnDone = true;
    std::vector<bool> fixedSlotFinished;
    std::vector<float> fixedSlotWon;
    std::vector<int> fixedSlotFloor;

    GumbelSearchConfig activeCfg;
    std::vector<SlotTree> trees;
    struct LeafRef {
        int slotIdx = 0;
        int waveIdx = 0;
    };
    std::vector<LeafRef> currentLeafRefs;

    BatchGumbelEnv(
        int num_envs,
        const std::string &character_name = "IRONCLAD",
        std::uint64_t start_seed = 300000,
        const std::vector<int> &ascension_schedule = {20},
        bool target_heart = true,
        int num_threads = 12,
        bool auto_single = true
    )
        : baseEnv(num_envs, character_name, start_seed, ascension_schedule, target_heart, num_threads, auto_single),
          fixedSlotFinished(std::max(1, num_envs), false),
          fixedSlotWon(std::max(1, num_envs), 0.0f),
          fixedSlotFloor(std::max(1, num_envs), 0),
          trees(std::max(1, num_envs)) {}

    int numEnvs() const { return baseEnv.numEnvs; }

    // 固定シード評価パネル（アリーナ32 / 未知64 等）を一括セットし、auto_reset=false で完走までバッチ評価できるようにする
    void resetFixedPanel(
        const std::vector<std::uint64_t> &seeds,
        const std::vector<int> &ascensions,
        const std::vector<bool> &target_hearts
    ) {
        const int n = baseEnv.numEnvs;
        if (static_cast<int>(seeds.size()) != n ||
            static_cast<int>(ascensions.size()) != n ||
            static_cast<int>(target_hearts.size()) != n) {
            throw std::invalid_argument("reset_fixed_panel の配列長は num_envs と一致している必要があります");
        }
        autoResetOnDone = false;
        std::fill(fixedSlotFinished.begin(), fixedSlotFinished.end(), false);
        std::fill(fixedSlotWon.begin(), fixedSlotWon.end(), 0.0f);
        std::fill(fixedSlotFloor.begin(), fixedSlotFloor.end(), 0);

        {
            py::gil_scoped_release release;
            runParallel(n, [&](int i) {
                auto &sl = baseEnv.slots[i];
                sl.curSeed = seeds[i];
                sl.curAsc = ascensions[i];
                sl.targetHeart = target_hearts[i];
                sl.env.reset(baseEnv.character, sl.curSeed, sl.curAsc);
                sl.episodeSteps = 0;
                sl.nextCombatId = 0;
                sl.activeCombatId = -1;
                if (sl.env.inBattle) {
                    sl.activeCombatId = sl.nextCombatId++;
                    sl.activeCombatWasElite = (sl.env.gc.curRoom == Room::ELITE);
                    sl.activeCombatWasBoss = isBossEncounter(sl.env.bc.encounter);
                }
                if (baseEnv.autoSingle) {
                    baseEnv.fastForwardSingleActions(sl, nullptr, nullptr, i);
                }
                sl.prevFloor = sl.env.floorNum();
                sl.prevKeyCount = BatchSpireEnv::countKeys(sl.env.gc);
                sl.prevHpPotential = baseEnv.hpPotential(sl.env);
                trees[i].clear();
            });
        }
    }

    void enableSelfPlayAutoReset() {
        autoResetOnDone = true;
        for (int i = 0; i < baseEnv.numEnvs; ++i) {
            if (fixedSlotFinished[i] || baseEnv.slots[i].env.isDone()) {
                baseEnv.assignNewEpisode(i);
            }
            fixedSlotFinished[i] = false;
            trees[i].clear();
        }
    }

    bool allFixedFinished() const {
        if (autoResetOnDone) return false;
        for (bool f : fixedSlotFinished) {
            if (!f) return false;
        }
        return true;
    }

    py::dict getFixedPanelResults() const {
        const int n = baseEnv.numEnvs;
        py::array_t<bool> fin({n});
        py::array_t<float> won({n});
        py::array_t<std::int32_t> fl({n});
        py::array_t<std::int64_t> sd({n});
        py::array_t<std::int32_t> asc({n});
        for (int i = 0; i < n; ++i) {
            fin.mutable_data()[i] = fixedSlotFinished[i];
            won.mutable_data()[i] = fixedSlotWon[i];
            fl.mutable_data()[i] = fixedSlotFloor[i];
            sd.mutable_data()[i] = static_cast<std::int64_t>(baseEnv.slots[i].curSeed);
            asc.mutable_data()[i] = baseEnv.slots[i].curAsc;
        }
        py::dict d;
        d["finished"] = fin;
        d["won"] = won;
        d["floor"] = fl;
        d["seed"] = sd;
        d["ascension"] = asc;
        return d;
    }

    // 全アクティブ環境の現在局面に対する Gumbel AlphaZero 探索を開始する
    void beginMoveSearch(
        int num_sims = 64,
        int num_worlds = 8,
        int max_depth = 20,
        int gumbel_k = 16,
        int wave_size = 8,
        float c_puct = 1.5f,
        float c_scale = 3.5f,
        bool add_gumbel_noise = true,
        std::uint64_t rng_seed = 12345
    ) {
        activeCfg.num_sims = std::max(2, num_sims);
        activeCfg.num_worlds = std::max(1, num_worlds);
        activeCfg.max_depth = std::max(1, max_depth);
        activeCfg.gumbel_k = std::max(2, std::min(kMaxActions, gumbel_k));
        activeCfg.wave_size = std::max(1, wave_size);
        activeCfg.c_puct = c_puct;
        activeCfg.c_scale = c_scale;
        activeCfg.discount = baseEnv.rewardGamma;
        activeCfg.hp_potential_coef = baseEnv.hpPotentialCoef;
        activeCfg.add_gumbel_noise = add_gumbel_noise;

        const int n = baseEnv.numEnvs;
        currentLeafRefs.clear();

        {
            py::gil_scoped_release release;
            runParallel(n, [&](int i) {
                auto &tr = trees[i];
                tr.clear();

                if (!autoResetOnDone && fixedSlotFinished[i]) {
                    tr.searchDone = true;
                    tr.improvedProbs[0] = 1.0f;
                    return;
                }

                const auto &sl = baseEnv.slots[i];
                if (sl.env.isDone() || sl.env.numLegalActions() <= 0) {
                    tr.searchDone = true;
                    tr.improvedProbs[0] = 1.0f;
                    return;
                }

                StackFrameScratch scratch;
                encodeEnvSlotFrame(sl.env, sl.activeCombatId, sl.targetHeart, false, scratch.ptrs());
                const bool *actMask = scratch.act_mask;
                const int nAct = std::min(kMaxActions, sl.env.numLegalActions());

                int legalCount = 0;
                int singleAct = 0;
                for (int a = 0; a < nAct; ++a) {
                    if (actMask[a]) {
                        ++legalCount;
                        singleAct = a;
                    }
                }

                if (legalCount <= 1) {
                    // ルールマスクにより合法手が1つに確定した局面は探索不要
                    tr.searchDone = true;
                    tr.chosenAction = singleAct;
                    tr.improvedProbs[singleAct] = 1.0f;
                    return;
                }

                // ルートノード 0 を初期化
                tr.searchDone = false;
                tr.arena.reserve(static_cast<std::size_t>(activeCfg.num_sims) + 4);
                MctsNode root;
                root.obsSig = computeObservableSignature(sl.env);
                root.numActions = nAct;
                for (int a = 0; a < nAct; ++a) {
                    root.legalMask[a] = actMask[a];
                }
                tr.arena.push_back(std::move(root));

                // Gumbel ノイズのサンプリング & 決定化ワールド群の生成
                SplitMix64 sm(rng_seed + static_cast<std::uint64_t>(i) * 1000003ULL + static_cast<std::uint64_t>(sl.episodeSteps) * 9176ULL);
                if (activeCfg.add_gumbel_noise) {
                    for (int a = 0; a < nAct; ++a) {
                        if (actMask[a]) {
                            const double u = sm.nextUnitOpen();
                            tr.gumbelNoise[a] = static_cast<float>(-std::log(-std::log(u)));
                        }
                    }
                }

                tr.worlds.resize(activeCfg.num_worlds);
                for (int w = 0; w < activeCfg.num_worlds; ++w) {
                    tr.worlds[w] = sl.env.clone();
                    determinizeSpireWorld(tr.worlds[w], sm.next());
                }
            });
        }
    }

    // 未評価の葉ノードバッチを並列収集し、GPU 推論用の BatchFrameArrays 辞書を返す
    py::dict collectSearchLeaves() {
        const int n = baseEnv.numEnvs;
        currentLeafRefs.clear();

        {
            py::gil_scoped_release release;
            runParallel(n, [&](int i) {
                auto &tr = trees[i];
                tr.pendingWave.clear();
                if (tr.searchDone || tr.arena.empty()) return;

                const auto &sl = baseEnv.slots[i];

                // Step A: ルートノード未展開ならまずルートのみを評価要求に出す
                if (!tr.arena[0].expanded) {
                    PendingSimPath p;
                    p.isRootOnly = true;
                    p.leafNodeIdx = 0;
                    p.leafEnv = sl.env.clone();
                    p.leafTargetHeart = sl.targetHeart;
                    tr.pendingWave.push_back(std::move(p));
                    return;
                }

                // Step B: wave_size 本の Virtual-Loss シミュレーションを走らせて未展開葉を収集
                int guards = 0;
                const int maxAttempts = activeCfg.wave_size * 3;
                while (static_cast<int>(tr.pendingWave.size()) < activeCfg.wave_size &&
                       !tr.searchDone &&
                       guards < maxAttempts) {
                    ++guards;
                    if (tr.simsCompleted + static_cast<int>(tr.pendingWave.size()) >= activeCfg.num_sims) {
                        break;
                    }
                    const int rootAct = selectRootActionForSim(tr);
                    if (rootAct < 0) {
                        break;
                    }

                    // 決定化ワールドを1つ選択してコピー
                    const SpireEnv &baseWorld = tr.worlds[tr.worldCursor % tr.worlds.size()];
                    ++tr.worldCursor;
                    SpireEnv simEnv = baseWorld.clone();

                    PendingSimPath simPath;
                    simPath.leafTargetHeart = sl.targetHeart;

                    int curNodeIdx = 0;
                    int chosenAct = rootAct;
                    bool reachedUnexpanded = false;

                    for (int depth = 0; depth < activeCfg.max_depth; ++depth) {
                        // Virtual Loss を加算
                        tr.arena[curNodeIdx].vloss[chosenAct] += 1;
                        simPath.path.emplace_back(curNodeIdx, chosenAct);

                        const float stepRew = stepSimEnvWithReward(simEnv, chosenAct, sl.targetHeart);
                        simPath.stepRewards.push_back(stepRew);

                        // 終端到達なら GPU 推論不要でその場で確定価値 0 をバックアップ！
                        if (simEnv.isDone() || simEnv.numLegalActions() <= 0) {
                            backupCompletedPath(tr, simPath, 0.0f);
                            ++tr.simsCompleted;
                            maybeAdvanceHalvingPhase(tr);
                            break;
                        }

                        // 観測シグネチャに対応する子ノードを検索または新規作成
                        const std::uint64_t sig = computeObservableSignature(simEnv);
                        int childIdx = findChildNode(tr.arena[curNodeIdx], chosenAct, sig);
                        if (childIdx < 0) {
                            childIdx = createChildNode(tr, curNodeIdx, chosenAct, sig, simEnv, sl.targetHeart);
                        }

                        if (!tr.arena[childIdx].expanded || depth + 1 >= activeCfg.max_depth) {
                            // 葉ノードとして GPU 推論バッチへ登録 (Virtual Loss は submit 時まで維持)
                            simPath.leafNodeIdx = childIdx;
                            simPath.leafEnv = std::move(simEnv);
                            tr.pendingWave.push_back(std::move(simPath));
                            reachedUnexpanded = true;
                            break;
                        }

                        // 展開済み内部ノードなら PUCT で次の手を選択
                        curNodeIdx = childIdx;
                        chosenAct = selectInteriorPuctAction(tr.arena[curNodeIdx]);
                        if (chosenAct < 0) {
                            backupCompletedPath(tr, simPath, tr.arena[curNodeIdx].nnValue);
                            ++tr.simsCompleted;
                            maybeAdvanceHalvingPhase(tr);
                            break;
                        }
                    }
                    (void)reachedUnexpanded;
                }

                if (tr.pendingWave.empty() && tr.simsCompleted >= activeCfg.num_sims) {
                    finalizeSlotTree(tr);
                }
            });
        }

        for (int i = 0; i < n; ++i) {
            const int wSz = static_cast<int>(trees[i].pendingWave.size());
            for (int w = 0; w < wSz; ++w) {
                currentLeafRefs.push_back(LeafRef{i, w});
            }
        }

        const int totalLeaves = static_cast<int>(currentLeafRefs.size());
        if (totalLeaves == 0) {
            // 残っている未完了ツリーがあれば確定させる
            for (int i = 0; i < n; ++i) {
                if (!trees[i].searchDone) {
                    finalizeSlotTree(trees[i]);
                }
            }
            py::dict out;
            out["done"] = true;
            out["num_leaves"] = 0;
            return out;
        }

        BatchFrameArrays leafFrames(totalLeaves);
        std::vector<FrameSlotPtrs> leafSlotPtrs;
        leafSlotPtrs.reserve(totalLeaves);
        for (int m = 0; m < totalLeaves; ++m) {
            leafSlotPtrs.push_back(leafFrames.slotPtrs(m));
        }
        {
            py::gil_scoped_release release;
            runParallel(totalLeaves, [&](int m) {
                const auto ref = currentLeafRefs[m];
                const auto &pw = trees[ref.slotIdx].pendingWave[ref.waveIdx];
                encodeEnvSlotFrame(pw.leafEnv, 0, pw.leafTargetHeart, false, leafSlotPtrs[m]);
            });
        }

        py::dict out;
        out["done"] = false;
        out["num_leaves"] = totalLeaves;
        out["obs"] = leafFrames.toPyDict();
        return out;
    }

    // Python GPU で推論した葉ノードの対数確率 log_probs[M, 64] と価値 values[M] を C++ 探索木へ一括反映する
    void submitSearchLeaves(
        py::array_t<float, py::array::c_style | py::array::forcecast> log_probs,
        py::array_t<float, py::array::c_style | py::array::forcecast> values
    ) {
        const int totalLeaves = static_cast<int>(currentLeafRefs.size());
        if (totalLeaves == 0) return;
        if (log_probs.shape(0) < totalLeaves || log_probs.shape(1) < kMaxActions || values.shape(0) < totalLeaves) {
            throw std::invalid_argument("submit_search_leaves のテンソル形状が num_leaves と一致しません");
        }

        const float *lpPtr = log_probs.data();
        const float *vPtr = values.data();

        // 各スロットに属するインデックス範囲を集約してスロット並列でロックフリー更新
        std::vector<std::vector<int>> perSlotIndices(baseEnv.numEnvs);
        for (int m = 0; m < totalLeaves; ++m) {
            perSlotIndices[currentLeafRefs[m].slotIdx].push_back(m);
        }

        {
            py::gil_scoped_release release;
            runParallel(baseEnv.numEnvs, [&](int i) {
                const auto &mList = perSlotIndices[i];
                if (mList.empty()) return;
                auto &tr = trees[i];

                for (int m : mList) {
                    const int wIdx = currentLeafRefs[m].waveIdx;
                    const auto &pw = tr.pendingWave[wIdx];
                    const float *rowLp = lpPtr + m * kMaxActions;
                    const float leafV = vPtr[m];

                    MctsNode &node = tr.arena[pw.leafNodeIdx];
                    if (!node.expanded) {
                        expandNodeWithLogProbs(node, rowLp, leafV);
                    }

                    if (pw.isRootOnly) {
                        initRootSequentialHalving(tr);
                    } else {
                        backupCompletedPath(tr, pw, leafV);
                        ++tr.simsCompleted;
                    }
                }
                tr.pendingWave.clear();
                maybeAdvanceHalvingPhase(tr);
                if (tr.simsCompleted >= activeCfg.num_sims || tr.activeRootActions.empty()) {
                    finalizeSlotTree(tr);
                }
            });
        }
        currentLeafRefs.clear();
    }

    // 探索が完了した全スロットについて、(遷移前観測, 改善方策分布 π_improved, 探索価値, 選択行動) を確定し環境を1手進める
    py::dict finishMoveAndStep(float temperature = 0.0f, bool include_privileged = true, std::uint64_t rng_seed = 54321) {
        const int n = baseEnv.numEnvs;
        for (int i = 0; i < n; ++i) {
            if (!trees[i].searchDone) {
                finalizeSlotTree(trees[i]);
            }
        }

        // 遷移前の現在観測フレームを記録（非対称 Critic 学習用の priv_draw_order も含められる）
        py::dict preObs = baseEnv.observe(include_privileged);

        py::array_t<std::int64_t> chosenActs({n});
        py::array_t<float> impProbs({n, kMaxActions});
        py::array_t<float> rootVals({n});
        py::array_t<bool> activeMask({n});

        auto *actPtr = chosenActs.mutable_data();
        auto *probPtr = impProbs.mutable_data();
        auto *valPtr = rootVals.mutable_data();
        auto *actvPtr = activeMask.mutable_data();

        std::vector<int> stepVec(n, 0);
        SplitMix64 sm(rng_seed);

        for (int i = 0; i < n; ++i) {
            const auto &tr = trees[i];
            const bool isActive = autoResetOnDone || !fixedSlotFinished[i];
            actvPtr[i] = isActive;
            valPtr[i] = tr.rootValue;
            std::memcpy(probPtr + i * kMaxActions, tr.improvedProbs.data(), sizeof(float) * kMaxActions);

            int act = tr.chosenAction;
            if (isActive && temperature > 1e-4f) {
                // 序盤の探索多様性用に π_improved^(1/T) からサンプリング
                double weights[kMaxActions]{};
                double wSum = 0.0;
                const double invT = 1.0 / static_cast<double>(temperature);
                for (int a = 0; a < kMaxActions; ++a) {
                    if (tr.improvedProbs[a] > 1e-7f) {
                        weights[a] = std::pow(static_cast<double>(tr.improvedProbs[a]), invT);
                        wSum += weights[a];
                    }
                }
                if (wSum > 1e-12) {
                    double r = sm.nextUnitOpen() * wSum;
                    for (int a = 0; a < kMaxActions; ++a) {
                        r -= weights[a];
                        if (r <= 0.0) {
                            act = a;
                            break;
                        }
                    }
                }
            }
            actPtr[i] = act;
            stepVec[i] = act;
        }

        if (autoResetOnDone) {
            py::dict stepOut = baseEnv.step(stepVec, include_privileged);
            stepOut["pre_obs"] = preObs;
            stepOut["actions"] = chosenActs;
            stepOut["improved_probs"] = impProbs;
            stepOut["root_values"] = rootVals;
            stepOut["slot_active"] = activeMask;
            return stepOut;
        }

        // 固定シード評価パネルモード (終了したスロットはリセットせず結果を確定保持)
        {
            py::gil_scoped_release release;
            runParallel(n, [&](int i) {
                if (fixedSlotFinished[i]) return;
                auto &sl = baseEnv.slots[i];
                const int nLegal = sl.env.numLegalActions();
                if (!sl.env.isDone() && nLegal > 0) {
                    const int actIdx = std::clamp(stepVec[i], 0, nLegal - 1);
                    sl.env.step(actIdx);
                    ++sl.episodeSteps;
                    if (baseEnv.autoSingle && !sl.env.isDone()) {
                        baseEnv.fastForwardSingleActions(sl, nullptr, nullptr, i);
                    }
                }
                const bool hitCap = (sl.episodeSteps >= 2600) || (!sl.env.isDone() && sl.env.numLegalActions() <= 0);
                if (sl.env.isDone() || hitCap) {
                    const bool rawWin = (sl.env.gc.outcome == GameOutcome::PLAYER_VICTORY);
                    const bool trueWin = rawWin && (!sl.targetHeart || sl.env.gc.act >= 4 || sl.env.floorNum() >= 54);
                    fixedSlotFinished[i] = true;
                    fixedSlotWon[i] = trueWin ? 1.0f : 0.0f;
                    fixedSlotFloor[i] = sl.env.floorNum();
                }
            });
        }

        py::dict out;
        out["pre_obs"] = preObs;
        out["actions"] = chosenActs;
        out["improved_probs"] = impProbs;
        out["root_values"] = rootVals;
        out["slot_active"] = activeMask;
        out["panel_done"] = allFixedFinished();
        return out;
    }

private:
    template <typename Fn>
    void runParallel(int count, Fn &&fn) const {
        if (count <= 1 || baseEnv.numThreads <= 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        const int workers = std::min(baseEnv.numThreads, count);
        std::vector<std::thread> pool;
        pool.reserve(workers - 1);
        auto chunk = [&](int tid) {
            for (int i = tid; i < count; i += workers) {
                fn(i);
            }
        };
        for (int t = 1; t < workers; ++t) {
            pool.emplace_back(chunk, t);
        }
        chunk(0);
        for (auto &th : pool) {
            th.join();
        }
    }

    float simHpPotential(const SpireEnv &e) const {
        if (e.isDone()) return 0.0f;
        const float ratio = std::clamp(
            static_cast<float>(e.curHp()) / static_cast<float>(std::max(1, e.maxHp())),
            0.0f,
            1.0f
        );
        return activeCfg.hp_potential_coef * ratio;
    }

    // MCTS シミュレーション内で 1 手実行 + 自明 1 択フレーム早送りし、BatchSpireEnv と完全同スケールの即時報酬を返す
    float stepSimEnvWithReward(SpireEnv &e, int actionIdx, bool targetHeart) const {
        const int nLegal = e.numLegalActions();
        if (e.isDone() || nLegal <= 0) return 0.0f;

        const float phiBefore = simHpPotential(e);
        float rProg = 0.0f;
        float rWin = 0.0f;
        float rSurv = 0.0f;

        auto doStep = [&](int aIdx) {
            const bool wasInB = e.inBattle;
            const bool wasElite = (e.gc.curRoom == Room::ELITE);
            const bool wasBoss = wasInB && isBossEncounter(e.bc.encounter);
            const int flBefore = e.floorNum();
            const int keysBefore = BatchSpireEnv::countKeys(e.gc);

            e.step(aIdx);

            const int flAfter = e.floorNum();
            const int keysAfter = BatchSpireEnv::countKeys(e.gc);
            if (flAfter > flBefore) {
                rProg += 0.01f * static_cast<float>(flAfter - flBefore);
            }
            if (targetHeart && keysAfter > keysBefore) {
                rProg += 0.035f * static_cast<float>(keysAfter - keysBefore);
            }
            if (wasInB && !e.inBattle) {
                const bool alive = (e.gc.outcome != GameOutcome::PLAYER_LOSS && e.curHp() > 0);
                if (alive) {
                    const float postHp = std::clamp(
                        static_cast<float>(e.curHp()) / static_cast<float>(std::max(1, e.maxHp())),
                        0.0f,
                        1.0f
                    );
                    if (wasBoss) rProg += 0.100f + 0.020f * postHp;
                    else if (wasElite) rProg += 0.025f + 0.015f * postHp;
                    else rProg += 0.008f + 0.012f * postHp;
                }
            }
        };

        doStep(std::clamp(actionIdx, 0, nLegal - 1));
        int guard = 0;
        while (!e.isDone() && e.numLegalActions() == 1 && guard < 64) {
            doStep(0);
            ++guard;
        }

        if (e.isDone() || e.numLegalActions() <= 0) {
            const bool rawWin = (e.gc.outcome == GameOutcome::PLAYER_VICTORY);
            const bool trueWin = rawWin && (!targetHeart || e.gc.act >= 4 || e.floorNum() >= 54);
            if (trueWin) rWin += 1.0f;
            else rSurv -= 0.10f;
            rSurv += (0.0f - phiBefore);
        } else {
            const float phiAfter = simHpPotential(e);
            rSurv += (activeCfg.discount * phiAfter - phiBefore);
        }
        return rWin + rProg + rSurv;
    }

    static int findChildNode(const MctsNode &parent, int action, std::uint64_t sig) {
        for (const auto &c : parent.children) {
            if (c.action == action && c.obsSig == sig) {
                return c.nodeIdx;
            }
        }
        return -1;
    }

    static int createChildNode(
        SlotTree &tr,
        int parentIdx,
        int action,
        std::uint64_t sig,
        const SpireEnv &simEnv,
        bool targetHeart
    ) {
        StackFrameScratch scratch;
        encodeEnvSlotFrame(simEnv, 0, targetHeart, false, scratch.ptrs());
        const bool *maskPtr = scratch.act_mask;
        const int nAct = std::min(kMaxActions, simEnv.numLegalActions());

        MctsNode child;
        child.obsSig = sig;
        child.numActions = nAct;
        for (int a = 0; a < nAct; ++a) {
            child.legalMask[a] = maskPtr[a];
        }
        const int newIdx = static_cast<int>(tr.arena.size());
        tr.arena.push_back(std::move(child));
        tr.arena[parentIdx].children.push_back(ChildLink{action, sig, newIdx});
        return newIdx;
    }

    static void expandNodeWithLogProbs(MctsNode &node, const float *rowLp, float value) {
        node.nnValue = value;
        float maxLp = -1e9f;
        for (int a = 0; a < node.numActions; ++a) {
            if (node.legalMask[a]) {
                maxLp = std::max(maxLp, rowLp[a]);
            }
        }
        double sumExp = 0.0;
        for (int a = 0; a < node.numActions; ++a) {
            if (node.legalMask[a]) {
                const double w = std::exp(std::clamp(static_cast<double>(rowLp[a] - maxLp), -40.0, 0.0));
                node.priorProbs[a] = static_cast<float>(w);
                sumExp += w;
            } else {
                node.priorProbs[a] = 0.0f;
                node.priorLogits[a] = -1e9f;
            }
        }
        if (sumExp > 1e-12) {
            const float invS = static_cast<float>(1.0 / sumExp);
            for (int a = 0; a < node.numActions; ++a) {
                if (node.legalMask[a]) {
                    node.priorProbs[a] *= invS;
                    node.priorLogits[a] = std::log(std::max(1e-8f, node.priorProbs[a]));
                }
            }
        }
        node.expanded = true;
    }

    // Danihelka et al. (2022) V_mix (未訪問行動の Completed Q 補完値)
    static float computeMixedValue(const MctsNode &node) {
        int sumN = 0;
        double visitedPiSum = 0.0;
        double weightedQSum = 0.0;
        for (int a = 0; a < node.numActions; ++a) {
            if (!node.legalMask[a]) continue;
            const int n = node.visits[a];
            if (n > 0) {
                sumN += n;
                const double q = node.valueSum[a] / static_cast<double>(n);
                visitedPiSum += static_cast<double>(node.priorProbs[a]);
                weightedQSum += static_cast<double>(node.priorProbs[a]) * q;
            }
        }
        if (sumN == 0 || visitedPiSum <= 1e-9) {
            return node.nnValue;
        }
        const double qPi = weightedQSum / visitedPiSum;
        return static_cast<float>(
            (static_cast<double>(node.nnValue) + static_cast<double>(sumN) * qPi) /
            (1.0 + static_cast<double>(sumN))
        );
    }

    void initRootSequentialHalving(SlotTree &tr) const {
        const auto &root = tr.arena[0];
        std::vector<std::pair<float, int>> scored;
        for (int a = 0; a < root.numActions; ++a) {
            if (root.legalMask[a]) {
                scored.emplace_back(tr.gumbelNoise[a] + root.priorLogits[a], a);
            }
        }
        std::sort(scored.begin(), scored.end(), [](const auto &lhs, const auto &rhs) {
            return lhs.first > rhs.first;
        });

        const int m = std::min(static_cast<int>(scored.size()), activeCfg.gumbel_k);
        tr.activeRootActions.clear();
        for (int i = 0; i < m; ++i) {
            tr.activeRootActions.push_back(scored[i].second);
        }

        int phases = 1;
        int tmp = m;
        while (tmp > 1) {
            tmp = (tmp + 1) / 2;
            ++phases;
        }
        tr.totalPhases = std::max(1, phases - 1);
        tr.curPhase = 0;
        const int perPhaseBudget = std::max(1, activeCfg.num_sims / tr.totalPhases);
        tr.phaseVisitTarget = std::max(1, perPhaseBudget / std::max(1, m));
        tr.rrCursor = 0;
    }

    int selectRootActionForSim(SlotTree &tr) const {
        if (tr.activeRootActions.empty()) return -1;
        const auto &root = tr.arena[0];
        const std::size_t m = tr.activeRootActions.size();

        // 現フェーズの目標訪問数に未達の候補をラウンドロビンで選択
        for (std::size_t k = 0; k < m; ++k) {
            const int act = tr.activeRootActions[(tr.rrCursor + k) % m];
            if (root.visits[act] + root.vloss[act] < tr.phaseVisitTarget) {
                tr.rrCursor = (tr.rrCursor + k + 1) % m;
                return act;
            }
        }
        // 全候補が現在フェーズの目標数に達している（Virtual Loss 消化待ち中）場合も均等に割り振る
        const int act = tr.activeRootActions[tr.rrCursor % m];
        tr.rrCursor = (tr.rrCursor + 1) % m;
        return act;
    }

    void maybeAdvanceHalvingPhase(SlotTree &tr) const {
        if (tr.arena.empty() || tr.activeRootActions.size() <= 1) return;
        const auto &root = tr.arena[0];

        for (int act : tr.activeRootActions) {
            if (root.vloss[act] > 0 || root.visits[act] < tr.phaseVisitTarget) {
                return;
            }
        }

        // 現フェーズ完了: Gumbel + log π + c_scale * (N / (N + 2)) * normalized_Q で上位半分に絞り込む
        // 確率的ドロー順環境での少数訪問 (N=1..2) 外れ値による Prior 破壊を Empirical-Bayes 訪問信頼度で防止
        const float vMix = computeMixedValue(root);
        float minQ = vMix;
        float maxQ = vMix;
        for (int a = 0; a < root.numActions; ++a) {
            if (root.legalMask[a] && root.visits[a] > 0) {
                const float q = static_cast<float>(root.valueSum[a] / static_cast<double>(root.visits[a]));
                minQ = std::min(minQ, q);
                maxQ = std::max(maxQ, q);
            }
        }
        const float qSpan = std::max(0.025f, maxQ - minQ);

        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(tr.activeRootActions.size());
        for (int act : tr.activeRootActions) {
            const int n = root.visits[act];
            const float q = (n > 0)
                ? static_cast<float>(root.valueSum[act] / static_cast<double>(n))
                : vMix;
            const float visitConf = static_cast<float>(n) / (static_cast<float>(n) + 1.5f);
            const float normAdv = visitConf * ((q - vMix) / qSpan);
            const float sigma = tr.gumbelNoise[act] + root.priorLogits[act] + activeCfg.c_scale * normAdv;
            ranked.emplace_back(sigma, act);
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto &lhs, const auto &rhs) {
            return lhs.first > rhs.first;
        });

        const int keep = std::max(1, (static_cast<int>(ranked.size()) + 1) / 2);
        tr.activeRootActions.clear();
        for (int i = 0; i < keep; ++i) {
            tr.activeRootActions.push_back(ranked[i].second);
        }
        ++tr.curPhase;

        const int remSims = std::max(1, activeCfg.num_sims - tr.simsCompleted);
        const int remPhases = std::max(1, tr.totalPhases - tr.curPhase);
        const int addVisits = std::max(1, (remSims / remPhases) / keep);
        int maxCurV = 0;
        for (int act : tr.activeRootActions) {
            maxCurV = std::max(maxCurV, root.visits[act]);
        }
        tr.phaseVisitTarget = maxCurV + addVisits;
        tr.rrCursor = 0;
    }

    int selectInteriorPuctAction(const MctsNode &node) const {
        const float vMix = computeMixedValue(node);
        float minQ = vMix;
        float maxQ = vMix;
        int totalN = 0;
        for (int a = 0; a < node.numActions; ++a) {
            if (!node.legalMask[a]) continue;
            totalN += node.visits[a] + node.vloss[a];
            if (node.visits[a] > 0) {
                const float q = static_cast<float>(node.valueSum[a] / static_cast<double>(node.visits[a]));
                minQ = std::min(minQ, q);
                maxQ = std::max(maxQ, q);
            }
        }
        const float qSpan = std::max(0.025f, maxQ - minQ);
        const float sqrtTot = std::sqrt(static_cast<float>(1 + totalN));

        int bestAct = -1;
        float bestScore = -1e18f;
        for (int a = 0; a < node.numActions; ++a) {
            if (!node.legalMask[a]) continue;
            const int n = node.visits[a];
            const int vl = node.vloss[a];
            const int effN = n + vl;
            // Virtual Loss 中は悲観値 (vMix - 0.25 * qSpan) を仮加算して並列探索の枝分散を促す
            const double pessimSum = node.valueSum[a] + static_cast<double>(vl) * static_cast<double>(vMix - 0.25f * qSpan);
            const float q = (effN > 0) ? static_cast<float>(pessimSum / static_cast<double>(effN)) : vMix;
            const float qNorm = (q - vMix) / qSpan;
            const float u = activeCfg.c_puct * node.priorProbs[a] * (sqrtTot / static_cast<float>(1 + effN));
            const float sc = qNorm + u;
            if (sc > bestScore) {
                bestScore = sc;
                bestAct = a;
            }
        }
        return bestAct;
    }

    void backupCompletedPath(SlotTree &tr, const PendingSimPath &simPath, float leafValue) const {
        double G = static_cast<double>(leafValue);
        const int steps = static_cast<int>(simPath.path.size());
        for (int d = steps - 1; d >= 0; --d) {
            G = static_cast<double>(simPath.stepRewards[d]) + static_cast<double>(activeCfg.discount) * G;
            const int nIdx = simPath.path[d].first;
            const int aIdx = simPath.path[d].second;
            auto &nd = tr.arena[nIdx];
            nd.vloss[aIdx] = std::max(0, nd.vloss[aIdx] - 1);
            nd.visits[aIdx] += 1;
            nd.valueSum[aIdx] += G;
        }
    }

    void finalizeSlotTree(SlotTree &tr) const {
        if (tr.searchDone) return;
        if (tr.arena.empty() || !tr.arena[0].expanded) {
            tr.searchDone = true;
            tr.chosenAction = 0;
            tr.improvedProbs[0] = 1.0f;
            return;
        }

        const auto &root = tr.arena[0];
        const float vMix = computeMixedValue(root);
        tr.rootValue = vMix;

        float minQ = vMix;
        float maxQ = vMix;
        for (int a = 0; a < root.numActions; ++a) {
            if (root.legalMask[a] && root.visits[a] > 0) {
                const float q = static_cast<float>(root.valueSum[a] / static_cast<double>(root.visits[a]));
                minQ = std::min(minQ, q);
                maxQ = std::max(maxQ, q);
            }
        }
        const float qSpan = std::max(0.025f, maxQ - minQ);

        // 1. Gumbel AlphaZero Completed-Q 改善方策ターゲット
        // π_improved(a) = softmax(log π(a) + c_scale * (N(a)/(N(a)+1.5)) * (Q_hat(a) - V_mix) / qSpan)
        float maxImpLogit = -1e9f;
        std::array<float, kMaxActions> impLogits{};
        impLogits.fill(-1e9f);
        for (int a = 0; a < root.numActions; ++a) {
            if (!root.legalMask[a]) continue;
            const int n = root.visits[a];
            const float qHat = (n > 0)
                ? static_cast<float>(root.valueSum[a] / static_cast<double>(n))
                : vMix;
            const float visitConf = static_cast<float>(n) / (static_cast<float>(n) + 1.5f);
            const float lg = root.priorLogits[a] + activeCfg.c_scale * visitConf * ((qHat - vMix) / qSpan);
            impLogits[a] = lg;
            maxImpLogit = std::max(maxImpLogit, lg);
        }

        double sumW = 0.0;
        tr.improvedProbs.fill(0.0f);
        for (int a = 0; a < root.numActions; ++a) {
            if (root.legalMask[a]) {
                const double w = std::exp(std::clamp(static_cast<double>(impLogits[a] - maxImpLogit), -40.0, 0.0));
                tr.improvedProbs[a] = static_cast<float>(w);
                sumW += w;
            }
        }
        if (sumW > 1e-12) {
            const float invW = static_cast<float>(1.0 / sumW);
            for (int a = 0; a < root.numActions; ++a) {
                tr.improvedProbs[a] *= invW;
            }
        }

        // 2. Sequential Halving 最終候補から最良手を選択
        int bestAct = 0;
        float bestSigma = -1e18f;
        const auto &cands = tr.activeRootActions;
        if (!cands.empty()) {
            for (int act : cands) {
                const float qHat = (root.visits[act] > 0)
                    ? static_cast<float>(root.valueSum[act] / static_cast<double>(root.visits[act]))
                    : vMix;
                const float sigma = tr.gumbelNoise[act] + impLogits[act];
                if (sigma > bestSigma) {
                    bestSigma = sigma;
                    bestAct = act;
                }
                (void)qHat;
            }
        } else {
            for (int a = 0; a < root.numActions; ++a) {
                if (root.legalMask[a] && tr.improvedProbs[a] > bestSigma) {
                    bestSigma = tr.improvedProbs[a];
                    bestAct = a;
                }
            }
        }

        tr.chosenAction = bestAct;
        tr.searchDone = true;
    }
};

} // namespace spire::gumbel
