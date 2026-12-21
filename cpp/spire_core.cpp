// Slay the Spire 高速シミュレーター Python バインディング（spire_core）
// sts_lightspeed をラップし、戦闘（ミクロ）・非戦闘（マクロ）を統一的にステップ実行でき、
// 不完全情報探索エンジン（search_battle）、決定化（determinize_battle）、高速コピー（clone）を提供する。

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "battle_snapshot.hpp"
#include "combat_search.hpp"
#include "snapshot_parity.hpp"

#include "combat/BattleContext.h"
#include "constants/Cards.h"
#include "constants/CharacterClasses.h"
#include "constants/Events.h"
#include "constants/MonsterEncounters.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/Rooms.h"
#include "game/GameContext.h"
#include "sim/PrintHelpers.h"
#include "sim/search/Action.h"
#include "sim/search/GameAction.h"

namespace py = pybind11;

namespace spire {

using namespace sts;

// 画面状態名を文字列に変換
static std::string screenStateToString(ScreenState s) {
    switch (s) {
        case ScreenState::EVENT_SCREEN: return "EVENT_SCREEN";
        case ScreenState::REWARDS: return "REWARDS";
        case ScreenState::BOSS_RELIC_REWARDS: return "BOSS_RELIC_REWARDS";
        case ScreenState::CARD_SELECT: return "CARD_SELECT";
        case ScreenState::MAP_SCREEN: return "MAP_SCREEN";
        case ScreenState::TREASURE_ROOM: return "TREASURE_ROOM";
        case ScreenState::REST_ROOM: return "REST_ROOM";
        case ScreenState::SHOP_ROOM: return "SHOP_ROOM";
        case ScreenState::BATTLE: return "BATTLE";
        default: return "INVALID";
    }
}

// ランの勝敗状態を文字列に変換
static std::string outcomeToString(GameOutcome o) {
    switch (o) {
        case GameOutcome::PLAYER_VICTORY: return "VICTORY";
        case GameOutcome::PLAYER_LOSS: return "LOSS";
        default: return "UNDECIDED";
    }
}

// 戦闘の勝敗状態を文字列に変換
static std::string battleOutcomeToString(Outcome o) {
    switch (o) {
        case Outcome::PLAYER_VICTORY: return "VICTORY";
        case Outcome::PLAYER_LOSS: return "LOSS";
        default: return "UNDECIDED";
    }
}

// 部屋種別を文字列に変換
static std::string roomToString(Room r) {
    switch (r) {
        case Room::SHOP: return "SHOP";
        case Room::REST: return "REST";
        case Room::EVENT: return "EVENT";
        case Room::ELITE: return "ELITE";
        case Room::MONSTER: return "MONSTER";
        case Room::TREASURE: return "TREASURE";
        case Room::BOSS: return "BOSS";
        case Room::BOSS_TREASURE: return "BOSS_TREASURE";
        case Room::NONE: return "NONE";
        default: return "INVALID";
    }
}

// カード選択画面の種類を文字列に変換
static std::string cardSelectTypeToString(CardSelectScreenType t) {
    switch (t) {
        case CardSelectScreenType::TRANSFORM: return "TRANSFORM";
        case CardSelectScreenType::TRANSFORM_UPGRADE: return "TRANSFORM_UPGRADE";
        case CardSelectScreenType::UPGRADE: return "UPGRADE";
        case CardSelectScreenType::REMOVE: return "REMOVE";
        case CardSelectScreenType::DUPLICATE: return "DUPLICATE";
        case CardSelectScreenType::OBTAIN: return "OBTAIN";
        case CardSelectScreenType::BOTTLE: return "BOTTLE";
        case CardSelectScreenType::BONFIRE_SPIRITS: return "BONFIRE_SPIRITS";
        default: return "INVALID";
    }
}

// キャラクター文字列を列挙体に変換
static CharacterClass parseCharacter(const std::string &name) {
    if (name == "IRONCLAD" || name == "ironclad") return CharacterClass::IRONCLAD;
    if (name == "SILENT" || name == "silent") return CharacterClass::SILENT;
    if (name == "DEFECT" || name == "defect") return CharacterClass::DEFECT;
    if (name == "WATCHER" || name == "watcher") return CharacterClass::WATCHER;
    throw std::invalid_argument("未対応のキャラクター名です: " + name);
}

// 非戦闘行動の人間可読ラベルを生成する（思考可視化用）
static std::string describeGameAction(const GameContext &gc, const search::GameAction &a) {
    std::ostringstream oss;
    switch (gc.screenState) {
        case ScreenState::MAP_SCREEN: {
            if (gc.curMapNodeY == 14) {
                oss << "Move to Boss";
            } else {
                const int nextY = gc.curMapNodeY + 1;
                const int nextX = a.getIdx1();
                const auto room = gc.map->getNode(nextX, nextY).room;
                const bool isBurning = (gc.map->burningEliteX == nextX && gc.map->burningEliteY == nextY);
                oss << "Map (" << nextX << "," << nextY << ") " << roomToString(room)
                    << (isBurning ? " [BURNING]" : "");
            }
            break;
        }
        case ScreenState::REWARDS: {
            using RT = search::GameAction::RewardsActionType;
            const auto &r = gc.info.rewardsContainer;
            switch (a.getRewardsActionType()) {
                case RT::GOLD:
                    oss << "Take Gold";
                    break;
                case RT::CARD: {
                    int rewardIdx = a.getIdx1();
                    int cardIdx = a.getIdx2();
                    if (rewardIdx < r.cardRewardCount && cardIdx < r.cardRewards[rewardIdx].size()) {
                        const auto &c = r.cardRewards[rewardIdx][cardIdx];
                        oss << "Pick Card: " << c.getName() << (c.isUpgraded() ? "+" : "");
                    } else {
                        oss << "Pick Card (" << rewardIdx << "," << cardIdx << ")";
                    }
                    break;
                }
                case RT::RELIC: {
                    int idx = a.getIdx1();
                    if (idx < r.relicCount) {
                        oss << "Take Relic: " << getRelicName(r.relics[idx]);
                    } else {
                        oss << "Take Relic #" << idx;
                    }
                    break;
                }
                case RT::POTION: {
                    int idx = a.getIdx1();
                    if (idx < r.potionCount) {
                        oss << "Take Potion: " << getPotionName(r.potions[idx]);
                    } else {
                        oss << "Take Potion #" << idx;
                    }
                    break;
                }
                case RT::KEY:
                    oss << (r.sapphireKey ? "Take Key (Sapphire)" : "Take Key (Emerald)");
                    break;
                case RT::SKIP:
                    oss << "Proceed / Skip Rewards";
                    break;
                default:
                    oss << "Reward Action " << a.bits;
                    break;
            }
            break;
        }
        case ScreenState::BOSS_RELIC_REWARDS: {
            int idx = a.getIdx1();
            if (idx >= 0 && idx < 3) {
                oss << "Boss Relic: " << getRelicName(gc.info.bossRelics[idx]);
            } else {
                oss << "Skip Boss Relic";
            }
            break;
        }
        case ScreenState::REST_ROOM: {
            static const char *restNames[] = {
                "Rest (Heal)", "Smith (Upgrade)", "Recall (Ruby Key)",
                "Lift (Girya)", "Toke (Peace Pipe)", "Dig (Shovel)", "Proceed"
            };
            int idx = a.getIdx1();
            if (idx >= 0 && idx < 7) {
                oss << restNames[idx];
            } else {
                oss << "Rest Action #" << idx;
            }
            break;
        }
        case ScreenState::SHOP_ROOM: {
            using RT = search::GameAction::RewardsActionType;
            const auto &s = gc.info.shop;
            switch (a.getRewardsActionType()) {
                case RT::CARD: {
                    int idx = a.getIdx1();
                    oss << "Buy Card: " << s.cards[idx].getName()
                        << (s.cards[idx].isUpgraded() ? "+" : "")
                        << " (" << s.cardPrice(idx) << "g)";
                    break;
                }
                case RT::RELIC: {
                    int idx = a.getIdx1();
                    oss << "Buy Relic: " << getRelicName(s.relics[idx])
                        << " (" << s.relicPrice(idx) << "g)";
                    break;
                }
                case RT::POTION: {
                    int idx = a.getIdx1();
                    oss << "Buy Potion: " << getPotionName(s.potions[idx])
                        << " (" << s.potionPrice(idx) << "g)";
                    break;
                }
                case RT::CARD_REMOVE:
                    oss << "Remove Card (" << s.removeCost << "g)";
                    break;
                case RT::SKIP:
                    oss << "Leave Shop";
                    break;
                default:
                    oss << "Shop Action " << a.bits;
                    break;
            }
            break;
        }
        case ScreenState::CARD_SELECT: {
            int idx = a.getIdx1();
            if (idx >= 0 && idx < gc.info.toSelectCards.size()) {
                const auto &c = gc.info.toSelectCards[idx].card;
                oss << "Select Card: " << c.getName() << (c.isUpgraded() ? "+" : "");
            } else {
                oss << "Select Card #" << idx;
            }
            break;
        }
        case ScreenState::TREASURE_ROOM:
            oss << (a.getIdx1() == 0 ? "Open Chest" : "Skip Chest");
            break;
        case ScreenState::EVENT_SCREEN:
            oss << "Event Option #" << a.getIdx1();
            break;
        default:
            oss << "GameAction " << a.bits;
            break;
    }
    return oss.str();
}

// 1 つのアクション記述用構造体
struct ActionInfo {
    int index = 0;
    std::uint32_t bits = 0;
    bool is_battle = false;
    std::string kind;
    std::string label;
};

// 統合 Slay the Spire 環境（戦闘・非戦闘を統一インターフェースで制御）
class SpireEnv {
public:
    GameContext gc;
    BattleContext bc;
    bool inBattle = false;
    int totalSteps = 0;

    std::vector<search::Action> cachedBattleActions;
    std::vector<search::GameAction> cachedGameActions;

    SpireEnv(const std::string &character = "IRONCLAD",
             std::uint64_t seed = 1,
             int ascension = 0) {
        reset(character, seed, ascension);
    }

    // 新しいランを開始する
    void reset(const std::string &character = "IRONCLAD",
               std::uint64_t seed = 1,
               int ascension = 0) {
        gc = GameContext(parseCharacter(character), seed, ascension);
        bc = BattleContext();
        inBattle = false;
        totalSteps = 0;
        syncState();
    }

    // 探索用に環境を丸ごとコピーする
    SpireEnv clone() const {
        return *this;
    }

    // 戦闘中に現在見えている情報だけを保ったまま、山札の並び順と内部 RNG を再サンプリングする
    void determinizeBattle(std::uint64_t rngSeed) {
        if (!inBattle) {
            return;
        }
        determinizeBattleContext(bc, rngSeed);
    }

    // C++ ネイティブの不完全情報・複数ターン先読み戦闘探索を実行する（GIL 解放対応）
    CombatSearchResult searchBattle(
        int determinizations = 8,
        int lookahead_turns = 1,
        int intra_turn_beam = 24,
        int inter_turn_beam = 4,
        int max_actions_per_turn = 14,
        std::uint64_t rng_seed = 42
    ) const {
        if (!inBattle) {
            throw std::runtime_error("戦闘中ではない状態で search_battle() が呼ばれました。");
        }
        CombatSearchConfig cfg;
        cfg.determinizations = determinizations;
        cfg.lookahead_turns = lookahead_turns;
        cfg.intra_turn_beam = intra_turn_beam;
        cfg.inter_turn_beam = inter_turn_beam;
        cfg.max_actions_per_turn = max_actions_per_turn;
        cfg.is_elite = (gc.curRoom == Room::ELITE);
        cfg.is_boss = isBossEncounter(bc.encounter);
        cfg.is_heart = (bc.encounter == MonsterEncounter::THE_HEART);
        cfg.rng_seed = rng_seed;

        py::gil_scoped_release release;
        return searchBattleDeterminized(bc, cfg);
    }

    bool isInBattle() const { return inBattle; }
    bool isDone() const { return gc.outcome != GameOutcome::UNDECIDED; }
    std::string outcome() const { return outcomeToString(gc.outcome); }
    std::string battleOutcome() const { return battleOutcomeToString(bc.outcome); }
    std::string screenState() const { return screenStateToString(gc.screenState); }

    int act() const { return gc.act; }
    int floorNum() const { return gc.floorNum; }
    int curHp() const { return inBattle ? bc.player.curHp : gc.curHp; }
    int maxHp() const { return inBattle ? bc.player.maxHp : gc.maxHp; }
    int gold() const { return inBattle ? static_cast<int>(bc.player.gold) : gc.gold; }
    int ascension() const { return gc.ascension; }
    int turn() const { return inBattle ? bc.turn : 0; }
    int steps() const { return totalSteps; }

    int numLegalActions() const {
        return inBattle ? static_cast<int>(cachedBattleActions.size())
                        : static_cast<int>(cachedGameActions.size());
    }

    // 合法手一覧を人間可読な情報付きで返す
    std::vector<ActionInfo> getLegalActions() const {
        std::vector<ActionInfo> out;
        if (inBattle) {
            out.reserve(cachedBattleActions.size());
            for (int i = 0; i < static_cast<int>(cachedBattleActions.size()); ++i) {
                const auto &a = cachedBattleActions[i];
                ActionInfo info;
                info.index = i;
                info.bits = a.bits;
                info.is_battle = true;
                info.kind = battleActionKind(a);
                info.label = describeBattleAction(bc, a);
                out.push_back(std::move(info));
            }
        } else {
            out.reserve(cachedGameActions.size());
            const std::string kind = screenStateToString(gc.screenState);
            for (int i = 0; i < static_cast<int>(cachedGameActions.size()); ++i) {
                const auto &a = cachedGameActions[i];
                ActionInfo info;
                info.index = i;
                info.bits = a.bits;
                info.is_battle = false;
                info.kind = kind;
                info.label = describeGameAction(gc, a);
                out.push_back(std::move(info));
            }
        }
        return out;
    }

    // 指定インデックスの合法手を 1 ステップ実行する
    void step(int actionIndex) {
        if (isDone()) {
            throw std::runtime_error("すでに終了したランに対して step() が呼ばれました。");
        }

        if (inBattle) {
            if (actionIndex < 0 || actionIndex >= static_cast<int>(cachedBattleActions.size())) {
                throw std::out_of_range("戦闘アクションのインデックスが範囲外です: " + std::to_string(actionIndex));
            }
            cachedBattleActions[actionIndex].execute(bc);
            ++totalSteps;

            if (bc.outcome != Outcome::UNDECIDED) {
                bc.exitBattle(gc);
                inBattle = false;
            }
        } else {
            if (actionIndex < 0 || actionIndex >= static_cast<int>(cachedGameActions.size())) {
                throw std::out_of_range("非戦闘アクションのインデックスが範囲外です: " + std::to_string(actionIndex));
            }
            cachedGameActions[actionIndex].execute(gc);
            ++totalSteps;
        }

        syncState();
    }

    // 構造化された現在状態辞書を返す（観測エンコーダ・マクロ戦略・思考可視化 UI 共通）
    py::dict getStateDict() const {
        py::dict d;
        d["done"] = isDone();
        d["outcome"] = outcome();
        d["in_battle"] = inBattle;
        d["screen_state"] = screenState();
        d["act"] = gc.act;
        d["floor_num"] = gc.floorNum;
        d["ascension"] = gc.ascension;
        d["cur_hp"] = curHp();
        d["max_hp"] = maxHp();
        d["gold"] = gold();
        d["boss_id"] = static_cast<int>(gc.boss);
        d["cur_room"] = roomToString(gc.curRoom);
        d["keys"] = py::dict(
            py::arg("red") = gc.redKey,
            py::arg("green") = gc.greenKey,
            py::arg("blue") = gc.blueKey
        );
        d["steps"] = totalSteps;

        // デッキ情報
        py::list deckList;
        for (const auto &c : gc.deck.cards) {
            py::dict cd;
            cd["id"] = static_cast<int>(c.id);
            cd["name"] = c.getName();
            cd["upgraded"] = c.isUpgraded();
            cd["upgrade_count"] = c.getUpgraded();
            cd["type"] = static_cast<int>(c.getType());
            cd["rarity"] = static_cast<int>(c.getRarity());
            deckList.append(cd);
        }
        d["deck"] = deckList;

        // レリック情報
        py::list relicList;
        for (const auto &r : gc.relics.relics) {
            py::dict rd;
            rd["id"] = static_cast<int>(r.id);
            rd["name"] = getRelicName(r.id);
            rd["data"] = r.data;
            relicList.append(rd);
        }
        d["relics"] = relicList;

        // ポーション情報
        py::list potionList;
        const int cap = inBattle ? bc.potionCapacity : gc.potionCapacity;
        const auto &pots = inBattle ? bc.potions : gc.potions;
        for (int i = 0; i < cap; ++i) {
            if (pots[i] != Potion::EMPTY_POTION_SLOT) {
                py::dict pd;
                pd["slot"] = i;
                pd["id"] = static_cast<int>(pots[i]);
                pd["name"] = getPotionName(pots[i]);
                potionList.append(pd);
            }
        }
        d["potions"] = potionList;
        d["potion_capacity"] = cap;

        // 戦闘中の詳細状態
        if (inBattle) {
            py::dict b;
            b["turn"] = bc.turn;
            b["encounter_id"] = static_cast<int>(bc.encounter);
            b["is_elite"] = (gc.curRoom == Room::ELITE);
            b["is_boss"] = isBossEncounter(bc.encounter);
            b["is_heart"] = (bc.encounter == MonsterEncounter::THE_HEART);
            b["energy"] = bc.player.energy;
            b["energy_per_turn"] = static_cast<int>(bc.player.energyPerTurn);
            b["block"] = bc.player.block;
            b["strength"] = bc.player.strength;
            b["dexterity"] = bc.player.dexterity;
            b["artifact"] = bc.player.artifact;
            b["vulnerable"] = bc.player.getStatus<PlayerStatus::VULNERABLE>();
            b["weak"] = bc.player.getStatus<PlayerStatus::WEAK>();
            b["frail"] = bc.player.getStatus<PlayerStatus::FRAIL>();
            b["cards_played_this_turn"] = static_cast<int>(bc.player.cardsPlayedThisTurn);

            auto encodeCardInst = [](const CardInstance &c) {
                py::dict cd;
                cd["id"] = static_cast<int>(c.id);
                cd["name"] = c.getName();
                cd["upgraded"] = c.isUpgraded();
                cd["cost"] = c.cost;
                cd["cost_for_turn"] = c.costForTurn;
                cd["free_to_play_once"] = c.freeToPlayOnce;
                return cd;
            };

            py::list handList;
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                handList.append(encodeCardInst(bc.cards.hand[i]));
            }
            b["hand"] = handList;
            py::list drawList;
            for (const auto &c : bc.cards.drawPile) {
                drawList.append(encodeCardInst(c));
            }
            b["draw_pile"] = drawList;
            py::list discardList;
            for (const auto &c : bc.cards.discardPile) {
                discardList.append(encodeCardInst(c));
            }
            b["discard_pile"] = discardList;
            py::list exhaustList;
            for (const auto &c : bc.cards.exhaustPile) {
                exhaustList.append(encodeCardInst(c));
            }
            b["exhaust_pile"] = exhaustList;
            b["draw_pile_size"] = static_cast<int>(bc.cards.drawPile.size());
            b["discard_pile_size"] = static_cast<int>(bc.cards.discardPile.size());
            b["exhaust_pile_size"] = static_cast<int>(bc.cards.exhaustPile.size());

            py::list monsterList;
            int totalIncomingDamage = 0;
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                const auto &m = bc.monsters.arr[i];
                py::dict md;
                md["idx"] = i;
                md["id"] = static_cast<int>(m.id);
                md["name"] = m.getName();
                md["cur_hp"] = m.curHp;
                md["max_hp"] = m.maxHp;
                md["block"] = m.block;
                md["alive"] = m.isAlive();
                md["targetable"] = m.isTargetable();
                md["strength"] = m.strength;
                md["vulnerable"] = m.vulnerable;
                md["weak"] = m.weak;
                md["artifact"] = static_cast<int>(m.artifact);
                md["is_attacking"] = m.isAttacking();

                int intentDmg = 0;
                int intentHits = 0;
                if (!m.isDeadOrEscaped() && !m.isHalfDead() && m.isAttacking()) {
                    const auto dmgInfo = m.getMoveBaseDamage(bc);
                    intentDmg = m.calculateDamageToPlayer(bc, dmgInfo.damage);
                    intentHits = dmgInfo.attackCount;
                    totalIncomingDamage += intentDmg * intentHits;
                }
                md["intent_damage"] = intentDmg;
                md["intent_hits"] = intentHits;
                monsterList.append(md);
            }
            b["monsters"] = monsterList;
            b["total_incoming_damage"] = totalIncomingDamage;
            d["battle"] = b;
        } else {
            // 非戦闘画面の構造化情報
            if (gc.screenState == ScreenState::MAP_SCREEN && gc.map != nullptr) {
                py::dict mp;
                mp["cur_x"] = gc.curMapNodeX;
                mp["cur_y"] = gc.curMapNodeY;
                mp["burning_elite_x"] = gc.map->burningEliteX;
                mp["burning_elite_y"] = gc.map->burningEliteY;

                // 各ノードの接続と部屋タイプ（マクロのルート先読み用）
                py::list rows;
                for (int y = 0; y < 15; ++y) {
                    py::list row;
                    for (int x = 0; x < 7; ++x) {
                        const auto &node = gc.map->nodes[y][x];
                        py::dict nd;
                        nd["x"] = x;
                        nd["y"] = y;
                        nd["room"] = roomToString(node.room);
                        nd["is_burning"] = (gc.map->burningEliteX == x && gc.map->burningEliteY == y);
                        py::list edges;
                        for (int e = 0; e < node.edgeCount; ++e) {
                            edges.append(node.edges[e]);
                        }
                        nd["edges"] = edges;
                        row.append(nd);
                    }
                    rows.append(row);
                }
                mp["rows"] = rows;
                d["map"] = mp;
            } else if (gc.screenState == ScreenState::REWARDS) {
                const auto &r = gc.info.rewardsContainer;
                py::dict rw;
                rw["gold_count"] = r.goldRewardCount;
                rw["emerald_key"] = r.emeraldKey;
                rw["sapphire_key"] = r.sapphireKey;
                py::list cardRewards;
                for (int i = 0; i < r.cardRewardCount; ++i) {
                    py::list grp;
                    for (int j = 0; j < r.cardRewards[i].size(); ++j) {
                        const auto &c = r.cardRewards[i][j];
                        py::dict cd;
                        cd["id"] = static_cast<int>(c.id);
                        cd["name"] = c.getName();
                        cd["upgraded"] = c.isUpgraded();
                        grp.append(cd);
                    }
                    cardRewards.append(grp);
                }
                rw["card_rewards"] = cardRewards;
                py::list relics;
                py::list relicObjs;
                for (int i = 0; i < r.relicCount; ++i) {
                    relics.append(getRelicName(r.relics[i]));
                    py::dict ro;
                    ro["id"] = static_cast<int>(r.relics[i]);
                    ro["name"] = getRelicName(r.relics[i]);
                    relicObjs.append(ro);
                }
                rw["relics"] = relics;
                rw["relic_objs"] = relicObjs;
                py::list potions;
                py::list potionObjs;
                for (int i = 0; i < r.potionCount; ++i) {
                    potions.append(getPotionName(r.potions[i]));
                    py::dict po;
                    po["id"] = static_cast<int>(r.potions[i]);
                    po["name"] = getPotionName(r.potions[i]);
                    potionObjs.append(po);
                }
                rw["potions"] = potions;
                rw["potion_objs"] = potionObjs;
                d["rewards"] = rw;
            } else if (gc.screenState == ScreenState::BOSS_RELIC_REWARDS) {
                py::list brelics;
                for (int i = 0; i < 3; ++i) {
                    if (gc.info.bossRelics[i] != RelicId::INVALID) {
                        py::dict rd;
                        rd["idx"] = i;
                        rd["id"] = static_cast<int>(gc.info.bossRelics[i]);
                        rd["name"] = getRelicName(gc.info.bossRelics[i]);
                        brelics.append(rd);
                    }
                }
                d["boss_relics"] = brelics;
            } else if (gc.screenState == ScreenState::CARD_SELECT) {
                py::dict cs;
                cs["select_type"] = cardSelectTypeToString(gc.info.selectScreenType);
                cs["to_select_count"] = gc.info.toSelectCount;
                py::list cards;
                for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
                    const auto &c = gc.info.toSelectCards[i].card;
                    py::dict cd;
                    cd["id"] = static_cast<int>(c.id);
                    cd["name"] = c.getName();
                    cd["upgraded"] = c.isUpgraded();
                    cd["type"] = static_cast<int>(c.getType());
                    cd["rarity"] = static_cast<int>(c.getRarity());
                    cards.append(cd);
                }
                cs["cards"] = cards;
                d["card_select"] = cs;
            } else if (gc.screenState == ScreenState::SHOP_ROOM) {
                const auto &s = gc.info.shop;
                py::dict sh;
                sh["remove_cost"] = s.removeCost;
                py::list cards;
                for (int i = 0; i < 7; ++i) {
                    if (s.cardPrice(i) != -1) {
                        py::dict cd;
                        cd["idx"] = i;
                        cd["id"] = static_cast<int>(s.cards[i].id);
                        cd["name"] = s.cards[i].getName();
                        cd["upgraded"] = s.cards[i].isUpgraded();
                        cd["type"] = static_cast<int>(s.cards[i].getType());
                        cd["rarity"] = static_cast<int>(s.cards[i].getRarity());
                        cd["price"] = s.cardPrice(i);
                        cards.append(cd);
                    }
                }
                sh["cards"] = cards;
                py::list relics;
                for (int i = 0; i < 3; ++i) {
                    if (s.relicPrice(i) != -1) {
                        py::dict rd;
                        rd["idx"] = i;
                        rd["id"] = static_cast<int>(s.relics[i]);
                        rd["name"] = getRelicName(s.relics[i]);
                        rd["price"] = s.relicPrice(i);
                        relics.append(rd);
                    }
                }
                sh["relics"] = relics;
                py::list shopPots;
                for (int i = 0; i < 3; ++i) {
                    if (s.potionPrice(i) != -1) {
                        py::dict pd;
                        pd["idx"] = i;
                        pd["id"] = static_cast<int>(s.potions[i]);
                        pd["name"] = getPotionName(s.potions[i]);
                        pd["price"] = s.potionPrice(i);
                        shopPots.append(pd);
                    }
                }
                sh["potions"] = shopPots;
                d["shop"] = sh;
            } else if (gc.screenState == ScreenState::EVENT_SCREEN) {
                py::dict ev;
                ev["event_id"] = static_cast<int>(gc.curEvent);
                ev["event_data"] = gc.info.eventData;
                d["event"] = ev;
            }
        }

        return d;
    }

    // C++ ネイティブでのランダムプレイアウト（スループット計測・ロールアウト確認用）
    py::dict rolloutRandom(std::uint64_t rngSeed = 42, int maxSteps = 50000) {
        std::mt19937_64 rng(rngSeed);
        int localSteps = 0;
        while (!isDone() && localSteps < maxSteps) {
            const int n = numLegalActions();
            if (n <= 0) {
                break;
            }
            const int idx = static_cast<int>(rng() % static_cast<std::uint64_t>(n));
            step(idx);
            ++localSteps;
        }
        py::dict res;
        res["steps"] = localSteps;
        res["done"] = isDone();
        res["outcome"] = outcome();
        res["act"] = gc.act;
        res["floor_num"] = gc.floorNum;
        res["cur_hp"] = curHp();
        return res;
    }

    // 現在の戦闘状態を CommunicationMod 相当スナップショット経由で復元し、完全一致パリティを検証する
    py::dict checkSnapshotParity(bool check_search = false) const {
        py::dict out;
        if (!inBattle) {
            out["ok"] = true;
            out["actions_checked"] = 0;
            out["issues"] = py::list();
            return out;
        }
        const auto rep = checkBattleSnapshotParity(gc, bc, check_search);
        out["ok"] = rep.ok;
        out["actions_checked"] = rep.actions_checked;
        py::list issues;
        for (const auto &iss : rep.issues) {
            py::dict item;
            item["category"] = iss.category;
            item["detail"] = iss.detail;
            issues.append(item);
        }
        out["issues"] = issues;
        return out;
    }

private:
    // 戦闘開始判定と合法手キャッシュの更新
    void syncState() {
        cachedBattleActions.clear();
        cachedGameActions.clear();

        if (gc.outcome != GameOutcome::UNDECIDED) {
            inBattle = false;
            return;
        }

        if (!inBattle && gc.screenState == ScreenState::BATTLE) {
            bc = BattleContext();
            bc.init(gc);
            inBattle = true;
            if (bc.outcome != Outcome::UNDECIDED) {
                bc.exitBattle(gc);
                inBattle = false;
            }
        }

        if (inBattle) {
            cachedBattleActions = enumerateBattleActions(bc);
        } else {
            cachedGameActions = search::GameAction::getAllActionsInState(gc);
        }
    }
};

// BattleContext を StateEncoder 互換の Python battle 辞書へ変換する共通ヘルパー
static py::dict encodeBattleDictPy(
    const BattleContext &bc,
    bool isElite,
    bool isBoss,
    bool isHeart
) {
    py::dict b;
    b["turn"] = bc.turn;
    b["encounter_id"] = static_cast<int>(bc.encounter);
    b["is_elite"] = isElite;
    b["is_boss"] = isBoss;
    b["is_heart"] = isHeart;
    b["energy"] = bc.player.energy;
    b["energy_per_turn"] = static_cast<int>(bc.player.energyPerTurn);
    b["block"] = bc.player.block;
    b["strength"] = bc.player.strength;
    b["dexterity"] = bc.player.dexterity;
    b["artifact"] = bc.player.artifact;
    b["vulnerable"] = bc.player.getStatus<PlayerStatus::VULNERABLE>();
    b["weak"] = bc.player.getStatus<PlayerStatus::WEAK>();
    b["frail"] = bc.player.getStatus<PlayerStatus::FRAIL>();
    b["cards_played_this_turn"] = static_cast<int>(bc.player.cardsPlayedThisTurn);

    auto encodeCardInst = [](const CardInstance &c) {
        py::dict cd;
        cd["id"] = static_cast<int>(c.id);
        cd["name"] = c.getName();
        cd["upgraded"] = c.isUpgraded();
        cd["cost"] = c.cost;
        cd["cost_for_turn"] = c.costForTurn;
        cd["free_to_play_once"] = c.freeToPlayOnce;
        return cd;
    };

    py::list handList;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        handList.append(encodeCardInst(bc.cards.hand[i]));
    }
    b["hand"] = handList;
    py::list drawList;
    for (const auto &c : bc.cards.drawPile) {
        drawList.append(encodeCardInst(c));
    }
    b["draw_pile"] = drawList;
    py::list discardList;
    for (const auto &c : bc.cards.discardPile) {
        discardList.append(encodeCardInst(c));
    }
    b["discard_pile"] = discardList;
    py::list exhaustList;
    for (const auto &c : bc.cards.exhaustPile) {
        exhaustList.append(encodeCardInst(c));
    }
    b["exhaust_pile"] = exhaustList;
    b["draw_pile_size"] = static_cast<int>(bc.cards.drawPile.size());
    b["discard_pile_size"] = static_cast<int>(bc.cards.discardPile.size());
    b["exhaust_pile_size"] = static_cast<int>(bc.cards.exhaustPile.size());

    py::list monsterList;
    int totalIncomingDamage = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        py::dict md;
        md["idx"] = i;
        md["id"] = static_cast<int>(m.id);
        md["name"] = m.getName();
        md["cur_hp"] = m.curHp;
        md["max_hp"] = m.maxHp;
        md["block"] = m.block;
        md["alive"] = m.isAlive();
        md["targetable"] = m.isTargetable();
        md["strength"] = m.strength;
        md["vulnerable"] = m.vulnerable;
        md["weak"] = m.weak;
        md["artifact"] = static_cast<int>(m.artifact);
        md["is_attacking"] = m.isAttacking();

        int intentDmg = 0;
        int intentHits = 0;
        if (!m.isDeadOrEscaped() && !m.isHalfDead() && m.isAttacking()) {
            const auto dmgInfo = m.getMoveBaseDamage(bc);
            intentDmg = m.calculateDamageToPlayer(bc, dmgInfo.damage);
            intentHits = dmgInfo.attackCount;
            totalIncomingDamage += intentDmg * intentHits;
        }
        md["intent_damage"] = intentDmg;
        md["intent_hits"] = intentHits;
        monsterList.append(md);
    }
    b["monsters"] = monsterList;
    b["total_incoming_damage"] = totalIncomingDamage;
    return b;
}

// Python 辞書（CommunicationMod 戦闘スナップショット）を C++ BattleSnapshotInput へ変換する
static BattleSnapshotInput parseBattleSnapshotPy(const py::dict &snapDict) {
    auto getInt = [&](const py::dict &d, const char *k, int defVal) -> int {
        return d.contains(k) && !d[k].is_none() ? d[k].cast<int>() : defVal;
    };
    auto getBool = [&](const py::dict &d, const char *k, bool defVal) -> bool {
        return d.contains(k) && !d[k].is_none() ? d[k].cast<bool>() : defVal;
    };
    auto getStr = [&](const py::dict &d, const char *k, const std::string &defVal = "") -> std::string {
        return d.contains(k) && !d[k].is_none() ? d[k].cast<std::string>() : defVal;
    };

    auto parseCards = [&](const py::dict &d, const char *k) -> std::vector<SnapshotCard> {
        std::vector<SnapshotCard> out;
        if (!d.contains(k) || d[k].is_none()) return out;
        for (const auto &item : d[k].cast<py::list>()) {
            const auto cd = item.cast<py::dict>();
            SnapshotCard sc;
            sc.id = getStr(cd, "id");
            sc.upgrades = getInt(cd, "upgrades", 0);
            sc.cost = getInt(cd, "cost", 1);
            sc.cost_for_turn = getInt(cd, "cost_for_turn", sc.cost);
            sc.free_to_play_once = getBool(cd, "free_to_play_once", false);
            sc.misc = getInt(cd, "misc", 0);
            out.push_back(std::move(sc));
        }
        return out;
    };

    auto parsePowers = [&](const py::dict &d, const char *k) -> std::vector<SnapshotPower> {
        std::vector<SnapshotPower> out;
        if (!d.contains(k) || d[k].is_none()) return out;
        for (const auto &item : d[k].cast<py::list>()) {
            const auto pd = item.cast<py::dict>();
            SnapshotPower pw;
            pw.id = getStr(pd, "id");
            pw.amount = getInt(pd, "amount", 0);
            out.push_back(std::move(pw));
        }
        return out;
    };

    BattleSnapshotInput snap;
    snap.ascension = getInt(snapDict, "ascension", 0);
    snap.floor_num = getInt(snapDict, "floor_num", 1);
    snap.turn = getInt(snapDict, "turn", 1);
    snap.is_elite = getBool(snapDict, "is_elite", false);
    snap.is_boss = getBool(snapDict, "is_boss", false);
    snap.is_heart = getBool(snapDict, "is_heart", false);

    snap.cur_hp = getInt(snapDict, "cur_hp", 80);
    snap.max_hp = getInt(snapDict, "max_hp", 80);
    snap.gold = getInt(snapDict, "gold", 99);
    snap.energy = getInt(snapDict, "energy", 3);
    snap.energy_per_turn = getInt(snapDict, "energy_per_turn", 3);
    snap.block = getInt(snapDict, "block", 0);

    snap.player_powers = parsePowers(snapDict, "player_powers");
    if (snapDict.contains("relic_ids") && !snapDict["relic_ids"].is_none()) {
        for (const auto &item : snapDict["relic_ids"].cast<py::list>()) {
            snap.relic_ids.push_back(item.cast<std::string>());
        }
    }
    if (snapDict.contains("relic_counters") && !snapDict["relic_counters"].is_none()) {
        for (const auto &kv : snapDict["relic_counters"].cast<py::dict>()) {
            snap.relic_counters[kv.first.cast<std::string>()] = kv.second.cast<int>();
        }
    }
    if (snapDict.contains("potion_ids") && !snapDict["potion_ids"].is_none()) {
        for (const auto &item : snapDict["potion_ids"].cast<py::list>()) {
            snap.potion_ids.push_back(item.cast<std::string>());
        }
    }

    snap.hand = parseCards(snapDict, "hand");
    snap.draw_pile = parseCards(snapDict, "draw_pile");
    snap.discard_pile = parseCards(snapDict, "discard_pile");
    snap.exhaust_pile = parseCards(snapDict, "exhaust_pile");

    if (snapDict.contains("monsters") && !snapDict["monsters"].is_none()) {
        for (const auto &item : snapDict["monsters"].cast<py::list>()) {
            const auto md = item.cast<py::dict>();
            SnapshotMonster sm;
            sm.id = getStr(md, "id");
            sm.cur_hp = getInt(md, "cur_hp", 0);
            sm.max_hp = getInt(md, "max_hp", 1);
            sm.block = getInt(md, "block", 0);
            sm.alive = getBool(md, "alive", true);
            sm.half_dead = getBool(md, "half_dead", false);
            sm.is_attacking = getBool(md, "is_attacking", false);
            sm.move_base_damage = getInt(md, "move_base_damage", 0);
            sm.move_hits = getInt(md, "move_hits", 1);
            sm.intent = getStr(md, "intent", "");
            sm.powers = parsePowers(md, "powers");
            snap.monsters.push_back(std::move(sm));
        }
    }
    return snap;
}

// 実機戦闘スナップショットに各候補行動（bits）を 1 手適用した後の battle 状態辞書リストを返す（NN 再ランキング用）
static py::list simulateBattleSnapshotAfterstatesPy(
    const py::dict &snapDict,
    const std::vector<std::uint32_t> &actionBitsList
) {
    const BattleSnapshotInput snap = parseBattleSnapshotPy(snapDict);
    BattleContext rootBc;
    std::string errMsg;
    if (!buildBattleContextFromSnapshot(snap, rootBc, errMsg, nullptr)) {
        throw std::runtime_error("戦闘スナップショット復元失敗: " + errMsg);
    }

    py::list out;
    for (const auto bits : actionBitsList) {
        BattleContext after = rootBc;
        search::Action(bits).execute(after);
        py::dict item;
        item["cur_hp"] = after.player.curHp;
        item["max_hp"] = after.player.maxHp;
        item["outcome"] =
            after.outcome == Outcome::PLAYER_VICTORY ? "VICTORY" :
            after.outcome == Outcome::PLAYER_LOSS ? "LOSS" : "UNDECIDED";
        item["battle"] = encodeBattleDictPy(after, snap.is_elite, snap.is_boss, snap.is_heart);
        out.append(std::move(item));
    }
    return out;
}

// Python 辞書（CommunicationMod 戦闘スナップショット）から BattleContext を復元して C++ 先読み探索を実行する
static CombatSearchResult searchBattleSnapshotPy(
    const py::dict &snapDict,
    int determinizations = 8,
    int lookahead_turns = 1,
    int intra_turn_beam = 24,
    int inter_turn_beam = 4,
    int max_actions_per_turn = 14,
    std::uint64_t rng_seed = 42
) {
    const BattleSnapshotInput snap = parseBattleSnapshotPy(snapDict);

    BattleContext bc;
    std::string errMsg;
    std::vector<int> cppToRealMonsterIdx;
    if (!buildBattleContextFromSnapshot(snap, bc, errMsg, &cppToRealMonsterIdx)) {
        throw std::runtime_error("戦闘スナップショット復元失敗: " + errMsg);
    }

    CombatSearchConfig cfg;
    cfg.determinizations = determinizations;
    cfg.lookahead_turns = lookahead_turns;
    cfg.intra_turn_beam = intra_turn_beam;
    cfg.inter_turn_beam = inter_turn_beam;
    cfg.max_actions_per_turn = max_actions_per_turn;
    cfg.is_elite = snap.is_elite;
    cfg.is_boss = snap.is_boss;
    cfg.is_heart = snap.is_heart;
    cfg.rng_seed = rng_seed;

    CombatSearchResult result;
    {
        py::gil_scoped_release release;
        result = searchBattleDeterminized(bc, cfg);
    }

    // 召喚・分裂系ボスで正規化した C++ モンスタースロット番号を、実ゲームの monsters 配列番号へ逆変換
    for (auto &cand : result.candidates) {
        if ((cand.kind == "CARD" || cand.kind == "POTION") &&
            cand.target_idx >= 0 &&
            cand.target_idx < static_cast<int>(cppToRealMonsterIdx.size()) &&
            cppToRealMonsterIdx[cand.target_idx] >= 0) {
            cand.target_idx = cppToRealMonsterIdx[cand.target_idx];
        }
    }
    return result;
}

}  // namespace spire

PYBIND11_MODULE(spire_core, m) {
    m.doc() = "Slay the Spire 高速 C++ シミュレーター & 戦闘探索拡張 (sts_lightspeed ベース)";

    m.def("search_battle_snapshot", &spire::searchBattleSnapshotPy,
          py::arg("snapshot"),
          py::arg("determinizations") = 8,
          py::arg("lookahead_turns") = 1,
          py::arg("intra_turn_beam") = 24,
          py::arg("inter_turn_beam") = 4,
          py::arg("max_actions_per_turn") = 14,
          py::arg("rng_seed") = 42,
          "実ゲーム（CommunicationMod）戦闘スナップショットから C++ 先読み探索を実行する");

    m.def("simulate_battle_snapshot_afterstates", &spire::simulateBattleSnapshotAfterstatesPy,
          py::arg("snapshot"),
          py::arg("action_bits_list"),
          "実ゲーム戦闘スナップショットに各行動 bits を 1 手適用した後の状態辞書リストを返す（NN再ランキング用）");

    m.def("resolve_card_id", [](const std::string &raw) -> int {
        const auto cid = spire::resolveCardId(raw);
        return cid == sts::CardId::INVALID ? -1 : static_cast<int>(cid);
    }, py::arg("raw_id"), "CommunicationMod カード ID 文字列を sts::CardId 整数値へ変換する（未知は -1）");

    m.def("resolve_relic_id", [](const std::string &raw) -> int {
        const auto rid = spire::resolveRelicId(raw);
        return rid == sts::RelicId::INVALID ? -1 : static_cast<int>(rid);
    }, py::arg("raw_id"), "CommunicationMod レリック ID 文字列を sts::RelicId 整数値へ変換する（未知は -1）");

    m.def("resolve_monster_id", [](const std::string &raw) -> int {
        const auto mid = spire::resolveMonsterId(raw);
        return mid == sts::MonsterId::INVALID ? -1 : static_cast<int>(mid);
    }, py::arg("raw_id"), "CommunicationMod モンスター ID 文字列を sts::MonsterId 整数値へ変換する（未知は -1）");

    m.def("resolve_potion_id", [](const std::string &raw) -> int {
        const auto pid = spire::resolvePotionId(raw);
        return (pid == sts::Potion::INVALID || pid == sts::Potion::EMPTY_POTION_SLOT) ? 0 : static_cast<int>(pid);
    }, py::arg("raw_id"), "CommunicationMod ポーション ID 文字列を sts::Potion 整数値へ変換する（空き・未知は 0）");

    m.def("resolve_boss_id", [](const std::string &raw) -> int {
        using ME = sts::MonsterEncounter;
        if (raw == "The Guardian" || raw == "Guardian") return static_cast<int>(ME::THE_GUARDIAN);
        if (raw == "Hexaghost") return static_cast<int>(ME::HEXAGHOST);
        if (raw == "Slime Boss" || raw == "SlimeBoss") return static_cast<int>(ME::SLIME_BOSS);
        if (raw == "Automaton" || raw == "Bronze Automaton" || raw == "BronzeAutomaton") return static_cast<int>(ME::AUTOMATON);
        if (raw == "Collector" || raw == "The Collector") return static_cast<int>(ME::COLLECTOR);
        if (raw == "Champ" || raw == "The Champ") return static_cast<int>(ME::CHAMP);
        if (raw == "Awakened One" || raw == "AwakenedOne") return static_cast<int>(ME::AWAKENED_ONE);
        if (raw == "Time Eater" || raw == "TimeEater") return static_cast<int>(ME::TIME_EATER);
        if (raw == "Donu and Deca" || raw == "DonuAndDeca") return static_cast<int>(ME::DONU_AND_DECA);
        if (raw == "The Heart" || raw == "Corrupt Heart" || raw == "CorruptHeart") return static_cast<int>(ME::THE_HEART);
        return 0;
    }, py::arg("raw_name"), "CommunicationMod の act_boss 名を sts::MonsterEncounter 整数値へ変換する");

    py::class_<spire::ActionInfo>(m, "ActionInfo")
        .def_readonly("index", &spire::ActionInfo::index)
        .def_readonly("bits", &spire::ActionInfo::bits)
        .def_readonly("is_battle", &spire::ActionInfo::is_battle)
        .def_readonly("kind", &spire::ActionInfo::kind)
        .def_readonly("label", &spire::ActionInfo::label)
        .def("__repr__", [](const spire::ActionInfo &a) {
            return "<ActionInfo [" + std::to_string(a.index) + "] " + a.kind + ": " + a.label + ">";
        });

    py::class_<spire::CandidateEval>(m, "CandidateEval")
        .def_readonly("action_index", &spire::CandidateEval::action_index)
        .def_readonly("bits", &spire::CandidateEval::bits)
        .def_readonly("kind", &spire::CandidateEval::kind)
        .def_readonly("source_idx", &spire::CandidateEval::source_idx)
        .def_readonly("target_idx", &spire::CandidateEval::target_idx)
        .def_readonly("label", &spire::CandidateEval::label)
        .def_readonly("mean_score", &spire::CandidateEval::mean_score)
        .def_readonly("expected_hp", &spire::CandidateEval::expected_hp)
        .def_readonly("expected_damage", &spire::CandidateEval::expected_damage)
        .def_readonly("win_rate", &spire::CandidateEval::win_rate)
        .def_readonly("lethal_rate", &spire::CandidateEval::lethal_rate)
        .def_readonly("sample_pv", &spire::CandidateEval::sample_pv);

    py::class_<spire::CombatSearchResult>(m, "CombatSearchResult")
        .def_readonly("best_action_index", &spire::CombatSearchResult::best_action_index)
        .def_readonly("determinizations", &spire::CombatSearchResult::determinizations)
        .def_readonly("nodes_expanded", &spire::CombatSearchResult::nodes_expanded)
        .def_readonly("candidates", &spire::CombatSearchResult::candidates);

    py::class_<spire::SpireEnv>(m, "SpireEnv")
        .def(py::init<const std::string &, std::uint64_t, int>(),
             py::arg("character") = "IRONCLAD",
             py::arg("seed") = 1,
             py::arg("ascension") = 0)
        .def("reset", &spire::SpireEnv::reset,
             py::arg("character") = "IRONCLAD",
             py::arg("seed") = 1,
             py::arg("ascension") = 0)
        .def("clone", &spire::SpireEnv::clone)
        .def("determinize_battle", &spire::SpireEnv::determinizeBattle, py::arg("rng_seed"))
        .def("search_battle", &spire::SpireEnv::searchBattle,
             py::arg("determinizations") = 8,
             py::arg("lookahead_turns") = 1,
             py::arg("intra_turn_beam") = 24,
             py::arg("inter_turn_beam") = 4,
             py::arg("max_actions_per_turn") = 14,
             py::arg("rng_seed") = 42)
        .def("is_in_battle", &spire::SpireEnv::isInBattle)
        .def("is_done", &spire::SpireEnv::isDone)
        .def("outcome", &spire::SpireEnv::outcome)
        .def("battle_outcome", &spire::SpireEnv::battleOutcome)
        .def("screen_state", &spire::SpireEnv::screenState)
        .def("act", &spire::SpireEnv::act)
        .def("floor_num", &spire::SpireEnv::floorNum)
        .def("cur_hp", &spire::SpireEnv::curHp)
        .def("max_hp", &spire::SpireEnv::maxHp)
        .def("gold", &spire::SpireEnv::gold)
        .def("ascension", &spire::SpireEnv::ascension)
        .def("turn", &spire::SpireEnv::turn)
        .def("steps", &spire::SpireEnv::steps)
        .def("num_legal_actions", &spire::SpireEnv::numLegalActions)
        .def("get_legal_actions", &spire::SpireEnv::getLegalActions)
        .def("step", &spire::SpireEnv::step, py::arg("action_index"))
        .def("get_state_dict", &spire::SpireEnv::getStateDict)
        .def("check_snapshot_parity", &spire::SpireEnv::checkSnapshotParity,
             py::arg("check_search") = false)
        .def("rollout_random", &spire::SpireEnv::rolloutRandom,
             py::arg("rng_seed") = 42,
             py::arg("max_steps") = 50000);
}
