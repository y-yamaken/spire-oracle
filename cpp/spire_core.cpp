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
#include "game/Neow.h"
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

// キャラクターの初期レリックを取得
static RelicId starterRelicForClass(CharacterClass cc) {
    switch (cc) {
        case CharacterClass::IRONCLAD: return RelicId::BURNING_BLOOD;
        case CharacterClass::SILENT:   return RelicId::RING_OF_THE_SNAKE;
        case CharacterClass::DEFECT:   return RelicId::CRACKED_CORE;
        case CharacterClass::WATCHER:  return RelicId::PURE_WATER;
        default:                       return RelicId::INVALID;
    }
}

// イベント・ネオーの 1 選択肢に対する構造化効果仕様（ラベル生成と Python/NN Afterstate 構築の共通ソース）
struct EventOptionSpec {
    int option_idx = 0;
    std::string label;
    int hp_delta = 0;
    int max_hp_delta = 0;
    int gold_delta = 0;
    std::vector<Card> add_cards;
    int remove_deck_idx = -1;
    int remove_count = 0;
    bool remove_all_strikes = false;
    bool remove_all_curses = false;
    int upgrade_count = 0;
    bool upgrade_random = false;
    bool upgrade_all_starters = false;
    bool upgrade_all_cards = false;
    int duplicate_count = 0;
    int transform_count = 0;
    RelicId add_relic = RelicId::INVALID;
    RelicId lose_relic = RelicId::INVALID;
    int lose_potion_slot = -1;
    double random_relic_prob = 0.0;
    std::string random_relic_tier;
    double random_curse_prob = 0.0;
    int card_reward_count = 0;
    bool card_reward_rare = false;
    bool card_reward_colorless = false;
    int potion_reward_count = 0;
    bool starts_combat = false;
    std::string combat_risk;
    bool is_portal_to_boss = false;
    bool is_repeatable = false;
    bool is_leave = false;
};

static EventOptionSpec buildEventOptionSpec(const GameContext &gc, int idx) {
    EventOptionSpec spec;
    spec.option_idx = idx;
    const bool unfavorable = gc.ascension >= 15;
    const bool noHeal = gc.hasRelic(RelicId::MARK_OF_THE_BLOOM);
    const bool noGold = gc.hasRelic(RelicId::ECTOPLASM);

    auto clampHeal = [&](int amt) -> int {
        if (noHeal || amt <= 0) return 0;
        return std::min(amt, std::max(0, gc.maxHp + spec.max_hp_delta - gc.curHp));
    };
    auto clampGoldGain = [&](int amt) -> int {
        return (noGold || amt <= 0) ? 0 : amt;
    };

    std::ostringstream oss;
    switch (gc.curEvent) {
        case Event::NEOW: {
            if (idx >= 0 && idx < 4) {
                const auto &opt = gc.info.neowRewards[idx];
                const int bIdx = static_cast<int>(opt.r);
                const int dIdx = static_cast<int>(opt.d);
                oss << "Neow #" << idx << ": " << Neow::bonusStrings[bIdx];
                if (opt.d != Neow::Drawback::NONE && opt.d != Neow::Drawback::INVALID) {
                    oss << " [" << Neow::drawbackStrings[dIdx] << "]";
                }

                switch (opt.d) {
                    case Neow::Drawback::TEN_PERCENT_HP_LOSS: {
                        const int newMax = static_cast<int>(0.9f * static_cast<float>(gc.maxHp));
                        spec.max_hp_delta -= (gc.maxHp - newMax);
                        if (gc.curHp > newMax) {
                            spec.hp_delta -= (gc.curHp - newMax);
                        }
                        break;
                    }
                    case Neow::Drawback::NO_GOLD:
                        spec.gold_delta -= gc.gold;
                        break;
                    case Neow::Drawback::CURSE:
                        spec.random_curse_prob = 1.0;
                        break;
                    case Neow::Drawback::PERCENT_DAMAGE: {
                        const int newHp = (gc.curHp / 10) * 7;
                        spec.hp_delta -= (gc.curHp - newHp);
                        break;
                    }
                    case Neow::Drawback::LOSE_STARTER_RELIC:
                        spec.lose_relic = starterRelicForClass(gc.cc);
                        break;
                    default:
                        break;
                }

                switch (opt.r) {
                    case Neow::Bonus::THREE_CARDS:
                        spec.card_reward_count = 1;
                        break;
                    case Neow::Bonus::ONE_RANDOM_RARE_CARD:
                        spec.card_reward_count = 1;
                        spec.card_reward_rare = true;
                        break;
                    case Neow::Bonus::REMOVE_CARD:
                        spec.remove_count = 1;
                        break;
                    case Neow::Bonus::UPGRADE_CARD:
                        spec.upgrade_count = 1;
                        break;
                    case Neow::Bonus::TRANSFORM_CARD:
                        spec.transform_count = 1;
                        break;
                    case Neow::Bonus::RANDOM_COLORLESS:
                        spec.card_reward_count = 1;
                        spec.card_reward_colorless = true;
                        break;
                    case Neow::Bonus::THREE_SMALL_POTIONS:
                        spec.potion_reward_count = 3;
                        break;
                    case Neow::Bonus::RANDOM_COMMON_RELIC:
                        spec.random_relic_prob = 1.0;
                        spec.random_relic_tier = "COMMON";
                        break;
                    case Neow::Bonus::TEN_PERCENT_HP_BONUS: {
                        const int gain = static_cast<int>(static_cast<float>(gc.maxHp) * 0.1f);
                        spec.max_hp_delta += gain;
                        spec.hp_delta += clampHeal(gain);
                        break;
                    }
                    case Neow::Bonus::THREE_ENEMY_KILL:
                        spec.add_relic = RelicId::NEOWS_LAMENT;
                        break;
                    case Neow::Bonus::HUNDRED_GOLD:
                        spec.gold_delta += clampGoldGain(100);
                        break;
                    case Neow::Bonus::RANDOM_COLORLESS_2:
                        spec.card_reward_count = 1;
                        spec.card_reward_rare = true;
                        spec.card_reward_colorless = true;
                        break;
                    case Neow::Bonus::REMOVE_TWO:
                        spec.remove_count = 2;
                        break;
                    case Neow::Bonus::ONE_RARE_RELIC:
                        spec.random_relic_prob = 1.0;
                        spec.random_relic_tier = "RARE";
                        break;
                    case Neow::Bonus::THREE_RARE_CARDS:
                        spec.card_reward_count = 1;
                        spec.card_reward_rare = true;
                        break;
                    case Neow::Bonus::TWO_FIFTY_GOLD:
                        spec.gold_delta += clampGoldGain(250);
                        break;
                    case Neow::Bonus::TRANSFORM_TWO_CARDS:
                        spec.transform_count = 2;
                        break;
                    case Neow::Bonus::TWENTY_PERCENT_HP_BONUS: {
                        const int gain = static_cast<int>(static_cast<float>(gc.maxHp) * 0.2f);
                        spec.max_hp_delta += gain;
                        spec.hp_delta += clampHeal(gain);
                        break;
                    }
                    case Neow::Bonus::BOSS_RELIC:
                        spec.random_relic_prob = 1.0;
                        spec.random_relic_tier = "BOSS";
                        break;
                    default:
                        break;
                }
            } else {
                oss << "Neow Option #" << idx;
            }
            break;
        }
        case Event::OMINOUS_FORGE:
            if (idx == 0) {
                oss << "[Forge] Upgrade a card";
                spec.upgrade_count = 1;
            } else if (idx == 1) {
                oss << "[Rummage] Obtain Warped Tongs + Curse (Pain)";
                spec.add_relic = RelicId::WARPED_TONGS;
                spec.add_cards.emplace_back(CardId::PAIN);
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::PLEADING_VAGRANT:
            if (idx == 0) {
                oss << "[Give 85 Gold] Obtain random Relic";
                spec.gold_delta = -85;
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
            } else if (idx == 1) {
                oss << "[Rob] Obtain random Relic + Curse (Shame)";
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
                spec.add_cards.emplace_back(CardId::SHAME);
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::ANCIENT_WRITING:
            if (idx == 0) {
                oss << "[Elegance] Remove a card";
                spec.remove_count = 1;
            } else {
                oss << "[Simplicity] Upgrade all Strikes and Defends";
                spec.upgrade_all_starters = true;
            }
            break;

        case Event::OLD_BEGGAR:
            if (idx == 0) {
                oss << "[Offer 75 Gold] Remove a card";
                spec.gold_delta = -75;
                spec.remove_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::BIG_FISH:
            if (idx == 0) {
                oss << "[Banana] Heal " << gc.info.hpAmount0 << " HP";
                spec.hp_delta = clampHeal(gc.info.hpAmount0);
            } else if (idx == 1) {
                oss << "[Donut] Max HP +5";
                spec.max_hp_delta = 5;
                spec.hp_delta = clampHeal(5);
            } else {
                oss << "[Box] Random Relic + Curse (Regret)";
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
                spec.add_cards.emplace_back(CardId::REGRET);
            }
            break;

        case Event::COLOSSEUM:
            if (gc.info.eventData == 0) {
                oss << "[Fight] Colosseum Round 1";
                spec.starts_combat = true;
                spec.combat_risk = "NORMAL";
            } else if (idx == 0) {
                oss << "[Cowardice] Escape";
                spec.is_leave = true;
            } else {
                oss << "[Victory] Double Elite Fight for Rare+Uncommon Relics & 100g";
                spec.starts_combat = true;
                spec.combat_risk = "ELITE";
                spec.random_relic_prob = 2.0;
                spec.random_relic_tier = "RARE";
                spec.gold_delta = clampGoldGain(100);
            }
            break;

        case Event::CURSED_TOME: {
            const int phase = gc.info.eventData;
            const int finalLoss = unfavorable ? 15 : 10;
            if (phase == 0) {
                if (idx == 0) {
                    oss << "[Read] Read Cursed Tome (-" << (6 + finalLoss) << " HP total for Book Relic)";
                    spec.hp_delta = -(6 + finalLoss);
                    spec.random_relic_prob = 1.0;
                    spec.random_relic_tier = "BOOK";
                } else {
                    oss << "[Leave] Nothing happens";
                    spec.is_leave = true;
                }
            } else if (phase >= 1 && phase <= 3) {
                oss << "[Continue] Lose " << phase << " HP";
                spec.hp_delta = -phase;
            } else {
                if (idx == 5) {
                    oss << "[Take] Obtain Book Relic (-" << finalLoss << " HP)";
                    spec.hp_delta = -finalLoss;
                    spec.random_relic_prob = 1.0;
                    spec.random_relic_tier = "BOOK";
                } else {
                    oss << "[Stop] Lose 3 HP and leave";
                    spec.hp_delta = -3;
                    spec.is_leave = true;
                }
            }
            break;
        }

        case Event::DEAD_ADVENTURER:
            if (idx == 0) {
                const int chance = gc.info.phase * 25 + (unfavorable ? 35 : 25);
                oss << "[Search] Find Loot (" << chance << "% Elite fight)";
                spec.starts_combat = true;
                spec.combat_risk = "ELITE";
                spec.random_relic_prob = 0.5;
                spec.random_relic_tier = "ANY";
                spec.gold_delta = clampGoldGain(15);
                spec.is_repeatable = true;
            } else {
                oss << "[Escape] Leave safely";
                spec.is_leave = true;
            }
            break;

        case Event::DESIGNER_IN_SPIRE: {
            const int cost0 = unfavorable ? 50 : 40;
            const int cost1 = unfavorable ? 75 : 60;
            const int cost2 = unfavorable ? 110 : 90;
            const int hpCost = unfavorable ? 5 : 3;
            switch (idx) {
                case 0:
                    oss << "[Adjustments] -" << cost0 << "g, Upgrade 1 card";
                    spec.gold_delta = -cost0;
                    spec.upgrade_count = 1;
                    break;
                case 1:
                    oss << "[Adjustments] -" << cost0 << "g, Upgrade 2 random cards";
                    spec.gold_delta = -cost0;
                    spec.upgrade_count = 2;
                    spec.upgrade_random = true;
                    break;
                case 2:
                    oss << "[Clean Up] -" << cost1 << "g, Remove 1 card";
                    spec.gold_delta = -cost1;
                    spec.remove_count = 1;
                    break;
                case 3:
                    oss << "[Clean Up] -" << cost1 << "g, Transform 2 random cards";
                    spec.gold_delta = -cost1;
                    spec.transform_count = 2;
                    break;
                case 4:
                    oss << "[Full Service] -" << cost2 << "g, Remove 1 & Upgrade 1 random";
                    spec.gold_delta = -cost2;
                    spec.remove_count = 1;
                    spec.upgrade_count = 1;
                    spec.upgrade_random = true;
                    break;
                default:
                    oss << "[Punch] Lose " << hpCost << " HP and leave";
                    spec.hp_delta = -hpCost;
                    spec.is_leave = true;
                    break;
            }
            break;
        }

        case Event::AUGMENTER:
            if (idx == 0) {
                oss << "[Test J.A.X.] Obtain J.A.X.";
                spec.add_cards.emplace_back(CardId::JAX);
            } else if (idx == 1) {
                oss << "[Become Test Subject] Transform 2 cards";
                spec.transform_count = 2;
            } else {
                oss << "[Ingest Mutagens] Obtain Mutagenic Strength";
                spec.add_relic = RelicId::MUTAGENIC_STRENGTH;
            }
            break;

        case Event::DUPLICATOR:
            if (idx == 0) {
                oss << "[Pray] Duplicate a card";
                spec.duplicate_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::FACE_TRADER:
            if (idx == 0) {
                const int gGain = unfavorable ? 50 : 75;
                oss << "[Touch] -" << gc.info.hpAmount0 << " HP, +" << gGain << "g";
                spec.hp_delta = -gc.info.hpAmount0;
                spec.gold_delta = clampGoldGain(gGain);
            } else if (idx == 1) {
                oss << "[Trade] 50% Good Face / 50% Bad Face";
                spec.random_relic_prob = 0.4;
                spec.random_relic_tier = "FACE";
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::FALLING:
            if (idx == 0 && gc.info.skillCardDeckIdx >= 0 && gc.info.skillCardDeckIdx < gc.deck.size()) {
                const auto &c = gc.deck.cards[gc.info.skillCardDeckIdx];
                oss << "[Land] Lose Skill: " << c.getName() << (c.isUpgraded() ? "+" : "");
                spec.remove_deck_idx = gc.info.skillCardDeckIdx;
            } else if (idx == 1 && gc.info.powerCardDeckIdx >= 0 && gc.info.powerCardDeckIdx < gc.deck.size()) {
                const auto &c = gc.deck.cards[gc.info.powerCardDeckIdx];
                oss << "[Channel] Lose Power: " << c.getName() << (c.isUpgraded() ? "+" : "");
                spec.remove_deck_idx = gc.info.powerCardDeckIdx;
            } else if (idx == 2 && gc.info.attackCardDeckIdx >= 0 && gc.info.attackCardDeckIdx < gc.deck.size()) {
                const auto &c = gc.deck.cards[gc.info.attackCardDeckIdx];
                oss << "[Strike] Lose Attack: " << c.getName() << (c.isUpgraded() ? "+" : "");
                spec.remove_deck_idx = gc.info.attackCardDeckIdx;
            } else {
                oss << "[Splat] Lose nothing";
                spec.is_leave = true;
            }
            break;

        case Event::FORGOTTEN_ALTAR:
            if (idx == 0) {
                oss << "[Offer Golden Idol] Obtain Bloody Idol";
                spec.lose_relic = RelicId::GOLDEN_IDOL;
                spec.add_relic = RelicId::BLOODY_IDOL;
            } else if (idx == 1) {
                oss << "[Sacrifice] +5 Max HP, -" << gc.info.hpAmount0 << " HP";
                spec.max_hp_delta = 5;
                spec.hp_delta = clampHeal(5) - gc.info.hpAmount0;
            } else {
                oss << "[Desecrate] Become Cursed (Decay)";
                spec.add_cards.emplace_back(CardId::DECAY);
            }
            break;

        case Event::THE_DIVINE_FOUNTAIN:
            if (idx == 0) {
                oss << "[Drink] Remove all Curses";
                spec.remove_all_curses = true;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::GHOSTS:
            if (idx == 0) {
                const int appCount = unfavorable ? 3 : 5;
                oss << "[Accept] Obtain " << appCount << " Apparitions, -" << gc.info.hpAmount0 << " Max HP";
                spec.max_hp_delta = -gc.info.hpAmount0;
                const int newMax = std::max(1, gc.maxHp - gc.info.hpAmount0);
                if (gc.curHp > newMax) {
                    spec.hp_delta = -(gc.curHp - newMax);
                }
                for (int i = 0; i < appCount; ++i) {
                    spec.add_cards.emplace_back(CardId::APPARITION);
                }
            } else {
                oss << "[Refuse] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::GOLDEN_IDOL:
            if (idx == 0) {
                oss << "[Take] Obtain Golden Idol (triggers trap)";
                spec.add_relic = RelicId::GOLDEN_IDOL;
                spec.max_hp_delta = -gc.info.hpAmount1;
                const int newMax = std::max(1, gc.maxHp - gc.info.hpAmount1);
                if (gc.curHp > newMax) {
                    spec.hp_delta = -(gc.curHp - newMax);
                }
            } else if (idx == 1) {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            } else if (idx == 2) {
                oss << "[Outrun] Become Cursed (Injury)";
                spec.add_cards.emplace_back(CardId::INJURY);
            } else if (idx == 3) {
                oss << "[Smash] Take " << gc.info.hpAmount0 << " damage";
                spec.hp_delta = -gc.info.hpAmount0;
            } else {
                oss << "[Hide] Lose " << gc.info.hpAmount1 << " Max HP";
                spec.max_hp_delta = -gc.info.hpAmount1;
                const int newMax = std::max(1, gc.maxHp - gc.info.hpAmount1);
                if (gc.curHp > newMax) {
                    spec.hp_delta = -(gc.curHp - newMax);
                }
            }
            break;

        case Event::GOLDEN_SHRINE:
            if (idx == 0) {
                const int gGain = unfavorable ? 50 : 100;
                oss << "[Pray] Gain " << gGain << " Gold";
                spec.gold_delta = clampGoldGain(gGain);
            } else if (idx == 1) {
                oss << "[Desecrate] Gain 275 Gold + Curse (Regret)";
                spec.gold_delta = clampGoldGain(275);
                spec.add_cards.emplace_back(CardId::REGRET);
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::WING_STATUE:
            if (idx == 0) {
                oss << "[Pray] Remove a card, -7 HP";
                spec.hp_delta = -7;
                spec.remove_count = 1;
            } else if (idx == 1) {
                oss << "[Destroy] Gain 50-80 Gold";
                spec.gold_delta = clampGoldGain(65);
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::KNOWING_SKULL:
            if (idx == 0) {
                oss << "[Riches?] +90 Gold, -" << gc.info.hpAmount0 << " HP";
                spec.hp_delta = -gc.info.hpAmount0;
                spec.gold_delta = clampGoldGain(90);
                spec.is_repeatable = true;
            } else if (idx == 1) {
                oss << "[Success?] Random Colorless Card, -" << gc.info.hpAmount1 << " HP";
                spec.hp_delta = -gc.info.hpAmount1;
                spec.card_reward_count = 1;
                spec.card_reward_colorless = true;
                spec.is_repeatable = true;
            } else if (idx == 2) {
                oss << "[A Pick Me Up?] Random Potion, -" << gc.info.hpAmount2 << " HP";
                spec.hp_delta = -gc.info.hpAmount2;
                spec.potion_reward_count = 1;
                spec.is_repeatable = true;
            } else {
                oss << "[How do I leave?] Lose 6 HP and leave";
                spec.hp_delta = -6;
                spec.is_leave = true;
            }
            break;

        case Event::THE_SSSSSERPENT:
            if (idx == 0) {
                const int gGain = unfavorable ? 150 : 175;
                oss << "[Agree] Gain " << gGain << " Gold + Curse (Doubt)";
                spec.gold_delta = clampGoldGain(gGain);
                spec.add_cards.emplace_back(CardId::DOUBT);
            } else {
                oss << "[Disagree] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::LIVING_WALL:
            if (idx == 0) {
                oss << "[Forget] Remove a card";
                spec.remove_count = 1;
            } else if (idx == 1) {
                oss << "[Change] Transform a card";
                spec.transform_count = 1;
            } else {
                oss << "[Grow] Upgrade a card";
                spec.upgrade_count = 1;
            }
            break;

        case Event::MASKED_BANDITS:
            if (idx == 0) {
                oss << "[Pay] Lose ALL Gold (-" << gc.gold << "g)";
                spec.gold_delta = -gc.gold;
            } else {
                oss << "[Fight!] Defeat Masked Bandits for Red Mask + Gold + Card";
                spec.starts_combat = true;
                spec.combat_risk = "NORMAL";
                spec.add_relic = RelicId::RED_MASK;
                spec.gold_delta = clampGoldGain(30);
                spec.card_reward_count = 1;
            }
            break;

        case Event::MINDBLOOM:
            if (idx == 0) {
                oss << "[I am War] Fight Act 1 Boss for Rare Relic + Gold + Card";
                spec.starts_combat = true;
                spec.combat_risk = "BOSS";
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "RARE";
                spec.gold_delta = clampGoldGain(unfavorable ? 25 : 50);
                spec.card_reward_count = 1;
            } else if (idx == 1) {
                oss << "[I am Awake] Upgrade all cards + Mark of the Bloom (No Heal)";
                spec.upgrade_all_cards = true;
                spec.add_relic = RelicId::MARK_OF_THE_BLOOM;
            } else if (idx == 2) {
                oss << "[I am Rich] +999 Gold + 2 Normality";
                spec.gold_delta = clampGoldGain(999);
                spec.add_cards.emplace_back(CardId::NORMALITY);
                spec.add_cards.emplace_back(CardId::NORMALITY);
            } else {
                oss << "[I am Healthy] Heal to full + Curse (Doubt)";
                spec.hp_delta = clampHeal(gc.maxHp);
                spec.add_cards.emplace_back(CardId::DOUBT);
            }
            break;

        case Event::HYPNOTIZING_COLORED_MUSHROOMS:
            if (idx == 0) {
                oss << "[Stomp] Fight Mushrooms for Odd Mushroom + Gold + Card";
                spec.starts_combat = true;
                spec.combat_risk = "NORMAL";
                spec.add_relic = RelicId::ODD_MUSHROOM;
                spec.gold_delta = clampGoldGain(25);
                spec.card_reward_count = 1;
            } else {
                const int healAmt = static_cast<int>(static_cast<float>(gc.maxHp) * 0.25f);
                oss << "[Eat] Heal " << healAmt << " HP + Curse (Parasite)";
                spec.hp_delta = clampHeal(healAmt);
                spec.add_cards.emplace_back(CardId::PARASITE);
            }
            break;

        case Event::MYSTERIOUS_SPHERE:
            if (idx == 0) {
                oss << "[Open Sphere] Fight 2 Orb Walkers for Rare Relic + 50g + Card";
                spec.starts_combat = true;
                spec.combat_risk = "ELITE";
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "RARE";
                spec.gold_delta = clampGoldGain(50);
                spec.card_reward_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::THE_NEST:
            if (idx == 0) {
                const int gGain = unfavorable ? 50 : 99;
                oss << "[Smash and Grab] Gain " << gGain << " Gold";
                spec.gold_delta = clampGoldGain(gGain);
            } else {
                oss << "[Stay in Line] Obtain Ritual Dagger, -6 HP";
                spec.hp_delta = -6;
                spec.add_cards.emplace_back(CardId::RITUAL_DAGGER);
            }
            break;

        case Event::NLOTH:
            if (idx == 0 && gc.info.relicIdx0 >= 0 && gc.info.relicIdx0 < gc.relics.size()) {
                const auto r1 = gc.relics.relics[gc.info.relicIdx0].id;
                oss << "[Offer " << getRelicName(r1) << "] Obtain N'loth's Gift";
                spec.lose_relic = r1;
                spec.add_relic = RelicId::NLOTHS_GIFT;
            } else if (idx == 1 && gc.info.relicIdx1 >= 0 && gc.info.relicIdx1 < gc.relics.size()) {
                const auto r2 = gc.relics.relics[gc.info.relicIdx1].id;
                oss << "[Offer " << getRelicName(r2) << "] Obtain N'loth's Gift";
                spec.lose_relic = r2;
                spec.add_relic = RelicId::NLOTHS_GIFT;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::NOTE_FOR_YOURSELF:
            if (idx == 0) {
                oss << "[Take and Give] Obtain " << gc.noteForYourselfCard.getName() << " & store 1 card";
                spec.add_cards.push_back(gc.noteForYourselfCard);
                spec.remove_count = 1;
            } else {
                oss << "[Ignore] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::PURIFIER:
            if (idx == 0) {
                oss << "[Pray] Remove a card";
                spec.remove_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::SCRAP_OOZE:
            if (idx == 0) {
                const int phase = gc.info.eventData;
                const int hpLoss = (unfavorable ? 5 : 3) + phase;
                const int chance = std::min(100, 10 * phase + 25);
                oss << "[Reach Inside] -" << hpLoss << " HP, " << chance << "% Relic";
                spec.hp_delta = -hpLoss;
                spec.random_relic_prob = static_cast<double>(chance) / 100.0;
                spec.random_relic_tier = "ANY";
                spec.is_repeatable = true;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::SECRET_PORTAL:
            if (idx == 0) {
                oss << "[Enter the Portal] Immediately travel to Act 3 Boss";
                spec.is_portal_to_boss = true;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::SENSORY_STONE:
            if (idx == 0) {
                oss << "[Recall x1] Add 1 Colorless Card reward";
                spec.card_reward_count = 1;
                spec.card_reward_colorless = true;
            } else if (idx == 1) {
                oss << "[Recall x2] Add 2 Colorless Card rewards, -5 HP";
                spec.hp_delta = -5;
                spec.card_reward_count = 2;
                spec.card_reward_colorless = true;
            } else {
                oss << "[Recall x3] Add 3 Colorless Card rewards, -10 HP";
                spec.hp_delta = -10;
                spec.card_reward_count = 3;
                spec.card_reward_colorless = true;
            }
            break;

        case Event::SHINING_LIGHT:
            if (idx == 0) {
                oss << "[Enter] Upgrade 2 random cards, -" << gc.info.hpAmount0 << " HP";
                spec.hp_delta = -gc.info.hpAmount0;
                spec.upgrade_count = 2;
                spec.upgrade_random = true;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::THE_CLERIC:
            if (idx == 0) {
                oss << "[Heal] -35g, Heal " << gc.info.hpAmount0 << " HP";
                spec.gold_delta = -35;
                spec.hp_delta = clampHeal(gc.info.hpAmount0);
            } else if (idx == 1) {
                const int cost = unfavorable ? 75 : 50;
                oss << "[Purify] -" << cost << "g, Remove a card";
                spec.gold_delta = -cost;
                spec.remove_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::THE_JOUST:
            if (idx == 0) {
                oss << "[Murderer] Bet 50g (70% win 100g, EV +20g)";
                spec.gold_delta = clampGoldGain(70) - 50;
            } else {
                oss << "[Owner] Bet 50g (30% win 250g, EV +25g)";
                spec.gold_delta = clampGoldGain(75) - 50;
            }
            break;

        case Event::THE_LIBRARY:
            if (idx == 0) {
                oss << "[Read] Choose 1 of 20 cards";
                spec.card_reward_count = 2; // 20択は通常の3択約2回分相当の選択質
            } else {
                oss << "[Sleep] Heal " << gc.info.hpAmount0 << " HP";
                spec.hp_delta = clampHeal(gc.info.hpAmount0);
            }
            break;

        case Event::THE_MAUSOLEUM:
            if (idx == 0) {
                oss << "[Open Coffin] Random Relic + " << (unfavorable ? "100%" : "50%") << " Writhe";
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
                if (unfavorable) {
                    spec.add_cards.emplace_back(CardId::WRITHE);
                } else {
                    spec.random_curse_prob = 0.5;
                }
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::THE_MOAI_HEAD:
            if (idx == 0) {
                oss << "[Jump Inside] Heal to full, -" << gc.info.hpAmount0 << " Max HP";
                spec.max_hp_delta = -gc.info.hpAmount0;
                const int newMax = std::max(1, gc.maxHp - gc.info.hpAmount0);
                spec.hp_delta = noHeal ? std::min(0, newMax - gc.curHp) : (newMax - gc.curHp);
            } else if (idx == 1) {
                oss << "[Offer Golden Idol] +333 Gold, Lose Golden Idol";
                spec.gold_delta = clampGoldGain(333);
                spec.lose_relic = RelicId::GOLDEN_IDOL;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::THE_WOMAN_IN_BLUE:
            if (idx == 0) {
                oss << "[Buy 1 Potion] -20g";
                spec.gold_delta = -20;
                spec.potion_reward_count = 1;
            } else if (idx == 1) {
                oss << "[Buy 2 Potions] -30g";
                spec.gold_delta = -30;
                spec.potion_reward_count = 2;
            } else if (idx == 2) {
                oss << "[Buy 3 Potions] -40g";
                spec.gold_delta = -40;
                spec.potion_reward_count = 3;
            } else {
                if (unfavorable) {
                    oss << "[Leave] Lose " << gc.info.hpAmount0 << " HP";
                    spec.hp_delta = -gc.info.hpAmount0;
                } else {
                    oss << "[Leave] Nothing happens";
                }
                spec.is_leave = true;
            }
            break;

        case Event::TOMB_OF_LORD_RED_MASK:
            if (idx == 0) {
                oss << "[Don the Red Mask] Gain 222 Gold";
                spec.gold_delta = clampGoldGain(222);
            } else if (idx == 1) {
                oss << "[Offer " << gc.gold << "g] Lose all Gold, Obtain Red Mask";
                spec.gold_delta = -gc.gold;
                spec.add_relic = RelicId::RED_MASK;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::TRANSMORGRIFIER:
            if (idx == 0) {
                oss << "[Pray] Transform a card";
                spec.transform_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::UPGRADE_SHRINE:
            if (idx == 0) {
                oss << "[Pray] Upgrade a card";
                spec.upgrade_count = 1;
            } else {
                oss << "[Leave] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::VAMPIRES:
            if (idx == 0) {
                oss << "[Offer Blood Vial] Replace all Strikes with 5 Bites";
                spec.lose_relic = RelicId::BLOOD_VIAL;
                spec.remove_all_strikes = true;
                for (int i = 0; i < 5; ++i) {
                    spec.add_cards.emplace_back(CardId::BITE);
                }
            } else if (idx == 1) {
                oss << "[Accept] Replace all Strikes with 5 Bites, -" << gc.info.hpAmount0 << " Max HP";
                spec.max_hp_delta = -gc.info.hpAmount0;
                const int newMax = std::max(1, gc.maxHp - gc.info.hpAmount0);
                if (gc.curHp > newMax) {
                    spec.hp_delta = -(gc.curHp - newMax);
                }
                spec.remove_all_strikes = true;
                for (int i = 0; i < 5; ++i) {
                    spec.add_cards.emplace_back(CardId::BITE);
                }
            } else {
                oss << "[Refuse] Nothing happens";
                spec.is_leave = true;
            }
            break;

        case Event::WE_MEET_AGAIN:
            if (idx == 0 && gc.info.potionIdx >= 0 && gc.info.potionIdx < gc.potionCapacity) {
                oss << "[Give Potion] Lose " << getPotionName(gc.potions[gc.info.potionIdx]) << " for random Relic";
                spec.lose_potion_slot = gc.info.potionIdx;
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
            } else if (idx == 1 && gc.info.gold > 0) {
                oss << "[Give " << gc.info.gold << "g] Obtain random Relic";
                spec.gold_delta = -gc.info.gold;
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
            } else if (idx == 2 && gc.info.cardIdx >= 0 && gc.info.cardIdx < gc.deck.size()) {
                const auto &c = gc.deck.cards[gc.info.cardIdx];
                oss << "[Give Card: " << c.getName() << (c.isUpgraded() ? "+" : "") << "] Obtain random Relic";
                spec.remove_deck_idx = gc.info.cardIdx;
                spec.random_relic_prob = 1.0;
                spec.random_relic_tier = "ANY";
            } else {
                oss << "[Attack] Leave without trading";
                spec.is_leave = true;
            }
            break;

        case Event::WHEEL_OF_CHANGE:
            oss << "[Play] Spin the Wheel of Change";
            break;

        case Event::WINDING_HALLS:
            if (idx == 0) {
                oss << "[Embrace Madness] Obtain 2 Madness, -" << gc.info.hpAmount0 << " HP";
                spec.hp_delta = -gc.info.hpAmount0;
                spec.add_cards.emplace_back(CardId::MADNESS);
                spec.add_cards.emplace_back(CardId::MADNESS);
            } else if (idx == 1) {
                oss << "[Press On] Heal " << gc.info.hpAmount1 << " HP + Curse (Writhe)";
                spec.hp_delta = clampHeal(gc.info.hpAmount1);
                spec.add_cards.emplace_back(CardId::WRITHE);
            } else {
                oss << "[Retrace Your Steps] Lose " << gc.info.hpAmount2 << " Max HP";
                spec.max_hp_delta = -gc.info.hpAmount2;
                const int newMax = std::max(1, gc.maxHp - gc.info.hpAmount2);
                if (gc.curHp > newMax) {
                    spec.hp_delta = -(gc.curHp - newMax);
                }
            }
            break;

        case Event::WORLD_OF_GOOP:
            if (idx == 0) {
                oss << "[Gather Gold] +75 Gold, -11 HP";
                spec.hp_delta = -11;
                spec.gold_delta = clampGoldGain(75);
            } else {
                oss << "[Leave It] Lose " << gc.info.goldLoss << " Gold";
                spec.gold_delta = -gc.info.goldLoss;
            }
            break;

        default:
            oss << "Event Option #" << idx;
            break;
    }

    spec.label = oss.str();
    return spec;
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
            oss << buildEventOptionSpec(gc, a.getIdx1()).label;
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
        std::uint64_t rng_seed = 42,
        const std::vector<double> &eval_weights = {}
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
        if (!eval_weights.empty()) {
            cfg.weights = CombatEvalWeights::fromVector(eval_weights);
        }

        py::gil_scoped_release release;
        return searchBattleDeterminized(bc, cfg);
    }

    // 現在の戦闘盤面から戦闘終了（または max_steps）まで C++ 内部で一括プレイアウトする（戦闘評価重み学習用・GIL完全解放）
    py::dict playoutBattle(
        int determinizations = 4,
        int lookahead_turns = 2,
        int intra_turn_beam = 24,
        int inter_turn_beam = 4,
        int max_actions_per_turn = 14,
        std::uint64_t rng_seed = 42,
        const std::vector<double> &eval_weights = {},
        int max_steps = 400,
        bool fast_proxy = false
    ) const {
        if (!inBattle) {
            throw std::runtime_error("戦闘中ではない状態で playout_battle() が呼ばれました。");
        }
        CombatEvalWeights weights = eval_weights.empty()
            ? getDefaultCombatEvalWeights()
            : CombatEvalWeights::fromVector(eval_weights);

        BattleContext simBc = bc;
        const bool isElite = (gc.curRoom == Room::ELITE);
        const bool isBoss = isBossEncounter(simBc.encounter);
        const bool isHeart = (simBc.encounter == MonsterEncounter::THE_HEART);
        const int startHp = simBc.player.curHp;
        const int maxHpVal = std::max(1, simBc.player.maxHp);
        const int startPotions = countPotions(simBc) - countFairyPotions(simBc);
        const int startFairies = countFairyPotions(simBc);

        int stepsTaken = 0;
        {
            py::gil_scoped_release release;
            // プレイアウト自体も未公開山札順・モンスターAI乱数を rng_seed で再サンプリングし、真のシードへの過学習を防ぐ
            determinizeBattleContext(simBc, rng_seed ^ 0x9e3779b97f4a7c15ULL);

            while (simBc.outcome == Outcome::UNDECIDED && stepsTaken < max_steps) {
                const auto legal = enumerateBattleActions(simBc);
                if (legal.empty()) {
                    break;
                }
                int chosenIdx = 0;
                if (legal.size() > 1) {
                    CombatSearchConfig cfg;
                    cfg.determinizations = determinizations;
                    cfg.lookahead_turns = lookahead_turns;
                    cfg.intra_turn_beam = intra_turn_beam;
                    cfg.inter_turn_beam = inter_turn_beam;
                    cfg.max_actions_per_turn = max_actions_per_turn;
                    cfg.is_elite = isElite;
                    cfg.is_boss = isBoss;
                    cfg.is_heart = isHeart;
                    cfg.allow_heart_budget_boost = !fast_proxy;
                    cfg.rng_seed = rng_seed * 1000003ULL + static_cast<std::uint64_t>(stepsTaken) * 9176ULL + 17ULL;
                    cfg.weights = weights;
                    const auto res = searchBattleDeterminized(simBc, cfg);
                    chosenIdx = res.best_action_index;
                }
                if (chosenIdx < 0 || chosenIdx >= static_cast<int>(legal.size())) {
                    chosenIdx = 0;
                }
                legal[chosenIdx].execute(simBc);
                ++stepsTaken;
            }
        }

        const bool won = (simBc.outcome == Outcome::PLAYER_VICTORY);
        const int endHp = won ? simBc.player.curHp : 0;
        const int endFairies = countFairyPotions(simBc);
        const int endPotions = countPotions(simBc) - endFairies;

        py::dict out;
        out["won"] = won;
        out["outcome"] = battleOutcomeToString(simBc.outcome);
        out["start_hp"] = startHp;
        out["end_hp"] = endHp;
        out["max_hp"] = maxHpVal;
        out["turn"] = simBc.turn;
        out["steps"] = stepsTaken;
        out["potions_used"] = std::max(0, startPotions - endPotions);
        out["fairies_used"] = std::max(0, startFairies - endFairies);
        out["is_elite"] = isElite;
        out["is_boss"] = isBoss;
        out["is_heart"] = isHeart;
        return out;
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

            py::list powerList;
            auto pushPwr = [&](CardId cid, const char *pname, int amt) {
                if (amt > 0) {
                    py::dict pd;
                    pd["id"] = static_cast<int>(cid);
                    pd["name"] = pname;
                    pd["amount"] = amt;
                    powerList.append(std::move(pd));
                }
            };
            pushPwr(CardId::CORRUPTION, "Corruption", bc.player.hasStatus<PlayerStatus::CORRUPTION>() ? 1 : 0);
            pushPwr(CardId::BARRICADE, "Barricade", bc.player.hasStatus<PlayerStatus::BARRICADE>() ? 1 : 0);
            pushPwr(CardId::FEEL_NO_PAIN, "Feel No Pain", bc.player.getStatus<PlayerStatus::FEEL_NO_PAIN>());
            pushPwr(CardId::DARK_EMBRACE, "Dark Embrace", bc.player.getStatus<PlayerStatus::DARK_EMBRACE>());
            pushPwr(CardId::DEMON_FORM, "Demon Form", bc.player.getStatus<PlayerStatus::DEMON_FORM>());
            pushPwr(CardId::METALLICIZE, "Metallicize", bc.player.getStatus<PlayerStatus::METALLICIZE>() + bc.player.getStatus<PlayerStatus::PLATED_ARMOR>());
            pushPwr(CardId::EVOLVE, "Evolve", bc.player.getStatus<PlayerStatus::EVOLVE>());
            pushPwr(CardId::FIRE_BREATHING, "Fire Breathing", bc.player.getStatus<PlayerStatus::FIRE_BREATHING>());
            pushPwr(CardId::JUGGERNAUT, "Juggernaut", bc.player.getStatus<PlayerStatus::JUGGERNAUT>());
            pushPwr(CardId::RUPTURE, "Rupture", bc.player.getStatus<PlayerStatus::RUPTURE>());
            pushPwr(CardId::BRUTALITY, "Brutality", bc.player.getStatus<PlayerStatus::BRUTALITY>());
            pushPwr(CardId::COMBUST, "Combust", bc.player.getStatus<PlayerStatus::COMBUST>());
            pushPwr(CardId::BUFFER, "Buffer", bc.player.getStatus<PlayerStatus::BUFFER>());
            b["active_powers"] = std::move(powerList);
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
                const int evIdx = static_cast<int>(gc.curEvent);
                ev["event_id"] = evIdx;
                ev["event_key"] = (evIdx >= 0 && evIdx <= static_cast<int>(Event::WORLD_OF_GOOP))
                    ? eventIdStrings[evIdx] : "UNKNOWN";
                ev["event_name"] = (evIdx >= 0 && evIdx <= static_cast<int>(Event::WORLD_OF_GOOP))
                    ? eventGameNames[evIdx] : "Unknown Event";
                ev["event_data"] = gc.info.eventData;

                py::list optList;
                for (int i = 0; i < static_cast<int>(cachedGameActions.size()); ++i) {
                    const int optIdx = cachedGameActions[i].getIdx1();
                    const auto spec = buildEventOptionSpec(gc, optIdx);
                    py::dict od;
                    od["action_index"] = i;
                    od["option_idx"] = spec.option_idx;
                    od["label"] = spec.label;
                    od["hp_delta"] = spec.hp_delta;
                    od["max_hp_delta"] = spec.max_hp_delta;
                    od["gold_delta"] = spec.gold_delta;

                    py::list addCards;
                    for (const auto &c : spec.add_cards) {
                        py::dict cd;
                        cd["id"] = static_cast<int>(c.id);
                        cd["name"] = c.getName();
                        cd["upgraded"] = c.isUpgraded();
                        cd["upgrade_count"] = c.getUpgraded();
                        cd["type"] = static_cast<int>(c.getType());
                        cd["rarity"] = static_cast<int>(c.getRarity());
                        addCards.append(std::move(cd));
                    }
                    od["add_cards"] = std::move(addCards);
                    od["remove_deck_idx"] = spec.remove_deck_idx;
                    od["remove_count"] = spec.remove_count;
                    od["remove_all_strikes"] = spec.remove_all_strikes;
                    od["remove_all_curses"] = spec.remove_all_curses;
                    od["upgrade_count"] = spec.upgrade_count;
                    od["upgrade_random"] = spec.upgrade_random;
                    od["upgrade_all_starters"] = spec.upgrade_all_starters;
                    od["upgrade_all_cards"] = spec.upgrade_all_cards;
                    od["duplicate_count"] = spec.duplicate_count;
                    od["transform_count"] = spec.transform_count;

                    if (spec.add_relic != RelicId::INVALID) {
                        py::dict rd;
                        rd["id"] = static_cast<int>(spec.add_relic);
                        rd["name"] = getRelicName(spec.add_relic);
                        rd["data"] = (spec.add_relic == RelicId::NEOWS_LAMENT) ? 3 : 0;
                        od["add_relic"] = std::move(rd);
                    } else {
                        od["add_relic"] = py::none();
                    }
                    od["lose_relic_id"] = (spec.lose_relic != RelicId::INVALID)
                        ? static_cast<int>(spec.lose_relic) : -1;
                    od["lose_potion_slot"] = spec.lose_potion_slot;
                    od["random_relic_prob"] = spec.random_relic_prob;
                    od["random_relic_tier"] = spec.random_relic_tier;
                    od["random_curse_prob"] = spec.random_curse_prob;
                    od["card_reward_count"] = spec.card_reward_count;
                    od["card_reward_rare"] = spec.card_reward_rare;
                    od["card_reward_colorless"] = spec.card_reward_colorless;
                    od["potion_reward_count"] = spec.potion_reward_count;
                    od["starts_combat"] = spec.starts_combat;
                    od["combat_risk"] = spec.combat_risk;
                    od["is_portal_to_boss"] = spec.is_portal_to_boss;
                    od["is_repeatable"] = spec.is_repeatable;
                    od["is_leave"] = spec.is_leave;
                    optList.append(std::move(od));
                }
                ev["options"] = std::move(optList);
                d["event"] = std::move(ev);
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

    py::list powerList;
    auto pushPwr = [&](CardId cid, const char *pname, int amt) {
        if (amt > 0) {
            py::dict pd;
            pd["id"] = static_cast<int>(cid);
            pd["name"] = pname;
            pd["amount"] = amt;
            powerList.append(std::move(pd));
        }
    };
    pushPwr(CardId::CORRUPTION, "Corruption", bc.player.hasStatus<PlayerStatus::CORRUPTION>() ? 1 : 0);
    pushPwr(CardId::BARRICADE, "Barricade", bc.player.hasStatus<PlayerStatus::BARRICADE>() ? 1 : 0);
    pushPwr(CardId::FEEL_NO_PAIN, "Feel No Pain", bc.player.getStatus<PlayerStatus::FEEL_NO_PAIN>());
    pushPwr(CardId::DARK_EMBRACE, "Dark Embrace", bc.player.getStatus<PlayerStatus::DARK_EMBRACE>());
    pushPwr(CardId::DEMON_FORM, "Demon Form", bc.player.getStatus<PlayerStatus::DEMON_FORM>());
    pushPwr(CardId::METALLICIZE, "Metallicize", bc.player.getStatus<PlayerStatus::METALLICIZE>() + bc.player.getStatus<PlayerStatus::PLATED_ARMOR>());
    pushPwr(CardId::EVOLVE, "Evolve", bc.player.getStatus<PlayerStatus::EVOLVE>());
    pushPwr(CardId::FIRE_BREATHING, "Fire Breathing", bc.player.getStatus<PlayerStatus::FIRE_BREATHING>());
    pushPwr(CardId::JUGGERNAUT, "Juggernaut", bc.player.getStatus<PlayerStatus::JUGGERNAUT>());
    pushPwr(CardId::RUPTURE, "Rupture", bc.player.getStatus<PlayerStatus::RUPTURE>());
    pushPwr(CardId::BRUTALITY, "Brutality", bc.player.getStatus<PlayerStatus::BRUTALITY>());
    pushPwr(CardId::COMBUST, "Combust", bc.player.getStatus<PlayerStatus::COMBUST>());
    pushPwr(CardId::BUFFER, "Buffer", bc.player.getStatus<PlayerStatus::BUFFER>());
    b["active_powers"] = std::move(powerList);
    return b;
}

// 決定化ホライゾン到達葉ノード（ターン開始境界または戦闘終了盤面）を StateEncoder 用 Python 辞書へ変換する
static py::dict encodeHorizonLeafPy(
    const BattleContext &leafBc,
    bool isElite,
    bool isBoss,
    bool isHeart
) {
    py::dict item;
    item["cur_hp"] = leafBc.player.curHp;
    item["max_hp"] = std::max(1, leafBc.player.maxHp);
    const bool undecided = (leafBc.outcome == Outcome::UNDECIDED);
    item["outcome"] =
        leafBc.outcome == Outcome::PLAYER_VICTORY ? "VICTORY" :
        leafBc.outcome == Outcome::PLAYER_LOSS ? "LOSS" : "UNDECIDED";
    item["in_battle"] = undecided;
    item["screen_state"] = undecided ? "BATTLE" : "REWARDS";

    py::list potList;
    for (int i = 0; i < leafBc.potionCapacity; ++i) {
        if (leafBc.potions[i] != Potion::EMPTY_POTION_SLOT && leafBc.potions[i] != Potion::INVALID) {
            py::dict pd;
            pd["slot"] = i;
            pd["id"] = static_cast<int>(leafBc.potions[i]);
            pd["name"] = getPotionName(leafBc.potions[i]);
            potList.append(std::move(pd));
        }
    }
    item["potions"] = std::move(potList);
    item["potion_capacity"] = leafBc.potionCapacity;
    if (undecided) {
        item["battle"] = encodeBattleDictPy(leafBc, isElite, isBoss, isHeart);
    }
    return item;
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
    std::uint64_t rng_seed = 42,
    const std::vector<double> &eval_weights = {}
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
    if (!eval_weights.empty()) {
        cfg.weights = CombatEvalWeights::fromVector(eval_weights);
    }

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

#include "ppo_batch_env.hpp"
#include "gumbel_mcts.hpp"

PYBIND11_MODULE(spire_core, m) {
    m.doc() = "Slay the Spire 高速 C++ シミュレーター & 戦闘探索拡張 (sts_lightspeed ベース)";

    m.def("combat_eval_weight_names", &spire::CombatEvalWeights::names,
          "戦闘評価重みベクトルの各次元名リストを返す");

    m.def("get_default_combat_eval_weights", []() {
        return spire::getDefaultCombatEvalWeights().toVector();
    }, "現在のデフォルト戦闘評価重みベクトル (16次元) を返す");

    m.def("set_default_combat_eval_weights", [](const std::vector<double> &v) {
        if (v.empty()) {
            spire::setDefaultCombatEvalWeights(spire::CombatEvalWeights{});
        } else {
            spire::setDefaultCombatEvalWeights(spire::CombatEvalWeights::fromVector(v));
        }
    }, py::arg("weights"), "デフォルト戦闘評価重みベクトル (16次元) を更新する（空リストで初期値 1.0 にリセット）");

    m.def("search_battle_snapshot", &spire::searchBattleSnapshotPy,
          py::arg("snapshot"),
          py::arg("determinizations") = 8,
          py::arg("lookahead_turns") = 1,
          py::arg("intra_turn_beam") = 24,
          py::arg("inter_turn_beam") = 4,
          py::arg("max_actions_per_turn") = 14,
          py::arg("rng_seed") = 42,
          py::arg("eval_weights") = std::vector<double>{},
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
        .def_readonly("sample_pv", &spire::CandidateEval::sample_pv)
        .def("get_leaf_states", [](const spire::CandidateEval &c) {
            py::list out;
            for (const auto &lbc : c.sample_leaves) {
                out.append(spire::encodeHorizonLeafPy(lbc, c.is_elite, c.is_boss, c.is_heart));
            }
            return out;
        });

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
             py::arg("rng_seed") = 42,
             py::arg("eval_weights") = std::vector<double>{})
        .def("playout_battle", &spire::SpireEnv::playoutBattle,
             py::arg("determinizations") = 4,
             py::arg("lookahead_turns") = 2,
             py::arg("intra_turn_beam") = 24,
             py::arg("inter_turn_beam") = 4,
             py::arg("max_actions_per_turn") = 14,
             py::arg("rng_seed") = 42,
             py::arg("eval_weights") = std::vector<double>{},
             py::arg("max_steps") = 400,
             py::arg("fast_proxy") = false)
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
             py::arg("max_steps") = 50000)
        .def("encode_policy_frame", [](const spire::SpireEnv &self, bool target_heart, bool include_privileged, int combat_id) {
            spire::ppo::BatchFrameArrays out(1);
            spire::ppo::encodeEnvSlotFrame(self, combat_id, target_heart, include_privileged, out.slotPtrs(0));
            return out.toPyDict();
        },
             py::arg("target_heart") = true,
             py::arg("include_privileged") = false,
             py::arg("combat_id") = 0,
             "単一 SpireEnv の現在状態を Pointer-Style Policy 用のバッチ長1 NumPy フレーム辞書へ高速変換する")
        .def("determinize_world", [](spire::SpireEnv &self, std::uint64_t world_seed) {
            spire::gumbel::determinizeSpireWorld(self, world_seed);
        }, py::arg("world_seed"), "公開状態を保ったまま未公開の将来乱数・山札順・遭遇列を再サンプリングする");

    py::class_<spire::ppo::BatchSpireEnv>(m, "BatchSpireEnv")
        .def(py::init<int, const std::string &, std::uint64_t, const std::vector<int> &, bool, int, bool>(),
             py::arg("num_envs") = 16,
             py::arg("character") = "IRONCLAD",
             py::arg("start_seed") = 100000,
             py::arg("ascension_schedule") = std::vector<int>{20},
             py::arg("target_heart") = true,
             py::arg("num_threads") = 8,
             py::arg("auto_single") = true)
        .def_readonly("num_envs", &spire::ppo::BatchSpireEnv::numEnvs)
        .def_readwrite("reward_gamma", &spire::ppo::BatchSpireEnv::rewardGamma)
        .def_readwrite("hp_potential_coef", &spire::ppo::BatchSpireEnv::hpPotentialCoef)
        .def("observe", &spire::ppo::BatchSpireEnv::observe,
             py::arg("include_privileged") = true)
        .def("step", &spire::ppo::BatchSpireEnv::step,
             py::arg("actions"),
             py::arg("include_privileged") = true)
        .def("compute_combat_exit_teacher", &spire::ppo::BatchSpireEnv::computeCombatExitTeacher,
             py::arg("det") = 3,
             py::arg("elite_det") = 4,
             py::arg("boss_det") = 5,
             py::arg("intra_beam") = 20,
             py::arg("inter_beam") = 4,
             py::arg("temperature") = 12.0f,
             py::arg("rng_seed") = 77777)
        .def("clone_env", &spire::ppo::BatchSpireEnv::cloneEnv, py::arg("idx"))
        .def("slot_target_heart", &spire::ppo::BatchSpireEnv::slotTargetHeart, py::arg("idx"));

    py::class_<spire::gumbel::BatchGumbelEnv>(m, "BatchGumbelEnv")
        .def(py::init<int, const std::string &, std::uint64_t, const std::vector<int> &, bool, int, bool>(),
             py::arg("num_envs") = 32,
             py::arg("character") = "IRONCLAD",
             py::arg("start_seed") = 300000,
             py::arg("ascension_schedule") = std::vector<int>{20},
             py::arg("target_heart") = true,
             py::arg("num_threads") = 12,
             py::arg("auto_single") = true)
        .def_property_readonly("num_envs", &spire::gumbel::BatchGumbelEnv::numEnvs)
        .def("observe", [](spire::gumbel::BatchGumbelEnv &self, bool include_privileged) {
            return self.baseEnv.observe(include_privileged);
        }, py::arg("include_privileged") = false)
        .def("reset_fixed_panel", &spire::gumbel::BatchGumbelEnv::resetFixedPanel,
             py::arg("seeds"),
             py::arg("ascensions"),
             py::arg("target_hearts"))
        .def("enable_self_play_auto_reset", &spire::gumbel::BatchGumbelEnv::enableSelfPlayAutoReset)
        .def("all_fixed_finished", &spire::gumbel::BatchGumbelEnv::allFixedFinished)
        .def("get_fixed_panel_results", &spire::gumbel::BatchGumbelEnv::getFixedPanelResults)
        .def("begin_move_search", &spire::gumbel::BatchGumbelEnv::beginMoveSearch,
             py::arg("num_sims") = 64,
             py::arg("num_worlds") = 8,
             py::arg("max_depth") = 20,
             py::arg("gumbel_k") = 16,
             py::arg("wave_size") = 8,
             py::arg("c_puct") = 1.5f,
             py::arg("c_scale") = 4.0f,
             py::arg("add_gumbel_noise") = true,
             py::arg("rng_seed") = 12345)
        .def("collect_search_leaves", &spire::gumbel::BatchGumbelEnv::collectSearchLeaves)
        .def("submit_search_leaves", &spire::gumbel::BatchGumbelEnv::submitSearchLeaves,
             py::arg("log_probs"),
             py::arg("values"))
        .def("finish_move_and_step", &spire::gumbel::BatchGumbelEnv::finishMoveAndStep,
             py::arg("temperature") = 0.0f,
             py::arg("include_privileged") = true,
             py::arg("rng_seed") = 54321);
}
