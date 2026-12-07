// 本家 BattleContext と CommunicationMod スナップショット復元 BattleContext の
// パリティ（完全一致）検証ヘッダ。
// 復元漏れ・ステータスビット抜け・ダメージ計算ズレ・リーサル見逃しを機械的に検出する。

#pragma once

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "battle_snapshot.hpp"
#include "combat_search.hpp"
#include "game/GameContext.h"
#include "sim/search/Action.h"

namespace spire {

using namespace sts;

// sts::MonsterId -> CommunicationMod (Java クラス ID) 変換
inline std::string monsterIdToCommId(MonsterId id) {
    switch (id) {
        case MonsterId::ACID_SLIME_L: return "AcidSlime_L";
        case MonsterId::ACID_SLIME_M: return "AcidSlime_M";
        case MonsterId::ACID_SLIME_S: return "AcidSlime_S";
        case MonsterId::AWAKENED_ONE: return "AwakenedOne";
        case MonsterId::BEAR: return "BanditBear";
        case MonsterId::BLUE_SLAVER: return "SlaverBlue";
        case MonsterId::BOOK_OF_STABBING: return "BookOfStabbing";
        case MonsterId::BRONZE_AUTOMATON: return "BronzeAutomaton";
        case MonsterId::BRONZE_ORB: return "BronzeOrb";
        case MonsterId::BYRD: return "Byrd";
        case MonsterId::CENTURION: return "Centurion";
        case MonsterId::CHOSEN: return "Chosen";
        case MonsterId::CORRUPT_HEART: return "CorruptHeart";
        case MonsterId::CULTIST: return "Cultist";
        case MonsterId::DAGGER: return "Dagger";
        case MonsterId::DARKLING: return "Darkling";
        case MonsterId::DECA: return "Deca";
        case MonsterId::DONU: return "Donu";
        case MonsterId::EXPLODER: return "Exploder";
        case MonsterId::FAT_GREMLIN: return "GremlinFat";
        case MonsterId::FUNGI_BEAST: return "FungiBeast";
        case MonsterId::GIANT_HEAD: return "GiantHead";
        case MonsterId::GREEN_LOUSE: return "FuzzyLouseDefensive";
        case MonsterId::GREMLIN_LEADER: return "GremlinLeader";
        case MonsterId::GREMLIN_NOB: return "GremlinNob";
        case MonsterId::GREMLIN_WIZARD: return "GremlinWizard";
        case MonsterId::HEXAGHOST: return "Hexaghost";
        case MonsterId::JAW_WORM: return "JawWorm";
        case MonsterId::LAGAVULIN: return "Lagavulin";
        case MonsterId::LOOTER: return "Looter";
        case MonsterId::MAD_GREMLIN: return "GremlinWarrior";
        case MonsterId::MUGGER: return "Mugger";
        case MonsterId::MYSTIC: return "Healer";
        case MonsterId::NEMESIS: return "Nemesis";
        case MonsterId::ORB_WALKER: return "Orb Walker";
        case MonsterId::POINTY: return "BanditChild";
        case MonsterId::RED_LOUSE: return "FuzzyLouseNormal";
        case MonsterId::RED_SLAVER: return "SlaverRed";
        case MonsterId::REPTOMANCER: return "Reptomancer";
        case MonsterId::REPULSOR: return "Repulsor";
        case MonsterId::ROMEO: return "BanditLeader";
        case MonsterId::SENTRY: return "Sentry";
        case MonsterId::SHELLED_PARASITE: return "Shelled Parasite";
        case MonsterId::SHIELD_GREMLIN: return "GremlinTsundere";
        case MonsterId::SLIME_BOSS: return "SlimeBoss";
        case MonsterId::SNAKE_PLANT: return "SnakePlant";
        case MonsterId::SNEAKY_GREMLIN: return "GremlinThief";
        case MonsterId::SNECKO: return "Snecko";
        case MonsterId::SPHERIC_GUARDIAN: return "SphericGuardian";
        case MonsterId::SPIKER: return "Spiker";
        case MonsterId::SPIKE_SLIME_L: return "SpikeSlime_L";
        case MonsterId::SPIKE_SLIME_M: return "SpikeSlime_M";
        case MonsterId::SPIKE_SLIME_S: return "SpikeSlime_S";
        case MonsterId::SPIRE_GROWTH: return "Serpent";
        case MonsterId::SPIRE_SHIELD: return "SpireShield";
        case MonsterId::SPIRE_SPEAR: return "SpireSpear";
        case MonsterId::TASKMASTER: return "SlaverBoss";
        case MonsterId::THE_CHAMP: return "Champ";
        case MonsterId::THE_COLLECTOR: return "TheCollector";
        case MonsterId::THE_GUARDIAN: return "TheGuardian";
        case MonsterId::THE_MAW: return "Maw";
        case MonsterId::TIME_EATER: return "TimeEater";
        case MonsterId::TORCH_HEAD: return "TorchHead";
        case MonsterId::TRANSIENT: return "Transient";
        case MonsterId::WRITHING_MASS: return "WrithingMass";
        default: return "UNKNOWN_MONSTER";
    }
}

// PlayerStatus -> CommunicationMod (Java AbstractPower.ID) 変換
inline std::string playerStatusToCommId(PlayerStatus s) {
    switch (s) {
        case PS::STRENGTH: return "Strength";
        case PS::DEXTERITY: return "Dexterity";
        case PS::ARTIFACT: return "Artifact";
        case PS::FOCUS: return "Focus";
        case PS::VULNERABLE: return "Vulnerable";
        case PS::WEAK: return "Weakened";
        case PS::FRAIL: return "Frail";
        case PS::METALLICIZE: return "Metallicize";
        case PS::PLATED_ARMOR: return "Plated Armor";
        case PS::DEMON_FORM: return "Demon Form";
        case PS::BARRICADE: return "Barricade";
        case PS::CORRUPTION: return "Corruption";
        case PS::FEEL_NO_PAIN: return "Feel No Pain";
        case PS::DARK_EMBRACE: return "Dark Embrace";
        case PS::EVOLVE: return "Evolve";
        case PS::FIRE_BREATHING: return "Fire Breathing";
        case PS::JUGGERNAUT: return "Juggernaut";
        case PS::BRUTALITY: return "Brutality";
        case PS::COMBUST: return "Combust";
        case PS::RUPTURE: return "Rupture";
        case PS::FLAME_BARRIER: return "Flame Barrier";
        case PS::DOUBLE_TAP: return "Double Tap";
        case PS::RAGE: return "Rage";
        case PS::LOSE_STRENGTH: return "Flex";
        case PS::LOSE_DEXTERITY: return "DexLoss";
        case PS::NO_DRAW: return "No Draw";
        case PS::NO_BLOCK: return "NoBlockPower";
        case PS::BUFFER: return "Buffer";
        case PS::INTANGIBLE: return "IntangiblePlayer";
        case PS::THORNS: return "Thorns";
        case PS::REGEN: return "Regeneration";
        case PS::ENERGIZED: return "Energized";
        case PS::NEXT_TURN_BLOCK: return "Next Turn Block";
        case PS::ENTANGLED: return "Entangled";
        case PS::CONFUSED: return "Confusion";
        case PS::CONSTRICTED: return "Constricted";
        case PS::HEX: return "Hex";
        case PS::DRAW_REDUCTION: return "Draw Reduction";
        case PS::DOUBLE_DAMAGE: return "Double Damage";
        case PS::DUPLICATION: return "DuplicationPower";
        case PS::PEN_NIB: return "Pen Nib";
        case PS::VIGOR: return "Vigor";
        case PS::BLUR: return "Blur";
        case PS::DRAW_CARD_NEXT_TURN: return "Draw Card";
        case PS::FREE_ATTACK_POWER: return "FreeAttackPower";
        case PS::MAYHEM: return "Mayhem";
        case PS::PANACHE: return "Panache";
        case PS::SADISTIC: return "Sadistic";
        case PS::MAGNETISM: return "Magnetism";
        case PS::RITUAL: return "Ritual";
        case PS::SURROUNDED: return "Surrounded";
        case PS::EQUILIBRIUM: return "Equilibrium";
        case PS::FASTING: return "Fasting";
        case PS::BIAS: return "Bias";
        case PS::WRAITH_FORM: return "Wraith Form v2";
        case PS::BLASPHEMER: return "EndTurnDeath";
        case PS::THE_BOMB: return "TheBomb";
        default: return std::string("UNMAPPED_PS_") + playerStatusEnumStrings[static_cast<int>(s)];
    }
}

// MonsterStatus -> CommunicationMod (Java AbstractPower.ID) 変換
inline std::string monsterStatusToCommId(MonsterStatus s) {
    switch (s) {
        case MS::STRENGTH: return "Strength";
        case MS::VULNERABLE: return "Vulnerable";
        case MS::WEAK: return "Weakened";
        case MS::ARTIFACT: return "Artifact";
        case MS::METALLICIZE: return "Metallicize";
        case MS::PLATED_ARMOR: return "Plated Armor";
        case MS::POISON: return "Poison";
        case MS::REGEN: return "Regenerate";
        case MS::SHACKLED: return "Shackled";
        case MS::ANGRY: return "Angry";
        case MS::ENRAGE: return "Anger";
        case MS::RITUAL: return "Ritual";
        case MS::THORNS: return "Thorns";
        case MS::CURL_UP: return "Curl Up";
        case MS::MODE_SHIFT: return "Mode Shift";
        case MS::SPORE_CLOUD: return "Spore Cloud";
        case MS::BARRICADE: return "Barricade";
        case MS::MALLEABLE: return "Malleable";
        case MS::SHARP_HIDE: return "Sharp Hide";
        case MS::BEAT_OF_DEATH: return "BeatOfDeath";
        case MS::INVINCIBLE: return "Invincible";
        case MS::MINION: return "Minion";
        case MS::FLIGHT: return "Flight";
        case MS::CURIOSITY: return "Curiosity";
        case MS::FADING: return "Fading";
        case MS::GENERIC_STRENGTH_UP: return "Generic Strength Up";
        case MS::INTANGIBLE: return "Intangible";
        case MS::SLOW: return "Slow";
        case MS::THIEVERY: return "Thievery";
        case MS::TIME_WARP: return "Time Warp";
        case MS::REACTIVE: return "Compulsive";
        case MS::ASLEEP: return "Asleep";
        case MS::PAINFUL_STABS: return "Painful Stabs";
        case MS::REGROW: return "Life Link";
        case MS::SHIFTING: return "Shifting";
        case MS::STASIS: return "Stasis";
        case MS::MINION_LEADER: return "INTERNAL_MINION_LEADER";
        case MS::BLOCK_RETURN: return "BlockReturnPower";
        case MS::CHOKED: return "Choked";
        case MS::CORPSE_EXPLOSION: return "CorpseExplosionPower";
        case MS::LOCK_ON: return "Lockon";
        case MS::MARK: return "PathToVictoryPower";
        default: return std::string("UNMAPPED_MS_") + enemyStatusStrings[static_cast<int>(s)];
    }
}

// 現在の本家 BattleContext から CommunicationMod 相当の BattleSnapshotInput をエクスポート
inline BattleSnapshotInput exportBattleSnapshotFromContext(
    const GameContext &gc,
    const BattleContext &bc
) {
    BattleSnapshotInput snap;
    snap.ascension = bc.ascension;
    snap.floor_num = bc.floorNum;
    snap.turn = bc.turn + 1;
    snap.is_elite = (gc.curRoom == Room::ELITE);
    snap.is_boss = isBossEncounter(bc.encounter);
    snap.is_heart = (bc.encounter == MonsterEncounter::THE_HEART);

    snap.cur_hp = bc.player.curHp;
    snap.max_hp = bc.player.maxHp;
    snap.gold = static_cast<int>(bc.player.gold);
    snap.energy = bc.player.energy;
    snap.energy_per_turn = 3; // comm_parser.py の現状送信仕様と同じにして差分を検出する
    snap.block = bc.player.block;

    // プレイヤーレリック（SaveFileMappings.h の公式文字列で出力、AKABEKO=0 を含むため 0 始まり）
    for (int r = 0; r < static_cast<int>(RelicId::INVALID); ++r) {
        const auto rid = static_cast<RelicId>(r);
        if (bc.player.hasRelicRuntime(rid)) {
            nlohmann::json j = rid;
            if (j.is_string()) {
                const std::string rStr = j.get<std::string>();
                snap.relic_ids.push_back(rStr);
                switch (rid) {
                    case RelicId::HAPPY_FLOWER:
                        snap.relic_counters[rStr] = bc.player.happyFlowerCounter;
                        break;
                    case RelicId::INCENSE_BURNER:
                        snap.relic_counters[rStr] = bc.player.incenseBurnerCounter;
                        break;
                    case RelicId::INK_BOTTLE:
                        snap.relic_counters[rStr] = bc.player.inkBottleCounter;
                        break;
                    case RelicId::INSERTER:
                        snap.relic_counters[rStr] = bc.player.inserterCounter;
                        break;
                    case RelicId::NUNCHAKU:
                        snap.relic_counters[rStr] = bc.player.nunchakuCounter;
                        break;
                    case RelicId::PEN_NIB:
                        snap.relic_counters[rStr] = bc.player.penNibCounter;
                        break;
                    case RelicId::SUNDIAL:
                        snap.relic_counters[rStr] = bc.player.sundialCounter;
                        break;
                    default:
                        break;
                }
            }
        }
    }

    // プレイヤーパワー
    if (bc.player.strength != 0) {
        snap.player_powers.push_back({"Strength", bc.player.strength});
    }
    if (bc.player.dexterity != 0) {
        snap.player_powers.push_back({"Dexterity", bc.player.dexterity});
    }
    if (bc.player.artifact > 0) {
        snap.player_powers.push_back({"Artifact", bc.player.artifact});
    }
    if (bc.player.focus != 0) {
        snap.player_powers.push_back({"Focus", bc.player.focus});
    }
    for (int i = 1; i < static_cast<int>(PlayerStatus::THE_BOMB); ++i) {
        const auto s = static_cast<PlayerStatus>(i);
        if (s == PS::ARTIFACT || s == PS::DEXTERITY || s == PS::STRENGTH || s == PS::FOCUS) {
            continue;
        }
        if (bc.player.hasStatusRuntime(s)) {
            int amt = 1;
            auto it = bc.player.statusMap.find(s);
            if (it != bc.player.statusMap.end()) {
                amt = it->second;
            }
            snap.player_powers.push_back({playerStatusToCommId(s), amt});
        }
    }

    // ポーション
    for (int i = 0; i < bc.potionCapacity; ++i) {
        if (bc.potions[i] == Potion::EMPTY_POTION_SLOT) {
            snap.potion_ids.push_back("Potion Slot");
        } else {
            nlohmann::json j = bc.potions[i];
            snap.potion_ids.push_back(j.is_string() ? j.get<std::string>() : "Potion Slot");
        }
    }

    // カード変換
    auto exportCard = [](const CardInstance &ci) -> SnapshotCard {
        SnapshotCard sc;
        nlohmann::json j = ci.id;
        sc.id = j.is_string() ? j.get<std::string>() : "";
        sc.upgrades = ci.getUpgradeCount();
        sc.cost = ci.cost;
        sc.cost_for_turn = ci.costForTurn;
        sc.free_to_play_once = ci.freeToPlayOnce;
        sc.misc = ci.specialData;
        return sc;
    };

    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        snap.hand.push_back(exportCard(bc.cards.hand[i]));
    }
    for (const auto &ci : bc.cards.drawPile) {
        snap.draw_pile.push_back(exportCard(ci));
    }
    for (const auto &ci : bc.cards.discardPile) {
        snap.discard_pile.push_back(exportCard(ci));
    }
    for (const auto &ci : bc.cards.exhaustPile) {
        snap.exhaust_pile.push_back(exportCard(ci));
    }

    // モンスター
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const Monster &m = bc.monsters.arr[i];
        SnapshotMonster sm;
        sm.id = monsterIdToCommId(m.id);
        sm.cur_hp = m.curHp;
        sm.max_hp = std::max(1, m.maxHp);
        sm.block = m.block;
        sm.alive = m.isAlive();
        sm.half_dead = m.halfDead;
        if (sm.alive && !sm.half_dead) {
            sm.is_attacking = m.isAttacking();
            if (sm.is_attacking) {
                const auto dmgInfo = m.getMoveBaseDamage(bc);
                sm.move_base_damage = dmgInfo.damage;
                sm.move_hits = std::max(1, dmgInfo.attackCount);
                sm.intent = "ATTACK";
            } else {
                const std::string mvName = monsterMoveStrings[static_cast<int>(m.moveHistory[0])];
                if (mvName.find("ESCAPE") != std::string::npos) {
                    sm.intent = "ESCAPE";
                } else if (mvName.find("SPLIT") != std::string::npos) {
                    sm.intent = "UNKNOWN";
                } else if (mvName.find("SLEEP") != std::string::npos) {
                    sm.intent = "SLEEP";
                } else if (mvName.find("STUNNED") != std::string::npos) {
                    sm.intent = "STUN";
                } else if (mvName.find("DEFEND") != std::string::npos ||
                           mvName.find("SMOKE_BOMB") != std::string::npos ||
                           mvName.find("INFLAME") != std::string::npos ||
                           mvName.find("HARDEN") != std::string::npos ||
                           mvName.find("PROTECT") != std::string::npos ||
                           mvName.find("FORTIFY") != std::string::npos ||
                           mvName.find("BELLOW") != std::string::npos ||
                           mvName.find("BLOCK") != std::string::npos ||
                           mvName.find("DEFENSIVE_STANCE") != std::string::npos ||
                           mvName.find("ENCIRCLE") != std::string::npos ||
                           mvName.find("BOOST") != std::string::npos) {
                    sm.intent = "DEFEND_BUFF";
                } else {
                    sm.intent = "BUFF";
                }
            }
        }
        if (m.strength != 0) {
            sm.powers.push_back({"Strength", m.strength});
        }
        // Act 4 矛と盾: 実ゲームでは背後にいる敵へ BackAttack パワーが付く
        if (bc.player.hasStatus<PS::SURROUNDED>() && bc.monsters.monsterCount == 2 &&
            i != bc.player.lastTargetedMonster) {
            sm.powers.push_back({"BackAttack", 1});
        }
        for (int sIdx = static_cast<int>(MS::ARTIFACT); sIdx <= static_cast<int>(MS::STASIS); ++sIdx) {
            const auto ms = static_cast<MonsterStatus>(sIdx);
            if (ms == MS::STRENGTH || ms == MS::MINION_LEADER) {
                continue;
            }
            if (m.hasStatusInternal(ms)) {
                const int amt = isBooleanPower(ms) ? 1 : m.getStatusInternal(ms);
                sm.powers.push_back({monsterStatusToCommId(ms), amt});
            }
        }
        snap.monsters.push_back(std::move(sm));
    }

    return snap;
}

struct ParityIssue {
    std::string category;  // "BUILD", "PLAYER_STATUS", "MONSTER_STATUS", "INTENT_DMG", "ACTION_STEP", "END_TURN", "LETHAL_MISS"
    std::string detail;
};

struct ParityReport {
    bool ok = true;
    int actions_checked = 0;
    std::vector<ParityIssue> issues;
};

// ランダム要素を含むアクションか（1手決定論的比較のノイズ回避用）
inline bool isStochasticCard(CardId cid) {
    switch (cid) {
        case CardId::SWORD_BOOMERANG:
        case CardId::THUNDERCLAP:
        case CardId::HAVOC:
        case CardId::INFERNAL_BLADE:
        case CardId::DISCOVERY:
        case CardId::TRANSMUTATION:
        case CardId::CHRYSALIS:
        case CardId::METAMORPHOSIS:
        case CardId::DISTRACTION:
        case CardId::WHITE_NOISE:
        case CardId::JACK_OF_ALL_TRADES:
        case CardId::FOREIGN_INFLUENCE:
        case CardId::MAYHEM:
        case CardId::TRUE_GRIT: // 未強化はランダム廃棄
            return false; // RNG 同期しているため多くは一致する！ただし完全ランダム系のみ必要なら除外
        default:
            return false;
    }
}

// 1 戦闘ターンのパリティを 4 階層（構造・全合法手・ターン終了・リーサル探索）で検証
inline ParityReport checkBattleSnapshotParity(
    const GameContext &gc,
    const BattleContext &origBc,
    bool checkSearch = false
) {
    ParityReport rep;
    if (origBc.inputState != InputState::PLAYER_NORMAL || origBc.outcome != Outcome::UNDECIDED) {
        return rep;
    }

    const BattleSnapshotInput snap = exportBattleSnapshotFromContext(gc, origBc);
    BattleContext rebuilt;
    std::string errMsg;
    if (!buildBattleContextFromSnapshot(snap, rebuilt, errMsg)) {
        rep.ok = false;
        rep.issues.push_back({"BUILD", "スナップショット復元失敗: " + errMsg});
        return rep;
    }

    // --- 階層 A: 構造・ステータス・実効ダメージ比較 ---
    if (origBc.player.energyPerTurn != rebuilt.player.energyPerTurn) {
        rep.issues.push_back({
            "PLAYER_FIELD",
            "energyPerTurn 不一致: orig=" + std::to_string(origBc.player.energyPerTurn) +
                " rebuilt=" + std::to_string(rebuilt.player.energyPerTurn)
        });
    }
    if (origBc.player.cardDrawPerTurn != rebuilt.player.cardDrawPerTurn) {
        rep.issues.push_back({
            "PLAYER_FIELD",
            "cardDrawPerTurn 不一致: orig=" + std::to_string(origBc.player.cardDrawPerTurn) +
                " rebuilt=" + std::to_string(rebuilt.player.cardDrawPerTurn)
        });
    }
    if (origBc.player.relicBits0 != rebuilt.player.relicBits0 ||
        origBc.player.relicBits1 != rebuilt.player.relicBits1) {
        std::ostringstream oss;
        oss << "relicBits 不一致 (orig=" << origBc.player.relicBits0 << "/" << origBc.player.relicBits1
            << ", rebuilt=" << rebuilt.player.relicBits0 << "/" << rebuilt.player.relicBits1 << ")";
        rep.issues.push_back({"PLAYER_RELIC", oss.str()});
    }

    // PlayerStatus 全項目比較
    for (int i = 1; i < static_cast<int>(PlayerStatus::THE_BOMB); ++i) {
        const auto s = static_cast<PlayerStatus>(i);
        const bool origHas = origBc.player.hasStatusRuntime(s);
        const bool rebHas = rebuilt.player.hasStatusRuntime(s);
        if (origHas != rebHas) {
            rep.issues.push_back({
                "PLAYER_STATUS",
                std::string(playerStatusEnumStrings[i]) + " hasStatus 不一致: orig=" +
                    (origHas ? "true" : "false") + " rebuilt=" + (rebHas ? "true" : "false")
            });
        } else if (origHas) {
            int origVal = 1;
            int rebVal = 1;
            if (s == PS::STRENGTH || s == PS::DEXTERITY || s == PS::ARTIFACT || s == PS::FOCUS) {
                origVal = origBc.player.getStatusRuntime(s);
                rebVal = rebuilt.player.getStatusRuntime(s);
            } else {
                auto itO = origBc.player.statusMap.find(s);
                auto itR = rebuilt.player.statusMap.find(s);
                origVal = (itO != origBc.player.statusMap.end()) ? itO->second : 1;
                rebVal = (itR != rebuilt.player.statusMap.end()) ? itR->second : 1;
            }
            if (origVal != rebVal) {
                rep.issues.push_back({
                    "PLAYER_STATUS",
                    std::string(playerStatusEnumStrings[i]) + " 値不一致: orig=" +
                        std::to_string(origVal) + " rebuilt=" + std::to_string(rebVal)
                });
            }
        }
    }

    // Monster 全項目比較
    for (int mi = 0; mi < origBc.monsters.monsterCount; ++mi) {
        const Monster &om = origBc.monsters.arr[mi];
        const Monster &rm = rebuilt.monsters.arr[mi];
        if (!om.isAlive() && !rm.isAlive()) {
            continue;
        }
        const std::string mTag = std::string(monsterIdStrings[static_cast<int>(om.id)]) + "[" + std::to_string(mi) + "]";
        if (om.id != rm.id) {
            rep.issues.push_back({"MONSTER_FIELD", mTag + " ID不一致"});
            continue;
        }
        for (int sIdx = static_cast<int>(MS::ARTIFACT); sIdx <= static_cast<int>(MS::STASIS); ++sIdx) {
            const auto ms = static_cast<MonsterStatus>(sIdx);
            if (ms == MS::MINION_LEADER || ms == MS::STASIS) continue;
            const bool origHas = om.hasStatusInternal(ms);
            const bool rebHas = rm.hasStatusInternal(ms);
            if (origHas != rebHas) {
                rep.issues.push_back({
                    "MONSTER_STATUS",
                    mTag + " " + enemyStatusStrings[sIdx] + " hasStatus 不一致: orig=" +
                        (origHas ? "true" : "false") + " rebuilt=" + (rebHas ? "true" : "false")
                });
            } else if (origHas && !isBooleanPower(ms)) {
                const int ov = om.getStatusInternal(ms);
                const int rv = rm.getStatusInternal(ms);
                if (ov != rv) {
                    rep.issues.push_back({
                        "MONSTER_STATUS",
                        mTag + " " + enemyStatusStrings[sIdx] + " 値不一致: orig=" +
                            std::to_string(ov) + " rebuilt=" + std::to_string(rv)
                    });
                }
            }
        }

        // 意図ダメージ・実効被ダメージ比較
        if (om.isAlive() && !om.halfDead) {
            const bool oAtk = om.isAttacking();
            const bool rAtk = rm.isAttacking();
            if (oAtk != rAtk) {
                rep.issues.push_back({
                    "INTENT_DMG",
                    mTag + " isAttacking 不一致: orig=" + std::to_string(oAtk) +
                        " rebuilt=" + std::to_string(rAtk) +
                        " origMove=" + monsterMoveStrings[static_cast<int>(om.moveHistory[0])] +
                        " rebMove=" + monsterMoveStrings[static_cast<int>(rm.moveHistory[0])]
                });
            } else if (oAtk) {
                const auto oInfo = om.getMoveBaseDamage(origBc);
                const auto rInfo = rm.getMoveBaseDamage(rebuilt);
                const int oEff = om.calculateDamageToPlayer(origBc, oInfo.damage);
                const int rEff = rm.calculateDamageToPlayer(rebuilt, rInfo.damage);
                if (oInfo.damage != rInfo.damage || oInfo.attackCount != rInfo.attackCount || oEff != rEff) {
                    std::ostringstream oss;
                    oss << mTag << " 攻撃ダメージ不一致: orig=" << oInfo.damage << "x" << oInfo.attackCount
                        << "(eff=" << oEff << ") vs rebuilt=" << rInfo.damage << "x" << rInfo.attackCount
                        << "(eff=" << rEff << ") origMove=" << monsterMoveStrings[static_cast<int>(om.moveHistory[0])]
                        << " rebMove=" << monsterMoveStrings[static_cast<int>(rm.moveHistory[0])];
                    rep.issues.push_back({"INTENT_DMG", oss.str()});
                }
            }
        }
    }

    // --- 階層 B & C: 全合法手 1 手実行パリティ（RNG・山札順を揃えて決定論的に比較） ---
    BattleContext syncedRebuilt = rebuilt;
    syncedRebuilt.aiRng = origBc.aiRng;
    syncedRebuilt.cardRandomRng = origBc.cardRandomRng;
    syncedRebuilt.miscRng = origBc.miscRng;
    syncedRebuilt.monsterHpRng = origBc.monsterHpRng;
    syncedRebuilt.potionRng = origBc.potionRng;
    syncedRebuilt.shuffleRng = origBc.shuffleRng;

    const auto origActions = enumerateBattleActions(origBc);
    const auto rebActions = enumerateBattleActions(syncedRebuilt);
    if (origActions.size() != rebActions.size()) {
        rep.issues.push_back({
            "LEGAL_ACTIONS",
            "合法手数不一致: orig=" + std::to_string(origActions.size()) +
                " rebuilt=" + std::to_string(rebActions.size())
        });
    }

    const int maxCheck = std::min(static_cast<int>(origActions.size()), 24);
    for (int ai = 0; ai < maxCheck; ++ai) {
        const auto &act = origActions[ai];
        // ポーションや特殊カードでビット一致する手を rebuilt 側から探す
        bool foundInRebuilt = false;
        for (const auto &ra : rebActions) {
            if (ra.bits == act.bits) {
                foundInRebuilt = true;
                break;
            }
        }
        if (!foundInRebuilt) {
            rep.issues.push_back({
                "LEGAL_ACTIONS",
                "元にある合法手が復元側に存在しない: " + describeBattleAction(origBc, act)
            });
            continue;
        }

        // ポーションでランダムカード生成系はスキップ
        const auto actType = act.getActionType();
        if (actType == search::ActionType::POTION) {
            const int slot = act.getSourceIdx();
            const Potion pot = origBc.potions[slot];
            if (pot == Potion::ATTACK_POTION || pot == Potion::SKILL_POTION ||
                pot == Potion::POWER_POTION || pot == Potion::COLORLESS_POTION ||
                pot == Potion::ENTROPIC_BREW || pot == Potion::GAMBLERS_BREW ||
                pot == Potion::LIQUID_MEMORIES || pot == Potion::SMOKE_BOMB) {
                continue;
            }
        }

        BattleContext simOrig = origBc;
        BattleContext simReb = syncedRebuilt;
        ++rep.actions_checked;

        try {
            act.execute(simOrig);
            act.execute(simReb);
        } catch (const std::exception &ex) {
            rep.issues.push_back({
                "ACTION_CRASH",
                "アクション実行例外 (" + describeBattleAction(origBc, act) + "): " + ex.what()
            });
            continue;
        }

        const std::string cat = (actType == search::ActionType::END_TURN) ? "END_TURN" : "ACTION_STEP";
        const std::string actLabel = describeBattleAction(origBc, act);

        // 結果比較（HP / Block / Energy / Outcome / 各モンスター HP・Block）
        bool mismatch = false;
        std::ostringstream diff;
        if (simOrig.outcome != simReb.outcome) {
            mismatch = true;
            diff << "outcome(" << battleOutcomeStrings[static_cast<int>(simOrig.outcome)]
                 << "!=" << battleOutcomeStrings[static_cast<int>(simReb.outcome)] << ") ";
        }
        if (simOrig.player.curHp != simReb.player.curHp) {
            mismatch = true;
            diff << "pHP(" << simOrig.player.curHp << "!=" << simReb.player.curHp << ") ";
        }
        if (simOrig.player.block != simReb.player.block) {
            mismatch = true;
            diff << "pBlk(" << simOrig.player.block << "!=" << simReb.player.block << ") ";
        }
        if (actType != search::ActionType::END_TURN && simOrig.player.energy != simReb.player.energy) {
            mismatch = true;
            diff << "pEn(" << simOrig.player.energy << "!=" << simReb.player.energy << ") ";
        }

        for (int mi = 0; mi < simOrig.monsters.monsterCount; ++mi) {
            const auto &om = simOrig.monsters.arr[mi];
            const auto &rm = simReb.monsters.arr[mi];
            if (om.curHp != rm.curHp || om.block != rm.block || om.isAlive() != rm.isAlive()) {
                mismatch = true;
                diff << "m" << mi << "(" << monsterIdStrings[static_cast<int>(om.id)]
                     << " HP:" << om.curHp << "!=" << rm.curHp
                     << " Blk:" << om.block << "!=" << rm.block << ") ";
            }
        }

        if (mismatch) {
            rep.issues.push_back({cat, actLabel + " -> " + diff.str()});
        }
    }

    // --- 階層 D: 探索リーサル判定パリティ（オプション） ---
    if (checkSearch) {
        CombatSearchConfig cfg;
        cfg.determinizations = 4;
        cfg.lookahead_turns = 1;
        cfg.intra_turn_beam = 12;
        cfg.inter_turn_beam = 3;
        cfg.max_actions_per_turn = 10;
        cfg.is_elite = snap.is_elite;
        cfg.is_boss = snap.is_boss;
        cfg.is_heart = snap.is_heart;
        cfg.rng_seed = 777;

        try {
            const auto rOrig = searchBattleDeterminized(origBc, cfg);
            const auto rReb = searchBattleDeterminized(rebuilt, cfg);
            if (!rOrig.candidates.empty() && !rReb.candidates.empty()) {
                const auto &bo = rOrig.candidates[0];
                const auto &br = rReb.candidates[0];
                if (bo.lethal_rate >= 0.99 && br.lethal_rate < 0.5) {
                    std::ostringstream oss;
                    oss << "リーサル見落とし! orig=" << bo.label << "(lethal=" << bo.lethal_rate
                        << ") vs rebuilt=" << br.label << "(lethal=" << br.lethal_rate << ")";
                    rep.issues.push_back({"LETHAL_MISS", oss.str()});
                }
            }
        } catch (const std::exception &ex) {
            std::ostringstream oss;
            oss << "探索クラッシュ: " << ex.what() << " playerPowers=[";
            for (const auto &pw : snap.player_powers) {
                oss << pw.id << ":" << pw.amount << ",";
            }
            oss << "]";
            rep.issues.push_back({"SEARCH_CRASH", oss.str()});
        }
    }

    rep.ok = rep.issues.empty();
    return rep;
}

}  // namespace spire
