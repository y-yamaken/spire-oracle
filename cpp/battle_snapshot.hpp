// 実ゲーム（CommunicationMod JSON）の戦闘スナップショットから sts::BattleContext を復元し、
// C++ 不完全情報先読み探索（searchBattleDeterminized）を直接実行するためのビルダー。

#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "combat/BattleContext.h"
#include "combat/CardInstance.h"
#include "constants/Cards.h"
#include "constants/CharacterClasses.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterMoves.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/PlayerStatusEffects.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/SaveFileMappings.h"

#include "combat_search.hpp"

namespace spire {

using namespace sts;

struct SnapshotCard {
    std::string id;
    int upgrades = 0;
    int cost = 1;
    int cost_for_turn = 1;
    bool free_to_play_once = false;
    int misc = 0;
};

struct SnapshotPower {
    std::string id;
    int amount = 0;
};

struct SnapshotMonster {
    std::string id;
    int cur_hp = 0;
    int max_hp = 1;
    int block = 0;
    bool alive = true;
    bool half_dead = false;
    bool is_attacking = false;
    int move_base_damage = 0;
    int move_hits = 1;
    std::vector<SnapshotPower> powers;
};

struct BattleSnapshotInput {
    int ascension = 0;
    int floor_num = 1;
    int turn = 1;
    bool is_elite = false;
    bool is_boss = false;
    bool is_heart = false;

    int cur_hp = 80;
    int max_hp = 80;
    int gold = 99;
    int energy = 3;
    int energy_per_turn = 3;
    int block = 0;

    std::vector<SnapshotPower> player_powers;
    std::vector<std::string> relic_ids;
    std::vector<std::string> potion_ids; // 空スロット含む全スロット配列

    std::vector<SnapshotCard> hand;
    std::vector<SnapshotCard> draw_pile;
    std::vector<SnapshotCard> discard_pile;
    std::vector<SnapshotCard> exhaust_pile;

    std::vector<SnapshotMonster> monsters;
};

// Slay the Spire 公式カード ID 文字列 → sts::CardId
inline CardId resolveCardId(const std::string &rawId) {
    if (rawId.empty()) {
        return CardId::INVALID;
    }
    try {
        nlohmann::json j = rawId;
        CardId cid = j.get<CardId>();
        if (cid != CardId::INVALID) {
            return cid;
        }
    } catch (...) {
    }
    // 末尾 '+' 除去リトライ
    if (!rawId.empty() && rawId.back() == '+') {
        try {
            nlohmann::json j = rawId.substr(0, rawId.size() - 1);
            CardId cid = j.get<CardId>();
            if (cid != CardId::INVALID) {
                return cid;
            }
        } catch (...) {
        }
    }
    return CardId::INVALID;
}

// Slay the Spire 公式レリック ID 文字列 → sts::RelicId
inline RelicId resolveRelicId(const std::string &rawId) {
    if (rawId.empty()) {
        return RelicId::INVALID;
    }
    try {
        nlohmann::json j = rawId;
        return j.get<RelicId>();
    } catch (...) {
        return RelicId::INVALID;
    }
}

// Slay the Spire 公式ポーション ID 文字列 → sts::Potion
inline Potion resolvePotionId(const std::string &rawId) {
    if (rawId.empty() || rawId == "Potion Slot") {
        return Potion::EMPTY_POTION_SLOT;
    }
    try {
        nlohmann::json j = rawId;
        Potion p = j.get<Potion>();
        if (p != Potion::INVALID) {
            return p;
        }
    } catch (...) {
    }
    // よくある別名フォールバック
    static const std::unordered_map<std::string, Potion> extra = {
        {"SteroidPotion", Potion::FLEX_POTION},
        {"SpeedPotion", Potion::SPEED_POTION},
        {"HeartOfIron", Potion::HEART_OF_IRON},
        {"Elixir", Potion::ELIXIR_POTION},
        {"BloodPotion", Potion::BLOOD_POTION},
        {"Block Potion", Potion::BLOCK_POTION},
        {"Fire Potion", Potion::FIRE_POTION},
        {"Explosive Potion", Potion::EXPLOSIVE_POTION},
        {"Weak Potion", Potion::WEAK_POTION},
        {"FearPotion", Potion::FEAR_POTION},
        {"Energy Potion", Potion::ENERGY_POTION},
        {"Strength Potion", Potion::STRENGTH_POTION},
        {"Dexterity Potion", Potion::DEXTERITY_POTION},
        {"Swift Potion", Potion::SWIFT_POTION},
        {"AttackPotion", Potion::ATTACK_POTION},
        {"SkillPotion", Potion::SKILL_POTION},
        {"PowerPotion", Potion::POWER_POTION},
        {"ColorlessPotion", Potion::COLORLESS_POTION},
        {"FairyPotion", Potion::FAIRY_POTION},
        {"Ancient Potion", Potion::ANCIENT_POTION},
        {"Regen Potion", Potion::REGEN_POTION},
        {"Fruit Juice", Potion::FRUIT_JUICE},
        {"GamblersBrew", Potion::GAMBLERS_BREW},
        {"LiquidBronze", Potion::LIQUID_BRONZE},
        {"LiquidMemories", Potion::LIQUID_MEMORIES},
        {"DuplicationPotion", Potion::DUPLICATION_POTION},
        {"DistilledChaos", Potion::DISTILLED_CHAOS},
        {"EssenceOfSteel", Potion::ESSENCE_OF_STEEL},
        {"CultistPotion", Potion::CULTIST_POTION},
        {"BlessingOfTheForge", Potion::BLESSING_OF_THE_FORGE},
        {"SneckoOil", Potion::SNECKO_OIL},
        {"SmokeBomb", Potion::SMOKE_BOMB},
        {"EntropicBrew", Potion::ENTROPIC_BREW},
    };
    auto it = extra.find(rawId);
    return it != extra.end() ? it->second : Potion::EMPTY_POTION_SLOT;
}

// Slay the Spire 公式モンスター ID（Java クラス ID）→ sts::MonsterId
inline MonsterId resolveMonsterId(const std::string &rawId) {
    static const std::unordered_map<std::string, MonsterId> kMap = {
        {"AcidSlime_L", MonsterId::ACID_SLIME_L},
        {"AcidSlime_M", MonsterId::ACID_SLIME_M},
        {"AcidSlime_S", MonsterId::ACID_SLIME_S},
        {"AwakenedOne", MonsterId::AWAKENED_ONE},
        {"BanditBear", MonsterId::BEAR},
        {"Bear", MonsterId::BEAR},
        {"SlaverBlue", MonsterId::BLUE_SLAVER},
        {"BookOfStabbing", MonsterId::BOOK_OF_STABBING},
        {"BronzeAutomaton", MonsterId::BRONZE_AUTOMATON},
        {"BronzeOrb", MonsterId::BRONZE_ORB},
        {"Byrd", MonsterId::BYRD},
        {"Centurion", MonsterId::CENTURION},
        {"Chosen", MonsterId::CHOSEN},
        {"CorruptHeart", MonsterId::CORRUPT_HEART},
        {"Cultist", MonsterId::CULTIST},
        {"Dagger", MonsterId::DAGGER},
        {"Darkling", MonsterId::DARKLING},
        {"Deca", MonsterId::DECA},
        {"Donu", MonsterId::DONU},
        {"Exploder", MonsterId::EXPLODER},
        {"GremlinFat", MonsterId::FAT_GREMLIN},
        {"FungiBeast", MonsterId::FUNGI_BEAST},
        {"GiantHead", MonsterId::GIANT_HEAD},
        {"FuzzyLouseDefensive", MonsterId::GREEN_LOUSE},
        {"GremlinLeader", MonsterId::GREMLIN_LEADER},
        {"GremlinNob", MonsterId::GREMLIN_NOB},
        {"GremlinWizard", MonsterId::GREMLIN_WIZARD},
        {"Hexaghost", MonsterId::HEXAGHOST},
        {"JawWorm", MonsterId::JAW_WORM},
        {"Lagavulin", MonsterId::LAGAVULIN},
        {"Looter", MonsterId::LOOTER},
        {"GremlinWarrior", MonsterId::MAD_GREMLIN},
        {"Mugger", MonsterId::MUGGER},
        {"Healer", MonsterId::MYSTIC},
        {"Nemesis", MonsterId::NEMESIS},
        {"Orb Walker", MonsterId::ORB_WALKER},
        {"OrbWalker", MonsterId::ORB_WALKER},
        {"BanditChild", MonsterId::POINTY},
        {"Pointy", MonsterId::POINTY},
        {"FuzzyLouseNormal", MonsterId::RED_LOUSE},
        {"SlaverRed", MonsterId::RED_SLAVER},
        {"Reptomancer", MonsterId::REPTOMANCER},
        {"Repulsor", MonsterId::REPULSOR},
        {"BanditLeader", MonsterId::ROMEO},
        {"Romeo", MonsterId::ROMEO},
        {"Sentry", MonsterId::SENTRY},
        {"Shelled Parasite", MonsterId::SHELLED_PARASITE},
        {"ShelledParasite", MonsterId::SHELLED_PARASITE},
        {"GremlinTsundere", MonsterId::SHIELD_GREMLIN},
        {"SlimeBoss", MonsterId::SLIME_BOSS},
        {"SnakePlant", MonsterId::SNAKE_PLANT},
        {"GremlinThief", MonsterId::SNEAKY_GREMLIN},
        {"Snecko", MonsterId::SNECKO},
        {"SphericGuardian", MonsterId::SPHERIC_GUARDIAN},
        {"Spiker", MonsterId::SPIKER},
        {"SpikeSlime_L", MonsterId::SPIKE_SLIME_L},
        {"SpikeSlime_M", MonsterId::SPIKE_SLIME_M},
        {"SpikeSlime_S", MonsterId::SPIKE_SLIME_S},
        {"Serpent", MonsterId::SPIRE_GROWTH},
        {"SpireGrowth", MonsterId::SPIRE_GROWTH},
        {"SpireShield", MonsterId::SPIRE_SHIELD},
        {"SpireSpear", MonsterId::SPIRE_SPEAR},
        {"SlaverBoss", MonsterId::TASKMASTER},
        {"Taskmaster", MonsterId::TASKMASTER},
        {"Champ", MonsterId::THE_CHAMP},
        {"TheCollector", MonsterId::THE_COLLECTOR},
        {"TheGuardian", MonsterId::THE_GUARDIAN},
        {"Maw", MonsterId::THE_MAW},
        {"TimeEater", MonsterId::TIME_EATER},
        {"TorchHead", MonsterId::TORCH_HEAD},
        {"Transient", MonsterId::TRANSIENT},
        {"WrithingMass", MonsterId::WRITHING_MASS},
    };
    auto it = kMap.find(rawId);
    if (it != kMap.end()) {
        return it->second;
    }
    return MonsterId::INVALID;
}

// プレイヤーのパワー（バフ・デバフ）を BattleContext::player に復元
inline void applyPlayerPower(Player &p, const std::string &pid, int amt) {
    if (pid == "Strength") {
        p.strength = amt;
    } else if (pid == "Dexterity") {
        p.dexterity = amt;
    } else if (pid == "Artifact" && amt > 0) {
        p.setHasStatus<PlayerStatus::ARTIFACT>(true);
        p.artifact = amt;
    } else if (pid == "Focus") {
        p.focus = amt;
    } else if (pid == "Vulnerable" && amt > 0) {
        p.setHasStatus<PlayerStatus::VULNERABLE>(true);
        p.setStatusValueNoChecks<PlayerStatus::VULNERABLE>(amt);
    } else if ((pid == "Weakened" || pid == "Weak") && amt > 0) {
        p.setHasStatus<PlayerStatus::WEAK>(true);
        p.setStatusValueNoChecks<PlayerStatus::WEAK>(amt);
    } else if (pid == "Frail" && amt > 0) {
        p.setHasStatus<PlayerStatus::FRAIL>(true);
        p.setStatusValueNoChecks<PlayerStatus::FRAIL>(amt);
    } else if (pid == "Metallicize" && amt > 0) {
        p.setHasStatus<PlayerStatus::METALLICIZE>(true);
        p.setStatusValueNoChecks<PlayerStatus::METALLICIZE>(amt);
    } else if (pid == "Plated Armor" && amt > 0) {
        p.setHasStatus<PlayerStatus::PLATED_ARMOR>(true);
        p.setStatusValueNoChecks<PlayerStatus::PLATED_ARMOR>(amt);
    } else if (pid == "Demon Form" && amt > 0) {
        p.setHasStatus<PlayerStatus::DEMON_FORM>(true);
        p.setStatusValueNoChecks<PlayerStatus::DEMON_FORM>(amt);
    } else if (pid == "Barricade") {
        p.setHasStatus<PlayerStatus::BARRICADE>(true);
    } else if (pid == "Corruption") {
        p.setHasStatus<PlayerStatus::CORRUPTION>(true);
    } else if (pid == "Feel No Pain" && amt > 0) {
        p.setHasStatus<PlayerStatus::FEEL_NO_PAIN>(true);
        p.setStatusValueNoChecks<PlayerStatus::FEEL_NO_PAIN>(amt);
    } else if (pid == "Dark Embrace" && amt > 0) {
        p.setHasStatus<PlayerStatus::DARK_EMBRACE>(true);
        p.setStatusValueNoChecks<PlayerStatus::DARK_EMBRACE>(amt);
    } else if (pid == "Evolve" && amt > 0) {
        p.setHasStatus<PlayerStatus::EVOLVE>(true);
        p.setStatusValueNoChecks<PlayerStatus::EVOLVE>(amt);
    } else if (pid == "Fire Breathing" && amt > 0) {
        p.setHasStatus<PlayerStatus::FIRE_BREATHING>(true);
        p.setStatusValueNoChecks<PlayerStatus::FIRE_BREATHING>(amt);
    } else if (pid == "Juggernaut" && amt > 0) {
        p.setHasStatus<PlayerStatus::JUGGERNAUT>(true);
        p.setStatusValueNoChecks<PlayerStatus::JUGGERNAUT>(amt);
    } else if (pid == "Brutality" && amt > 0) {
        p.setHasStatus<PlayerStatus::BRUTALITY>(true);
        p.setStatusValueNoChecks<PlayerStatus::BRUTALITY>(amt);
    } else if (pid == "Combust" && amt > 0) {
        p.setHasStatus<PlayerStatus::COMBUST>(true);
        p.setStatusValueNoChecks<PlayerStatus::COMBUST>(amt);
        p.combustHpLoss = 1;
    } else if (pid == "Rupture" && amt > 0) {
        p.setHasStatus<PlayerStatus::RUPTURE>(true);
        p.setStatusValueNoChecks<PlayerStatus::RUPTURE>(amt);
    } else if (pid == "Flame Barrier" && amt > 0) {
        p.setHasStatus<PlayerStatus::FLAME_BARRIER>(true);
        p.setStatusValueNoChecks<PlayerStatus::FLAME_BARRIER>(amt);
    } else if (pid == "Double Tap" && amt > 0) {
        p.setHasStatus<PlayerStatus::DOUBLE_TAP>(true);
        p.setStatusValueNoChecks<PlayerStatus::DOUBLE_TAP>(amt);
    } else if (pid == "Rage" && amt > 0) {
        p.setHasStatus<PlayerStatus::RAGE>(true);
        p.setStatusValueNoChecks<PlayerStatus::RAGE>(amt);
    } else if (pid == "Flex" && amt > 0) {
        p.setHasStatus<PlayerStatus::LOSE_STRENGTH>(true);
        p.setStatusValueNoChecks<PlayerStatus::LOSE_STRENGTH>(amt);
    } else if (pid == "DexLoss" && amt > 0) {
        p.setHasStatus<PlayerStatus::LOSE_DEXTERITY>(true);
        p.setStatusValueNoChecks<PlayerStatus::LOSE_DEXTERITY>(amt);
    } else if (pid == "No Draw") {
        p.setHasStatus<PlayerStatus::NO_DRAW>(true);
    } else if (pid == "NoBlockPower") {
        p.setHasStatus<PlayerStatus::NO_BLOCK>(true);
    } else if (pid == "Buffer" && amt > 0) {
        p.setHasStatus<PlayerStatus::BUFFER>(true);
        p.setStatusValueNoChecks<PlayerStatus::BUFFER>(amt);
    } else if ((pid == "IntangiblePlayer" || pid == "Intangible") && amt > 0) {
        p.setHasStatus<PlayerStatus::INTANGIBLE>(true);
        p.setStatusValueNoChecks<PlayerStatus::INTANGIBLE>(amt);
    } else if (pid == "Thorns" && amt > 0) {
        p.setHasStatus<PlayerStatus::THORNS>(true);
        p.setStatusValueNoChecks<PlayerStatus::THORNS>(amt);
    } else if (pid == "Regeneration" && amt > 0) {
        p.setHasStatus<PlayerStatus::REGEN>(true);
        p.setStatusValueNoChecks<PlayerStatus::REGEN>(amt);
    } else if (pid == "Energized" && amt > 0) {
        p.setHasStatus<PlayerStatus::ENERGIZED>(true);
        p.setStatusValueNoChecks<PlayerStatus::ENERGIZED>(amt);
    } else if (pid == "Next Turn Block" && amt > 0) {
        p.setHasStatus<PlayerStatus::NEXT_TURN_BLOCK>(true);
        p.setStatusValueNoChecks<PlayerStatus::NEXT_TURN_BLOCK>(amt);
    } else if (pid == "Entangled") {
        p.setHasStatus<PlayerStatus::ENTANGLED>(true);
    }
}

// モンスターのパワーを復元（STRENGTH 以外は必ず statusBits も立てる）
inline void applyMonsterPower(Monster &m, const std::string &pid, int amt) {
    if (pid == "Strength") {
        m.strength = amt;
    } else if (pid == "Vulnerable" && amt > 0) {
        m.setHasStatus<MonsterStatus::VULNERABLE>(true);
        m.vulnerable = amt;
    } else if ((pid == "Weakened" || pid == "Weak") && amt > 0) {
        m.setHasStatus<MonsterStatus::WEAK>(true);
        m.weak = amt;
    } else if (pid == "Artifact" && amt > 0) {
        m.setHasStatus<MonsterStatus::ARTIFACT>(true);
        m.artifact = static_cast<std::int8_t>(amt);
    } else if (pid == "Metallicize" && amt > 0) {
        m.setHasStatus<MonsterStatus::METALLICIZE>(true);
        m.metallicize = static_cast<std::int8_t>(amt);
    } else if (pid == "Plated Armor" && amt > 0) {
        m.setHasStatus<MonsterStatus::PLATED_ARMOR>(true);
        m.platedArmor = static_cast<std::int8_t>(amt);
    } else if (pid == "Poison" && amt > 0) {
        m.setHasStatus<MonsterStatus::POISON>(true);
        m.poison = static_cast<std::int8_t>(amt);
    } else if (pid == "Anger" || pid == "Enrage") {
        m.setHasStatus<MonsterStatus::ENRAGE>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Ritual") {
        m.setHasStatus<MonsterStatus::RITUAL>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Thorns") {
        m.setHasStatus<MonsterStatus::THORNS>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Curl Up") {
        m.setHasStatus<MonsterStatus::CURL_UP>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Mode Shift") {
        m.setHasStatus<MonsterStatus::MODE_SHIFT>(true);
        m.uniquePower0 = amt;
        m.miscInfo = amt;
    } else if (pid == "Spore Cloud") {
        m.setHasStatus<MonsterStatus::SPORE_CLOUD>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Barricade") {
        m.setHasStatus<MonsterStatus::BARRICADE>(true);
    } else if (pid == "Malleable") {
        m.setHasStatus<MonsterStatus::MALLEABLE>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Sharp Hide") {
        m.setHasStatus<MonsterStatus::SHARP_HIDE>(true);
        m.uniquePower0 = amt;
    } else if (pid == "BeatOfDeath") {
        m.setHasStatus<MonsterStatus::BEAT_OF_DEATH>(true);
        m.uniquePower0 = amt;
    } else if (pid == "Invincible") {
        m.setHasStatus<MonsterStatus::INVINCIBLE>(true);
        m.uniquePower1 = static_cast<std::int16_t>(amt);
    } else if (pid == "Minion") {
        m.setHasStatus<MonsterStatus::MINION>(true);
    } else if (pid == "Flight") {
        m.setHasStatus<MonsterStatus::FLIGHT>(true);
        m.uniquePower0 = amt;
    }
}

// モンスターの今ターン意図（is_attacking / base_damage / hits）に最も一致する MonsterMoveId を特定する
inline MonsterMoveId matchMonsterMove(
    const BattleContext &bc,
    Monster &m,
    bool isAttacking,
    int targetBaseDamage,
    int targetHits
) {
    // 敵ごとの miscInfo 補正（Louse の噛みつき基礎値、Book of Stabbing の連続回数、Hexaghost Divider）
    if ((m.id == MonsterId::RED_LOUSE || m.id == MonsterId::GREEN_LOUSE) && isAttacking && targetBaseDamage > 0) {
        m.miscInfo = targetBaseDamage;
    } else if (m.id == MonsterId::BOOK_OF_STABBING && isAttacking && targetHits > 1) {
        m.miscInfo = targetHits;
    } else if (m.id == MonsterId::HEXAGHOST && isAttacking && targetHits == 6 && targetBaseDamage > 0) {
        m.miscInfo = targetBaseDamage;
    }

    const std::string prefix = std::string(monsterIdStrings[static_cast<int>(m.id)]) + "_";
    constexpr int kMoveCount = static_cast<int>(MonsterMoveId::WRITHING_MASS_STRONG_STRIKE) + 1;

    MonsterMoveId bestMove = MonsterMoveId::INVALID;
    int bestPenalty = 1'000'000;

    for (int mv = 2; mv < kMoveCount; ++mv) {
        const char *mName = monsterMoveStrings[mv];
        if (std::string(mName).rfind(prefix, 0) != 0) {
            continue;
        }
        const auto moveId = static_cast<MonsterMoveId>(mv);
        Monster probe = m;
        probe.moveHistory[0] = moveId;
        const bool probeAtk = probe.isAttacking();

        int penalty = 0;
        if (probeAtk != isAttacking) {
            penalty += 10000;
        }
        if (isAttacking && probeAtk) {
            const auto dmgInfo = probe.getMoveBaseDamage(bc);
            penalty += std::abs(dmgInfo.damage - targetBaseDamage) * 10;
            penalty += std::abs(dmgInfo.attackCount - std::max(1, targetHits)) * 25;
        }
        if (penalty < bestPenalty) {
            bestPenalty = penalty;
            bestMove = moveId;
        }
    }

    return bestMove;
}

// SnapshotCard → CardInstance
inline CardInstance buildCardInstance(const SnapshotCard &sc, int uniqueId) {
    const CardId cid = resolveCardId(sc.id);
    if (cid == CardId::INVALID) {
        return CardInstance(CardId::INVALID, false);
    }
    CardInstance ci(cid, sc.upgrades > 0);
    if (sc.upgrades > 1 && cid == CardId::SEARING_BLOW) {
        for (int u = 1; u < sc.upgrades; ++u) {
            ci.upgrade();
        }
    }
    ci.uniqueId = static_cast<std::int16_t>(uniqueId);
    ci.cost = static_cast<std::int8_t>(sc.cost);
    ci.costForTurn = static_cast<std::int8_t>(sc.cost_for_turn);
    ci.freeToPlayOnce = sc.free_to_play_once;
    ci.specialData = static_cast<std::int16_t>(sc.misc);
    return ci;
}

// スナップショットから BattleContext を復元する。未対応の敵・カードがある場合は false を返す。
inline bool buildBattleContextFromSnapshot(
    const BattleSnapshotInput &snap,
    BattleContext &bc,
    std::string &errorOut
) {
    bc = BattleContext();
    bc.seed = 12345;
    bc.floorNum = snap.floor_num;
    bc.ascension = snap.ascension;
    bc.turn = std::max(0, snap.turn - 1); // sts_lightspeed は 0-indexed turn
    bc.outcome = Outcome::UNDECIDED;
    bc.inputState = InputState::PLAYER_NORMAL;
    bc.isBattleOver = false;
    bc.turnHasEnded = false;
    bc.endTurnQueued = false;
    bc.skipMonsterTurn = false;
    bc.monsterTurnIdx = 6;

    bc.aiRng = sts::Random(101);
    bc.cardRandomRng = sts::Random(202);
    bc.miscRng = sts::Random(303);
    bc.monsterHpRng = sts::Random(404);
    bc.potionRng = sts::Random(505);
    bc.shuffleRng = sts::Random(606);

    // プレイヤー基礎状態
    bc.player.cc = CharacterClass::IRONCLAD;
    bc.player.curHp = snap.cur_hp;
    bc.player.maxHp = std::max(1, snap.max_hp);
    bc.player.gold = static_cast<std::int16_t>(std::min(snap.gold, 30000));
    bc.player.energy = snap.energy;
    bc.player.energyPerTurn = static_cast<std::int8_t>(std::max(1, snap.energy_per_turn));
    bc.player.cardDrawPerTurn = 5;
    bc.player.block = snap.block;

    // レリック設定
    bc.player.relicBits0 = 0;
    bc.player.relicBits1 = 0;
    for (const auto &ridStr : snap.relic_ids) {
        const RelicId r = resolveRelicId(ridStr);
        if (r == RelicId::INVALID) {
            continue;
        }
        const int ri = static_cast<int>(r);
        if (ri >= 0 && ri < 64) {
            bc.player.relicBits0 |= (1ULL << ri);
        } else if (ri >= 64 && ri < 128) {
            bc.player.relicBits1 |= (1ULL << (ri - 64));
        }
        if (r == RelicId::SNECKO_EYE) {
            bc.player.cardDrawPerTurn += 2;
        }
    }

    // プレイヤーのパワー復元
    for (const auto &pw : snap.player_powers) {
        applyPlayerPower(bc.player, pw.id, pw.amount);
    }

    // ポーション（スロット番号を完全一致させる）
    bc.potionCapacity = std::min(5, std::max(1, static_cast<int>(snap.potion_ids.size())));
    bc.potionCount = 0;
    for (int i = 0; i < 5; ++i) {
        bc.potions[i] = Potion::EMPTY_POTION_SLOT;
    }
    for (int i = 0; i < bc.potionCapacity && i < static_cast<int>(snap.potion_ids.size()); ++i) {
        const Potion p = resolvePotionId(snap.potion_ids[i]);
        bc.potions[i] = p;
        if (p != Potion::EMPTY_POTION_SLOT) {
            ++bc.potionCount;
        }
    }

    // モンスター復元（実ゲームのインデックス順を完全維持）
    if (snap.monsters.empty() || snap.monsters.size() > 5) {
        errorOut = "モンスター数が範囲外です";
        return false;
    }
    bc.monsters.monsterCount = static_cast<int>(snap.monsters.size());
    bc.monsters.monstersAlive = 0;

    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &sm = snap.monsters[i];
        Monster &m = bc.monsters.arr[i];
        m = Monster();
        m.idx = i;

        const MonsterId mid = resolveMonsterId(sm.id);
        if (mid == MonsterId::INVALID) {
            if (!sm.alive) {
                // 既に死んでいる敵ならダミーでスロット維持
                m.id = MonsterId::CULTIST;
                m.curHp = 0;
                m.maxHp = std::max(1, sm.max_hp);
                continue;
            }
            errorOut = "未対応のモンスターID: " + sm.id;
            return false;
        }

        m.id = mid;
        m.curHp = sm.alive ? std::max(1, sm.cur_hp) : 0;
        m.maxHp = std::max(1, sm.max_hp);
        m.block = sm.block;
        m.halfDead = sm.half_dead;

        for (const auto &pw : sm.powers) {
            applyMonsterPower(m, pw.id, pw.amount);
        }

        if (sm.alive && !sm.half_dead) {
            ++bc.monsters.monstersAlive;
            const MonsterMoveId mv = matchMonsterMove(
                bc, m, sm.is_attacking, sm.move_base_damage, sm.move_hits
            );
            if (mv != MonsterMoveId::INVALID) {
                m.moveHistory[0] = mv;
            }
        }
    }

    if (bc.monsters.monstersAlive <= 0) {
        errorOut = "生存モンスターがいません";
        return false;
    }

    // エンカウンター種別のヒント（ボス/心臓判定用）
    if (snap.is_heart) {
        bc.encounter = MonsterEncounter::THE_HEART;
    } else if (snap.is_boss) {
        bc.encounter = MonsterEncounter::THE_GUARDIAN; // isBossEncounter を true にする代表値
    }

    // 手札・山札・捨て札・廃棄札の復元
    int nextUid = 0;
    bc.cards.cardsInHand = 0;
    bc.cards.drawPile.clear();
    bc.cards.discardPile.clear();
    bc.cards.exhaustPile.clear();

    for (const auto &sc : snap.hand) {
        if (bc.cards.cardsInHand >= CardManager::MAX_HAND_SIZE) {
            break;
        }
        CardInstance ci = buildCardInstance(sc, nextUid++);
        if (ci.id == CardId::INVALID) {
            errorOut = "未対応の手札カードID: " + sc.id;
            return false;
        }
        bc.cards.hand[bc.cards.cardsInHand++] = ci;
        bc.cards.notifyAddCardToCombat(ci);
        bc.cards.notifyAddToHand(ci);
    }

    for (const auto &sc : snap.draw_pile) {
        CardInstance ci = buildCardInstance(sc, nextUid++);
        if (ci.id == CardId::INVALID) {
            continue; // 山札の未知カード（Mod 等）は無視して続行
        }
        bc.cards.drawPile.push_back(ci);
        bc.cards.notifyAddCardToCombat(ci);
        bc.cards.notifyAddToDrawPile(ci);
    }

    for (const auto &sc : snap.discard_pile) {
        CardInstance ci = buildCardInstance(sc, nextUid++);
        if (ci.id == CardId::INVALID) {
            continue;
        }
        bc.cards.discardPile.push_back(ci);
        bc.cards.notifyAddCardToCombat(ci);
        bc.cards.notifyAddToDiscardPile(ci);
    }

    for (const auto &sc : snap.exhaust_pile) {
        CardInstance ci = buildCardInstance(sc, nextUid++);
        if (ci.id == CardId::INVALID) {
            continue;
        }
        bc.cards.exhaustPile.push_back(ci);
    }

    bc.cards.nextUniqueCardId = nextUid + 10;
    return true;
}

}  // namespace spire
