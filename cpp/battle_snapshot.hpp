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
    std::string intent; // CommunicationMod の intent 文字列 ("ATTACK", "ESCAPE", "DEFEND_BUFF", "UNKNOWN" 等)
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
    std::unordered_map<std::string, int> relic_counters;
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
        {"The Champ", MonsterId::THE_CHAMP},
        {"TheCollector", MonsterId::THE_COLLECTOR},
        {"The Collector", MonsterId::THE_COLLECTOR},
        {"TheGuardian", MonsterId::THE_GUARDIAN},
        {"The Guardian", MonsterId::THE_GUARDIAN},
        {"Maw", MonsterId::THE_MAW},
        {"The Maw", MonsterId::THE_MAW},
        {"TimeEater", MonsterId::TIME_EATER},
        {"Time Eater", MonsterId::TIME_EATER},
        {"Awakened One", MonsterId::AWAKENED_ONE},
        {"Bronze Automaton", MonsterId::BRONZE_AUTOMATON},
        {"Slime Boss", MonsterId::SLIME_BOSS},
        {"Donu and Deca", MonsterId::DONU},
        {"Corrupt Heart", MonsterId::CORRUPT_HEART},
        {"The Heart", MonsterId::CORRUPT_HEART},
        {"Gremlin Nob", MonsterId::GREMLIN_NOB},
        {"Jaw Worm", MonsterId::JAW_WORM},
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
    auto setVal = [&](PlayerStatus s, int v) {
        p.statusMap[s] = static_cast<std::int16_t>(v);
    };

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
        // Player::applyEndOfTurnPowers が statusMap を走査して解除するため必ず格納する
        p.setHasStatus<PlayerStatus::NO_DRAW>(true);
        setVal(PlayerStatus::NO_DRAW, std::max(1, amt));
    } else if (pid == "NoBlockPower" || pid == "No Block") {
        // Player::applyAtEndOfRoundPowers が decrementStatus -> statusMap.at() を呼ぶため必ず格納する
        p.setHasStatus<PlayerStatus::NO_BLOCK>(true);
        setVal(PlayerStatus::NO_BLOCK, std::max(1, amt));
    } else if (pid == "Entangled") {
        p.setHasStatus<PlayerStatus::ENTANGLED>(true);
        setVal(PlayerStatus::ENTANGLED, std::max(1, amt));
    } else if (pid == "Buffer" && amt > 0) {
        p.setHasStatus<PlayerStatus::BUFFER>(true);
        p.setStatusValueNoChecks<PlayerStatus::BUFFER>(amt);
    } else if ((pid == "IntangiblePlayer" || pid == "Intangible") && amt > 0) {
        p.setHasStatus<PlayerStatus::INTANGIBLE>(true);
        p.setStatusValueNoChecks<PlayerStatus::INTANGIBLE>(amt);
    } else if (pid == "Thorns" && amt > 0) {
        p.setHasStatus<PlayerStatus::THORNS>(true);
        p.setStatusValueNoChecks<PlayerStatus::THORNS>(amt);
    } else if ((pid == "Regeneration" || pid == "Regen") && amt > 0) {
        p.setHasStatus<PlayerStatus::REGEN>(true);
        p.setStatusValueNoChecks<PlayerStatus::REGEN>(amt);
    } else if (pid == "Energized" && amt > 0) {
        p.setHasStatus<PlayerStatus::ENERGIZED>(true);
        p.setStatusValueNoChecks<PlayerStatus::ENERGIZED>(amt);
    } else if (pid == "Next Turn Block" && amt > 0) {
        p.setHasStatus<PlayerStatus::NEXT_TURN_BLOCK>(true);
        p.setStatusValueNoChecks<PlayerStatus::NEXT_TURN_BLOCK>(amt);
    } else if (pid == "Confusion" || pid == "Confused") {
        p.setHasStatus<PlayerStatus::CONFUSED>(true);
    } else if (pid == "Hex") {
        p.setHasStatus<PlayerStatus::HEX>(true);
    } else if (pid == "Surrounded") {
        p.setHasStatus<PlayerStatus::SURROUNDED>(true);
    } else if (pid == "Pen Nib") {
        p.setHasStatus<PlayerStatus::PEN_NIB>(true);
    } else if (pid == "Vigor" && amt > 0) {
        p.setHasStatus<PlayerStatus::VIGOR>(true);
        setVal(PlayerStatus::VIGOR, amt);
    } else if (pid == "Draw Reduction") {
        p.setHasStatus<PlayerStatus::DRAW_REDUCTION>(true);
        setVal(PlayerStatus::DRAW_REDUCTION, std::max(1, amt));
        p.cardDrawPerTurn = static_cast<std::int8_t>(std::max(1, static_cast<int>(p.cardDrawPerTurn) - 1));
    } else if ((pid == "DuplicationPower" || pid == "Duplication") && amt > 0) {
        p.setHasStatus<PlayerStatus::DUPLICATION>(true);
        setVal(PlayerStatus::DUPLICATION, amt);
    } else if (pid == "Double Damage" && amt > 0) {
        p.setHasStatus<PlayerStatus::DOUBLE_DAMAGE>(true);
        setVal(PlayerStatus::DOUBLE_DAMAGE, amt);
    } else if (pid == "Mayhem" && amt > 0) {
        p.setHasStatus<PlayerStatus::MAYHEM>(true);
        setVal(PlayerStatus::MAYHEM, amt);
    } else if (pid == "Panache" && amt > 0) {
        p.setHasStatus<PlayerStatus::PANACHE>(true);
        setVal(PlayerStatus::PANACHE, amt);
    } else if (pid == "Sadistic" && amt > 0) {
        p.setHasStatus<PlayerStatus::SADISTIC>(true);
        setVal(PlayerStatus::SADISTIC, amt);
    } else if (pid == "Magnetism" && amt > 0) {
        p.setHasStatus<PlayerStatus::MAGNETISM>(true);
        setVal(PlayerStatus::MAGNETISM, amt);
    } else if (pid == "Blur" && amt > 0) {
        p.setHasStatus<PlayerStatus::BLUR>(true);
        setVal(PlayerStatus::BLUR, amt);
    } else if (pid == "Constricted" && amt > 0) {
        p.setHasStatus<PlayerStatus::CONSTRICTED>(true);
        setVal(PlayerStatus::CONSTRICTED, amt);
    } else if ((pid == "Draw Card" || pid == "Draw Card Next Turn") && amt > 0) {
        p.setHasStatus<PlayerStatus::DRAW_CARD_NEXT_TURN>(true);
        setVal(PlayerStatus::DRAW_CARD_NEXT_TURN, amt);
    } else if ((pid == "FreeAttackPower" || pid == "Free Attack Power") && amt > 0) {
        p.setHasStatus<PlayerStatus::FREE_ATTACK_POWER>(true);
        setVal(PlayerStatus::FREE_ATTACK_POWER, amt);
    } else if (pid == "Ritual" && amt > 0) {
        p.setHasStatus<PlayerStatus::RITUAL>(true);
        setVal(PlayerStatus::RITUAL, amt);
    } else if (pid == "Equilibrium" && amt > 0) {
        p.setHasStatus<PlayerStatus::EQUILIBRIUM>(true);
        setVal(PlayerStatus::EQUILIBRIUM, amt);
    } else if (pid == "Fasting" && amt > 0) {
        p.setHasStatus<PlayerStatus::FASTING>(true);
        setVal(PlayerStatus::FASTING, amt);
    } else if (pid == "Bias" && amt > 0) {
        p.setHasStatus<PlayerStatus::BIAS>(true);
        setVal(PlayerStatus::BIAS, amt);
    } else if ((pid == "Wraith Form v2" || pid == "Wraith Form") && amt > 0) {
        p.setHasStatus<PlayerStatus::WRAITH_FORM>(true);
        setVal(PlayerStatus::WRAITH_FORM, amt);
    } else if (pid == "EndTurnDeath" || pid == "Blasphemer") {
        p.setHasStatus<PlayerStatus::BLASPHEMER>(true);
        setVal(PlayerStatus::BLASPHEMER, std::max(1, amt));
    } else if (pid == "Berserk" && amt > 0) {
        p.energyPerTurn = static_cast<std::int8_t>(p.energyPerTurn + amt);
    }
}

// モンスターのパワーを復元（全ステータスで setHasStatus + setStatus を統一使用し格納先ミスを防ぐ）
inline void applyMonsterPower(Monster &m, const std::string &pid, int amt) {
    if (pid == "Strength") {
        m.strength = amt;
    } else if (pid == "Vulnerable" && amt > 0) {
        m.setHasStatus<MonsterStatus::VULNERABLE>(true);
        m.setStatus<MonsterStatus::VULNERABLE>(amt);
    } else if ((pid == "Weakened" || pid == "Weak") && amt > 0) {
        m.setHasStatus<MonsterStatus::WEAK>(true);
        m.setStatus<MonsterStatus::WEAK>(amt);
    } else if (pid == "Artifact" && amt > 0) {
        m.setHasStatus<MonsterStatus::ARTIFACT>(true);
        m.setStatus<MonsterStatus::ARTIFACT>(amt);
    } else if (pid == "Metallicize" && amt > 0) {
        m.setHasStatus<MonsterStatus::METALLICIZE>(true);
        m.setStatus<MonsterStatus::METALLICIZE>(amt);
    } else if (pid == "Plated Armor" && amt > 0) {
        m.setHasStatus<MonsterStatus::PLATED_ARMOR>(true);
        m.setStatus<MonsterStatus::PLATED_ARMOR>(amt);
    } else if (pid == "Poison" && amt > 0) {
        m.setHasStatus<MonsterStatus::POISON>(true);
        m.setStatus<MonsterStatus::POISON>(amt);
    } else if ((pid == "Regenerate" || pid == "Regen") && amt > 0) {
        m.setHasStatus<MonsterStatus::REGEN>(true);
        m.setStatus<MonsterStatus::REGEN>(amt);
    } else if (pid == "Shackled" && amt > 0) {
        m.setHasStatus<MonsterStatus::SHACKLED>(true);
        m.setStatus<MonsterStatus::SHACKLED>(amt);
    } else if (pid == "Angry") {
        m.setHasStatus<MonsterStatus::ANGRY>(true);
        m.setStatus<MonsterStatus::ANGRY>(amt);
    } else if (pid == "Anger" || pid == "Enrage") {
        m.setHasStatus<MonsterStatus::ENRAGE>(true);
        m.setStatus<MonsterStatus::ENRAGE>(amt);
    } else if (pid == "Ritual") {
        m.setHasStatus<MonsterStatus::RITUAL>(true);
        m.setStatus<MonsterStatus::RITUAL>(amt);
    } else if (pid == "Thorns") {
        m.setHasStatus<MonsterStatus::THORNS>(true);
        m.setStatus<MonsterStatus::THORNS>(amt);
    } else if (pid == "Curl Up") {
        m.setHasStatus<MonsterStatus::CURL_UP>(true);
        m.setStatus<MonsterStatus::CURL_UP>(amt);
    } else if (pid == "Mode Shift") {
        m.setHasStatus<MonsterStatus::MODE_SHIFT>(true);
        m.setStatus<MonsterStatus::MODE_SHIFT>(amt);
        m.miscInfo = amt;
    } else if (pid == "Spore Cloud") {
        m.setHasStatus<MonsterStatus::SPORE_CLOUD>(true);
        m.setStatus<MonsterStatus::SPORE_CLOUD>(amt);
    } else if (pid == "Barricade") {
        m.setHasStatus<MonsterStatus::BARRICADE>(true);
    } else if (pid == "Malleable") {
        m.setHasStatus<MonsterStatus::MALLEABLE>(true);
        m.setStatus<MonsterStatus::MALLEABLE>(amt);
    } else if (pid == "Sharp Hide") {
        m.setHasStatus<MonsterStatus::SHARP_HIDE>(true);
        m.setStatus<MonsterStatus::SHARP_HIDE>(amt);
    } else if (pid == "BeatOfDeath") {
        m.setHasStatus<MonsterStatus::BEAT_OF_DEATH>(true);
        m.setStatus<MonsterStatus::BEAT_OF_DEATH>(amt);
    } else if (pid == "Invincible") {
        m.setHasStatus<MonsterStatus::INVINCIBLE>(true);
        m.setStatus<MonsterStatus::INVINCIBLE>(amt);
    } else if (pid == "Minion") {
        m.setHasStatus<MonsterStatus::MINION>(true);
    } else if (pid == "Flight") {
        m.setHasStatus<MonsterStatus::FLIGHT>(true);
        m.setStatus<MonsterStatus::FLIGHT>(amt);
    } else if (pid == "Painful Stabs") {
        m.setHasStatus<MonsterStatus::PAINFUL_STABS>(true);
    } else if (pid == "Time Warp") {
        m.setHasStatus<MonsterStatus::TIME_WARP>(true);
        m.setStatus<MonsterStatus::TIME_WARP>(amt);
    } else if (pid == "Thievery") {
        m.setHasStatus<MonsterStatus::THIEVERY>(true);
        m.setStatus<MonsterStatus::THIEVERY>(amt);
    } else if (pid == "Slow") {
        m.setHasStatus<MonsterStatus::SLOW>(true);
        m.setStatus<MonsterStatus::SLOW>(amt);
    } else if (pid == "Generic Strength Up") {
        m.setHasStatus<MonsterStatus::GENERIC_STRENGTH_UP>(true);
        m.setStatus<MonsterStatus::GENERIC_STRENGTH_UP>(amt);
    } else if (pid == "Life Link" || pid == "Regrow") {
        m.setHasStatus<MonsterStatus::REGROW>(true);
    } else if (pid == "Asleep") {
        m.setHasStatus<MonsterStatus::ASLEEP>(true);
    } else if (pid == "Curiosity") {
        m.setHasStatus<MonsterStatus::CURIOSITY>(true);
        m.setStatus<MonsterStatus::CURIOSITY>(amt);
    } else if (pid == "Fading") {
        m.setHasStatus<MonsterStatus::FADING>(true);
        m.setStatus<MonsterStatus::FADING>(amt);
    } else if (pid == "Intangible") {
        m.setHasStatus<MonsterStatus::INTANGIBLE>(true);
        m.setStatus<MonsterStatus::INTANGIBLE>(amt);
    } else if (pid == "Compulsive" || pid == "Reactive") {
        m.setHasStatus<MonsterStatus::REACTIVE>(true);
        m.setStatus<MonsterStatus::REACTIVE>(amt);
    } else if (pid == "Shifting") {
        m.setHasStatus<MonsterStatus::SHIFTING>(true);
    } else if (pid == "Stasis") {
        // stasisCards に実カードが入っていない状態で MS::STASIS を立てると撃破時 assert で落ちるため
        // 使用済みフラグ(miscInfo=1)のみ立てて安全にスキップする
        m.miscInfo = 1;
    } else if (pid == "BlockReturnPower" || pid == "Block Return") {
        m.setHasStatus<MonsterStatus::BLOCK_RETURN>(true);
        m.setStatus<MonsterStatus::BLOCK_RETURN>(amt);
    } else if (pid == "Choked") {
        m.setHasStatus<MonsterStatus::CHOKED>(true);
        m.setStatus<MonsterStatus::CHOKED>(amt);
    } else if (pid == "CorpseExplosionPower" || pid == "Corpse Explosion") {
        m.setHasStatus<MonsterStatus::CORPSE_EXPLOSION>(true);
        m.setStatus<MonsterStatus::CORPSE_EXPLOSION>(amt);
    } else if (pid == "Lockon" || pid == "Lock On") {
        m.setHasStatus<MonsterStatus::LOCK_ON>(true);
        m.setStatus<MonsterStatus::LOCK_ON>(amt);
    } else if (pid == "PathToVictoryPower" || pid == "Mark") {
        m.setHasStatus<MonsterStatus::MARK>(true);
        m.setStatus<MonsterStatus::MARK>(amt);
    }
}

// モンスターの今ターン意図（is_attacking / base_damage / hits / intent）に最も一致する MonsterMoveId を特定する
inline MonsterMoveId matchMonsterMove(
    const BattleContext &bc,
    Monster &m,
    bool isAttacking,
    int targetBaseDamage,
    int targetHits,
    const std::string &intent = ""
) {
    // 敵ごとの miscInfo 補正（Louse / Book of Stabbing / Hexaghost / Darkling）
    if ((m.id == MonsterId::RED_LOUSE || m.id == MonsterId::GREEN_LOUSE) && isAttacking && targetBaseDamage > 0) {
        m.miscInfo = targetBaseDamage;
    } else if (m.id == MonsterId::BOOK_OF_STABBING && isAttacking && targetHits > 1) {
        m.miscInfo = targetHits;
    } else if (m.id == MonsterId::HEXAGHOST && isAttacking && targetHits == 6 && targetBaseDamage > 0) {
        m.miscInfo = targetBaseDamage;
    } else if (m.id == MonsterId::DARKLING && isAttacking && targetHits == 1 && targetBaseDamage > 0) {
        // DARKLING_NIP は miscInfo + (asc2 ? 2 : 0) でダメージ計算される
        m.miscInfo = std::max(1, targetBaseDamage - (bc.ascension >= 2 ? 2 : 0));
    }

    const std::string prefix = std::string(monsterIdStrings[static_cast<int>(m.id)]) + "_";
    constexpr int kMoveCount = static_cast<int>(MonsterMoveId::WRITHING_MASS_STRONG_STRIKE) + 1;

    auto containsStr = [](const std::string &hay, const char *needle) {
        return hay.find(needle) != std::string::npos;
    };

    MonsterMoveId bestMove = MonsterMoveId::INVALID;
    int bestPenalty = 1'000'000;

    for (int mv = 2; mv < kMoveCount; ++mv) {
        const std::string mName = monsterMoveStrings[mv];
        if (mName.rfind(prefix, 0) != 0) {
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

        // intent ヒントで非攻撃ムーブ（逃走・分裂・睡眠・スタン・防御バフ等）を精密に識別
        if (!intent.empty() && !isAttacking) {
            const bool isEscapeMove = containsStr(mName, "ESCAPE");
            const bool isSplitMove = containsStr(mName, "SPLIT");
            const bool isSleepMove = containsStr(mName, "SLEEP");
            const bool isStunMove = containsStr(mName, "STUNNED") || containsStr(mName, "ROLL_UP");
            const bool isDefendMove =
                containsStr(mName, "DEFEND") || containsStr(mName, "SMOKE_BOMB") ||
                containsStr(mName, "INFLAME") || containsStr(mName, "HARDEN") ||
                containsStr(mName, "PROTECT") || containsStr(mName, "FORTIFY") ||
                containsStr(mName, "BELLOW") || containsStr(mName, "BLOCK") ||
                containsStr(mName, "DEFENSIVE_STANCE") || containsStr(mName, "CURL") ||
                containsStr(mName, "ENCIRCLE") || containsStr(mName, "BOOST");

            if (intent == "ESCAPE") {
                penalty += isEscapeMove ? 0 : 500;
            } else if (isEscapeMove) {
                penalty += 500;
            }

            if (intent == "UNKNOWN") {
                if (isSplitMove) penalty -= 200;
            } else if (isSplitMove) {
                penalty += 500;
            }

            if (intent == "SLEEP") {
                penalty += isSleepMove ? 0 : 500;
            } else if (isSleepMove) {
                penalty += 400;
            }

            if (intent == "STUN") {
                penalty += isStunMove ? 0 : 500;
            }

            if (containsStr(intent, "DEFEND")) {
                penalty += isDefendMove ? 0 : 200;
            } else if (isDefendMove && (intent == "BUFF" || intent == "DEBUFF" || intent == "STRONG_DEBUFF")) {
                penalty += 150;
            }

            // 召喚系ムーブの空きスロット不足による sts_lightspeed 側 assert(false) を防止
            if (moveId == MonsterMoveId::REPTOMANCER_SUMMON) {
                const int need = (bc.ascension >= 18) ? 2 : 1;
                if (5 - bc.monsters.monstersAlive < need) {
                    penalty += 8000;
                }
            } else if (moveId == MonsterMoveId::GREMLIN_LEADER_RALLY) {
                if (4 - bc.monsters.monstersAlive < 2) {
                    penalty += 8000;
                }
            } else if (moveId == MonsterMoveId::THE_COLLECTOR_SPAWN) {
                if (bc.monsters.monstersAlive >= 3) {
                    penalty += 8000;
                }
            }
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
// cppToRealMonsterIdxOut を渡すと、C++ 内部スロット idx -> 実ゲーム monsters 配列インデックスの逆変換表を返す。
inline bool buildBattleContextFromSnapshot(
    const BattleSnapshotInput &snap,
    BattleContext &bc,
    std::string &errorOut,
    std::vector<int> *cppToRealMonsterIdxOut = nullptr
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

    // レリック設定＆毎ターンエナジー・ドロー枚数の自動補正
    bc.player.relicBits0 = 0;
    bc.player.relicBits1 = 0;
    int bonusEnergyPerTurn = 0;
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
        switch (r) {
            case RelicId::SNECKO_EYE:
                bc.player.cardDrawPerTurn += 2;
                break;
            case RelicId::RING_OF_THE_SERPENT:
                bc.player.cardDrawPerTurn += 1;
                break;
            case RelicId::PHILOSOPHERS_STONE:
            case RelicId::RUNIC_DOME:
            case RelicId::SOZU:
            case RelicId::VELVET_CHOKER:
            case RelicId::BUSTED_CROWN:
            case RelicId::COFFEE_DRIPPER:
            case RelicId::CURSED_KEY:
            case RelicId::FUSION_HAMMER:
            case RelicId::ECTOPLASM:
            case RelicId::MARK_OF_PAIN:
                ++bonusEnergyPerTurn;
                break;
            case RelicId::SLAVERS_COLLAR:
                if (snap.is_elite || snap.is_boss || snap.is_heart) {
                    ++bonusEnergyPerTurn;
                }
                break;
            default:
                break;
        }
    }
    bc.player.energyPerTurn = static_cast<std::int8_t>(std::max(1, snap.energy_per_turn + bonusEnergyPerTurn));

    // レリックカウンター復元（Pen Nib / Nunchaku / Sundial / Happy Flower / Incense Burner / Ink Bottle）
    for (const auto &kv : snap.relic_counters) {
        const RelicId r = resolveRelicId(kv.first);
        const int cnt = kv.second;
        if (cnt < 0) continue;
        switch (r) {
            case RelicId::HAPPY_FLOWER:
                bc.player.happyFlowerCounter = static_cast<std::int8_t>(cnt);
                break;
            case RelicId::INCENSE_BURNER:
                bc.player.incenseBurnerCounter = static_cast<std::int8_t>(cnt);
                break;
            case RelicId::INK_BOTTLE:
                bc.player.inkBottleCounter = static_cast<std::int8_t>(cnt);
                break;
            case RelicId::INSERTER:
                bc.player.inserterCounter = static_cast<std::int8_t>(cnt);
                break;
            case RelicId::NUNCHAKU:
                bc.player.nunchakuCounter = static_cast<std::int8_t>(cnt);
                break;
            case RelicId::PEN_NIB:
                bc.player.penNibCounter = static_cast<std::int8_t>(cnt);
                break;
            case RelicId::SUNDIAL:
                bc.player.sundialCounter = static_cast<std::int8_t>(cnt);
                break;
            default:
                break;
        }
    }

    // プレイヤーのパワー復元（cardDrawPerTurn / energyPerTurn 補正もここで反映）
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

    // モンスター復元（sts_lightspeed の召喚・分裂固定スロット前提に合わせて正規化し、逆変換表を保持）
    if (snap.monsters.empty()) {
        errorOut = "モンスター数が0です";
        return false;
    }

    // 1. まず全入力モンスターの ID 解決と特殊エンカウンター判定
    std::vector<MonsterId> resolvedMids(snap.monsters.size(), MonsterId::INVALID);
    int reptoRealIdx = -1;
    int gremlinLeaderRealIdx = -1;
    int collectorRealIdx = -1;
    int automatonRealIdx = -1;
    bool hasLargeSlime = false;
    int aliveCountRaw = 0;

    for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
        const auto &sm = snap.monsters[ri];
        const MonsterId mid = resolveMonsterId(sm.id);
        resolvedMids[ri] = mid;
        if (mid == MonsterId::INVALID && sm.alive) {
            errorOut = "未対応のモンスターID: " + sm.id;
            return false;
        }
        if (sm.alive || sm.half_dead) {
            ++aliveCountRaw;
            if (mid == MonsterId::REPTOMANCER) reptoRealIdx = ri;
            if (mid == MonsterId::GREMLIN_LEADER) gremlinLeaderRealIdx = ri;
            if (mid == MonsterId::THE_COLLECTOR) collectorRealIdx = ri;
            if (mid == MonsterId::BRONZE_AUTOMATON) automatonRealIdx = ri;
            if (mid == MonsterId::SLIME_BOSS || mid == MonsterId::ACID_SLIME_L || mid == MonsterId::SPIKE_SLIME_L) {
                hasLargeSlime = true;
            }
        }
    }

    if (aliveCountRaw <= 0) {
        errorOut = "生存モンスターがいません";
        return false;
    }

    // 2. C++ スロット(0..4) -> 実ゲーム配列インデックス(ri, 空き枠は -1) の配置マップを決定
    std::vector<int> cppToReal;
    auto makeEmptySlots = [&](int n) {
        cppToReal.assign(n, -1);
    };

    if (reptoRealIdx >= 0) {
        // sts_lightspeed 前提: monsterCount=5, REPTOMANCER=idx 2, ダガー={1,4,0,3}
        makeEmptySlots(5);
        cppToReal[2] = reptoRealIdx;
        const int minionSlots[4] = {1, 4, 0, 3};
        int msPos = 0;
        for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
            if (ri == reptoRealIdx || !snap.monsters[ri].alive) continue;
            if (msPos < 4) cppToReal[minionSlots[msPos++]] = ri;
        }
    } else if (gremlinLeaderRealIdx >= 0) {
        // sts_lightspeed 前提: monsterCount=4, GREMLIN_LEADER=idx 3, ミニオン={0,1,2}
        makeEmptySlots(4);
        cppToReal[3] = gremlinLeaderRealIdx;
        int msPos = 0;
        for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
            if (ri == gremlinLeaderRealIdx || !snap.monsters[ri].alive) continue;
            if (msPos < 3) cppToReal[msPos++] = ri;
        }
    } else if (collectorRealIdx >= 0) {
        // sts_lightspeed 前提: monsterCount=3, THE_COLLECTOR=idx 2, トーチヘッド={0,1}
        makeEmptySlots(3);
        cppToReal[2] = collectorRealIdx;
        int msPos = 0;
        for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
            if (ri == collectorRealIdx || !snap.monsters[ri].alive) continue;
            if (msPos < 2) cppToReal[msPos++] = ri;
        }
    } else if (automatonRealIdx >= 0) {
        // sts_lightspeed 前提: monsterCount=3, BRONZE_AUTOMATON=idx 1, オーブ={0,2}
        makeEmptySlots(3);
        cppToReal[1] = automatonRealIdx;
        const int orbSlots[2] = {0, 2};
        int msPos = 0;
        for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
            if (ri == automatonRealIdx || !snap.monsters[ri].alive) continue;
            if (msPos < 2) cppToReal[orbSlots[msPos++]] = ri;
        }
    } else if (snap.monsters.size() > 5 || (hasLargeSlime && snap.monsters.size() >= 5)) {
        // 大スライム分裂時の idx2=placeIdx+1 >= 5 (bitset<5>範囲外) を防ぐため、死亡スロットを詰めて配置
        for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
            if (snap.monsters[ri].alive || snap.monsters[ri].half_dead) {
                if (cppToReal.size() < 5) {
                    cppToReal.push_back(ri);
                }
            }
        }
        // 大スライムが idx==4 に来た場合、前の通常敵と入れ替えて idx<=3 を保証
        if (cppToReal.size() == 5) {
            const MonsterId lastMid = resolvedMids[cppToReal[4]];
            if (lastMid == MonsterId::ACID_SLIME_L || lastMid == MonsterId::SPIKE_SLIME_L) {
                std::swap(cppToReal[0], cppToReal[4]);
            }
        }
    } else {
        // 通常戦闘は実ゲームインデックスをそのまま維持
        for (int ri = 0; ri < static_cast<int>(snap.monsters.size()); ++ri) {
            cppToReal.push_back(ri);
        }
    }

    if (cppToRealMonsterIdxOut != nullptr) {
        *cppToRealMonsterIdxOut = cppToReal;
    }

    // 3. パス 1: 全モンスターの基本状態・パワー・生存数を設定
    bc.monsters.monsterCount = static_cast<int>(cppToReal.size());
    bc.monsters.monstersAlive = 0;
    for (int ci = 0; ci < 5; ++ci) {
        bc.monsters.arr[ci] = Monster();
        bc.monsters.arr[ci].idx = ci;
        bc.monsters.arr[ci].curHp = 0;
        bc.monsters.arr[ci].maxHp = 1;
    }

    for (int ci = 0; ci < bc.monsters.monsterCount; ++ci) {
        const int ri = cppToReal[ci];
        Monster &m = bc.monsters.arr[ci];
        if (ri < 0) {
            // 召喚用の空きスロット（死亡ダミー）
            m.id = MonsterId::DAGGER;
            m.curHp = 0;
            m.maxHp = 1;
            continue;
        }
        const auto &sm = snap.monsters[ri];
        const MonsterId mid = resolvedMids[ri];
        if (mid == MonsterId::INVALID) {
            m.id = MonsterId::CULTIST;
            m.curHp = 0;
            m.maxHp = std::max(1, sm.max_hp);
            continue;
        }

        m.id = mid;
        m.curHp = sm.alive ? std::max(1, sm.cur_hp) : 0;
        m.maxHp = std::max(1, sm.max_hp);
        m.block = sm.block;
        m.halfDead = sm.half_dead;

        for (const auto &pw : sm.powers) {
            if (pw.id == "BackAttack" && bc.monsters.monsterCount == 2) {
                // 背後を取っている敵の反対側を正面対象に設定（Act 4 矛と盾）
                bc.player.lastTargetedMonster = static_cast<std::int8_t>(1 - ci);
            } else {
                applyMonsterPower(m, pw.id, pw.amount);
            }
        }

        // ミニオンリーダー属性と形態フラグの自動復元（ボス/リーダー撃破時の即勝利判定・蘇生重複防止に必須）
        if (m.id == MonsterId::AWAKENED_ONE) {
            const bool hasUnawakened = std::any_of(
                sm.powers.begin(), sm.powers.end(),
                [](const SnapshotPower &p) { return p.id == "Unawakened"; }
            );
            if (!m.halfDead && !hasUnawakened && !m.hasStatus<MonsterStatus::CURIOSITY>()) {
                m.miscInfo = 1; // 既に第2形態へ蘇生済み
                m.setHasStatus<MonsterStatus::MINION_LEADER>(true);
            }
        } else if (m.id == MonsterId::GREMLIN_LEADER ||
                   m.id == MonsterId::BRONZE_AUTOMATON ||
                   m.id == MonsterId::REPTOMANCER ||
                   m.id == MonsterId::THE_COLLECTOR) {
            m.setHasStatus<MonsterStatus::MINION_LEADER>(true);
        }

        if (sm.alive && !sm.half_dead) {
            ++bc.monsters.monstersAlive;
        }
    }

    if (bc.monsters.monstersAlive <= 0) {
        errorOut = "生存モンスターがいません";
        return false;
    }

    // 4. パス 2: 全生存数確定後に今ターン意図（MonsterMoveId）を特定
    for (int ci = 0; ci < bc.monsters.monsterCount; ++ci) {
        const int ri = cppToReal[ci];
        if (ri < 0) continue;
        const auto &sm = snap.monsters[ri];
        Monster &m = bc.monsters.arr[ci];
        if (sm.half_dead) {
            if (m.id == MonsterId::AWAKENED_ONE) {
                m.moveHistory[0] = MonsterMoveId::AWAKENED_ONE_REBIRTH;
            } else if (m.id == MonsterId::DARKLING) {
                m.moveHistory[0] = MonsterMoveId::DARKLING_REINCARNATE;
            }
        } else if (sm.alive) {
            const MonsterMoveId mv = matchMonsterMove(
                bc, m, sm.is_attacking, sm.move_base_damage, sm.move_hits, sm.intent
            );
            if (mv != MonsterMoveId::INVALID) {
                m.moveHistory[0] = mv;
            }
        } else if (m.id == MonsterId::DARKLING && sm.half_dead) {
            // halfDead の Darkling に有効な復活待機ムーブを設定（INVALID 警告回避）
            m.moveHistory[0] = MonsterMoveId::DARKLING_REINCARNATE;
        }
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
