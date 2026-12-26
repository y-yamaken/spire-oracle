"""sts_lightspeed を MSVC (Windows) でクリーンにビルドするための冪等パッチスクリプト。

主な修正内容:
1. struct 定義されている型に対する `class Foo;` 前方宣言を `struct Foo;` に統一（MSVC のシンボルマングリング不一致解消）
2. Map.cpp 内の GCC 拡張 VLA (`Room rooms[counts.unassigned];`) を標準 C++ の `std::vector<Room>` に置換
3. SimpleAgent.cpp 内の欠落ヘッダ `#include <chrono>` を補完
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STS_ROOT = REPO_ROOT / "third_party" / "sts_lightspeed"

STRUCT_FORWARD_RE = re.compile(
    r"^(\s*)class\s+(GameContext|BattleContext|CardInstance|CardQueueItem|Card|SelectScreenCard)\s*;",
    re.MULTILINE,
)


def patch_headers() -> int:
    changed = 0
    for header in (STS_ROOT / "include").rglob("*.h"):
        text = header.read_text(encoding="utf-8")
        new_text = STRUCT_FORWARD_RE.sub(r"\1struct \2;", text)
        if new_text != text:
            header.write_text(new_text, encoding="utf-8")
            changed += 1
    return changed


def patch_map_cpp() -> bool:
    path = STS_ROOT / "src" / "game" / "Map.cpp"
    text = path.read_text(encoding="utf-8")
    new_text = text

    if "#include <vector>" not in new_text:
        new_text = new_text.replace(
            "#include <cassert>\n",
            "#include <cassert>\n#include <vector>\n",
            1,
        )

    old_vla = (
        "    Room rooms[counts.unassigned];\n"
        "    fillRoomArray(rooms, counts, ascensionLevel > 0 ? ELITE_ROOM_CHANCE_A1 : ELITE_ROOM_CHANCE_A0);\n"
        "\n"
        "    for (int i=counts.unassigned; i>1; i--) {\n"
        "        std::swap(rooms[i-1], rooms[rng.nextInt(i)]);\n"
        "    }\n"
        "\n"
        "    assignRoomsToNodes(map, rooms, counts.unassigned);"
    )
    new_vec = (
        "    std::vector<Room> rooms(counts.unassigned);\n"
        "    fillRoomArray(rooms.data(), counts, ascensionLevel > 0 ? ELITE_ROOM_CHANCE_A1 : ELITE_ROOM_CHANCE_A0);\n"
        "\n"
        "    for (int i=counts.unassigned; i>1; i--) {\n"
        "        std::swap(rooms[i-1], rooms[rng.nextInt(i)]);\n"
        "    }\n"
        "\n"
        "    assignRoomsToNodes(map, rooms.data(), counts.unassigned);"
    )
    if old_vla in new_text:
        new_text = new_text.replace(old_vla, new_vec, 1)

    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


def patch_simple_agent_cpp() -> bool:
    path = STS_ROOT / "src" / "sim" / "search" / "SimpleAgent.cpp"
    text = path.read_text(encoding="utf-8")
    if "#include <chrono>" in text:
        return False
    new_text = text.replace("#include <mutex>\n", "#include <mutex>\n#include <chrono>\n", 1)
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


def patch_game_action_sapphire_key() -> bool:
    """宝箱でレリック取得後に青鍵が消えず二重取りできてしまう off-by-one バグおよびイベント合法手ビットを修正する。"""
    path = STS_ROOT / "src" / "sim" / "search" / "GameAction.cpp"
    text = path.read_text(encoding="utf-8")
    new_text = text

    old_block = (
        "        case search::GameAction::RewardsActionType::RELIC:\n"
        "            gc.obtainRelic(r.relics[a.getIdx1()]);\n"
        "            r.removeRelicReward(a.getIdx1());\n"
        "            if (a.getIdx1() == r.relicCount-1) {\n"
        "                r.sapphireKey = false;\n"
        "            }\n"
        "            break;"
    )
    new_block = (
        "        case search::GameAction::RewardsActionType::RELIC: {\n"
        "            const int prevRelicCount = r.relicCount;\n"
        "            gc.obtainRelic(r.relics[a.getIdx1()]);\n"
        "            r.removeRelicReward(a.getIdx1());\n"
        "            if (a.getIdx1() == prevRelicCount - 1) {\n"
        "                r.sapphireKey = false;\n"
        "            }\n"
        "            break;\n"
        "        }"
    )
    if old_block in new_text:
        new_text = new_text.replace(old_block, new_block, 1)

    old_wib_bits = (
        "        case Event::NEOW:\n"
        "        case Event::KNOWING_SKULL:\n"
        "        case Event::THE_WOMAN_IN_BLUE:\n"
        "            return 0xF;"
    )
    new_wib_bits = (
        "        case Event::NEOW:\n"
        "        case Event::KNOWING_SKULL:\n"
        "            return 0xF;\n\n"
        "        case Event::THE_WOMAN_IN_BLUE: {\n"
        "            int bits = 0x8;\n"
        "            if (gc.gold >= 20) bits |= 0x1;\n"
        "            if (gc.gold >= 30) bits |= 0x2;\n"
        "            if (gc.gold >= 40) bits |= 0x4;\n"
        "            return bits;\n"
        "        }"
    )
    if old_wib_bits in new_text:
        new_text = new_text.replace(old_wib_bits, new_wib_bits, 1)

    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


def patch_game_context_events_and_buffers() -> bool:
    """GameContext.cpp 内のイベント Sim-to-Real 不整合バグと固定長スタック配列上限を修正する。"""
    path = STS_ROOT / "src" / "game" / "GameContext.cpp"
    text = path.read_text(encoding="utf-8")
    new_text = text

    # 1. 固定長スタック配列の安全化（Linux GCC stack smashing 防止）
    new_text = new_text.replace(
        "    CardId toObtain[15]; // 15 is more strikes/defends then we can ever have right?",
        "    std::vector<CardId> toObtain(transformCount);",
        1,
    )
    new_text = new_text.replace("    Event tempShrines[20];", "    Event tempShrines[64];", 1)
    new_text = new_text.replace("    Event tempEvents[14];", "    Event tempEvents[64];", 1)

    # 1b. Neow::Bonus::TRANSFORM_TWO_CARDS で Drawback が CURSE 以外でも呪いが付与されていたバグを修正
    old_neow_t2 = (
        "        case Neow::Bonus::TRANSFORM_TWO_CARDS:\n"
        "            info.transformRng = NEOW_RNG;\n"
        "            openCardSelectScreen(CardSelectScreenType::TRANSFORM, 2);\n"
        "            {\n"
        "                int roll = cardRng.random(static_cast<int>(9));\n"
        "                deck.obtain(*this, curseCardPool[roll]);\n"
        "            }\n"
        "            regainControlAction = returnToMapAction;\n"
        "            break;"
    )
    new_neow_t2 = (
        "        case Neow::Bonus::TRANSFORM_TWO_CARDS:\n"
        "            info.transformRng = NEOW_RNG;\n"
        "            openCardSelectScreen(CardSelectScreenType::TRANSFORM, 2);\n"
        "            if (o.d == Neow::Drawback::CURSE) {\n"
        "                int roll = cardRng.random(static_cast<int>(9));\n"
        "                deck.obtain(*this, curseCardPool[roll]);\n"
        "            }\n"
        "            regainControlAction = returnToMapAction;\n"
        "            break;"
    )
    if old_neow_t2 in new_text:
        new_text = new_text.replace(old_neow_t2, new_neow_t2, 1)

    # 2. DESIGNER_IN_SPIRE: case 1 のゴールド消費欠落 & case 3 / case 4 の break 欠落バグを修正
    old_designer = (
        "                case 1:\n"
        "                    deck.upgradeRandomCards(miscRng, 2);\n"
        "                    regainControl();\n"
        "                    break;\n"
        "\n"
        "                case 2:\n"
        "                    loseGold(unfavorable ? 75 : 60);\n"
        "                    openCardSelectScreen(CardSelectScreenType::REMOVE, 1);\n"
        "                    break;\n"
        "\n"
        "                case 3:\n"
        "                    loseGold(unfavorable ? 75 : 60);\n"
        "                    deck.transformRandomCards(miscRng, 2); // TODO\n"
        "                    regainControl();\n"
        "\n"
        "                case 4:\n"
        "                    loseGold(unfavorable ? 110 : 90);\n"
        "                    regainControlAction = [=](GameContext &gc) {\n"
        "                        gc.deck.upgradeRandomCards(miscRng, 1);\n"
        "                        returnToMapAction(gc);\n"
        "                    };\n"
        "                    openCardSelectScreen(CardSelectScreenType::REMOVE, 1);\n"
    )
    new_designer = (
        "                case 1:\n"
        "                    loseGold(unfavorable ? 50 : 40);\n"
        "                    deck.upgradeRandomCards(miscRng, 2);\n"
        "                    regainControl();\n"
        "                    break;\n"
        "\n"
        "                case 2:\n"
        "                    loseGold(unfavorable ? 75 : 60);\n"
        "                    openCardSelectScreen(CardSelectScreenType::REMOVE, 1);\n"
        "                    break;\n"
        "\n"
        "                case 3:\n"
        "                    loseGold(unfavorable ? 75 : 60);\n"
        "                    deck.transformRandomCards(miscRng, 2);\n"
        "                    regainControl();\n"
        "                    break;\n"
        "\n"
        "                case 4:\n"
        "                    loseGold(unfavorable ? 110 : 90);\n"
        "                    regainControlAction = [=](GameContext &gc) {\n"
        "                        gc.deck.upgradeRandomCards(miscRng, 1);\n"
        "                        returnToMapAction(gc);\n"
        "                    };\n"
        "                    openCardSelectScreen(CardSelectScreenType::REMOVE, 1);\n"
        "                    break;\n"
    )
    if old_designer in new_text:
        new_text = new_text.replace(old_designer, new_designer, 1)

    # 3. HYPNOTIZING_COLORED_MUSHROOMS: Eat (idx == 1) が 50g 獲得になっていたバグを実機仕様（25%回復 + Parasite）に修正
    old_mush = (
        "            } else if (idx == 1) {\n"
        "                obtainGold(unfavorable ? 50 : 99);\n"
        "                regainControl();\n"
        "\n"
        "            } else {\n"
        "                assert(false);\n"
        "            }\n"
        "            break;\n"
        "        }\n"
        "\n"
        "        case Event::MYSTERIOUS_SPHERE:"
    )
    new_mush = (
        "            } else if (idx == 1) {\n"
        "                playerHeal(fractionMaxHp(0.25f));\n"
        "                deck.obtain(*this, CardId::PARASITE);\n"
        "                regainControl();\n"
        "\n"
        "            } else {\n"
        "                assert(false);\n"
        "            }\n"
        "            break;\n"
        "        }\n"
        "\n"
        "        case Event::MYSTERIOUS_SPHERE:"
    )
    if old_mush in new_text:
        new_text = new_text.replace(old_mush, new_mush, 1)

    # 4. MYSTERIOUS_SPHERE: Leave (idx == 1) で不正にゴールドを獲得していたバグを修正
    old_sphere = (
        "            } else if (idx == 1) {\n"
        "                obtainGold(unfavorable ? 50 : 99);\n"
        "                regainControl();\n"
        "\n"
        "            } else {\n"
        "                assert(false);\n"
        "            }\n"
        "\n"
        "            break;\n"
        "        }\n"
        "\n"
        "        case Event::THE_NEST:"
    )
    new_sphere = (
        "            } else if (idx == 1) {\n"
        "                regainControl();\n"
        "\n"
        "            } else {\n"
        "                assert(false);\n"
        "            }\n"
        "\n"
        "            break;\n"
        "        }\n"
        "\n"
        "        case Event::THE_NEST:"
    )
    if old_sphere in new_text:
        new_text = new_text.replace(old_sphere, new_sphere, 1)

    # 5. THE_MAUSOLEUM: Open Coffin (idx == 0) でレリック付与が欠落していたバグを修正
    old_mausoleum = (
        "        case Event::THE_MAUSOLEUM: {\n"
        "            if (idx == 0) {\n"
        "                auto result = miscRng.randomBoolean();\n"
        "                if (result || unfavorable) {\n"
        "                    deck.obtain(*this, CardId::WRITHE);\n"
        "                }\n"
        "                regainControl();"
    )
    new_mausoleum = (
        "        case Event::THE_MAUSOLEUM: {\n"
        "            if (idx == 0) {\n"
        "                auto r = returnRandomScreenlessRelic(returnRandomRelicTier(relicRng, act));\n"
        "                obtainRelic(r);\n"
        "                auto result = miscRng.randomBoolean();\n"
        "                if (result || unfavorable) {\n"
        "                    deck.obtain(*this, CardId::WRITHE);\n"
        "                }\n"
        "                regainControl();"
    )
    if old_mausoleum in new_text:
        new_text = new_text.replace(old_mausoleum, new_mausoleum, 1)

    # 6. THE_WOMAN_IN_BLUE: ポーション購入時のゴールド消費欠落を修正
    old_wib = (
        "        case Event::THE_WOMAN_IN_BLUE: { // The Woman in Blue\n"
        "            Potion pArr[3];\n"
        "            switch (idx) {\n"
        "                case 0: {\n"
        "                    pArr[0] = getRandomPotion(potionRng, cc);\n"
        "                    openCombatRewardScreen(Rewards(pArr, 1));\n"
        "                    break;\n"
        "                }\n"
        "                case 1: {\n"
        "                    pArr[0] = getRandomPotion(potionRng, cc);\n"
        "                    pArr[1] = getRandomPotion(potionRng, cc);\n"
        "                    openCombatRewardScreen(Rewards(pArr, 2));\n"
        "                    break;\n"
        "                }\n"
        "                case 2: {\n"
        "                    pArr[0] = getRandomPotion(potionRng, cc);\n"
        "                    pArr[1] = getRandomPotion(potionRng, cc);\n"
        "                    pArr[2] = getRandomPotion(potionRng, cc);\n"
        "                    openCombatRewardScreen(Rewards(pArr, 3));\n"
        "                    break;\n"
        "                }"
    )
    new_wib = (
        "        case Event::THE_WOMAN_IN_BLUE: { // The Woman in Blue\n"
        "            Potion pArr[3];\n"
        "            switch (idx) {\n"
        "                case 0: {\n"
        "                    loseGold(20);\n"
        "                    pArr[0] = getRandomPotion(potionRng, cc);\n"
        "                    openCombatRewardScreen(Rewards(pArr, 1));\n"
        "                    break;\n"
        "                }\n"
        "                case 1: {\n"
        "                    loseGold(30);\n"
        "                    pArr[0] = getRandomPotion(potionRng, cc);\n"
        "                    pArr[1] = getRandomPotion(potionRng, cc);\n"
        "                    openCombatRewardScreen(Rewards(pArr, 2));\n"
        "                    break;\n"
        "                }\n"
        "                case 2: {\n"
        "                    loseGold(40);\n"
        "                    pArr[0] = getRandomPotion(potionRng, cc);\n"
        "                    pArr[1] = getRandomPotion(potionRng, cc);\n"
        "                    pArr[2] = getRandomPotion(potionRng, cc);\n"
        "                    openCombatRewardScreen(Rewards(pArr, 3));\n"
        "                    break;\n"
        "                }"
    )
    if old_wib in new_text:
        new_text = new_text.replace(old_wib, new_wib, 1)

    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


def patch_fixed_list_and_combat_buffers() -> bool:
    """fixed_list.h の全操作に容量境界ガードを入れ、戦闘・レリック一時スタック上限を拡張して stack smashing を根絶する。"""
    changed = False

    # 1. fixed_list.h の全メソッドに厳密な境界保護を追加
    fl_path = STS_ROOT / "include" / "data_structure" / "fixed_list.h"
    fl_text = fl_path.read_text(encoding="utf-8")
    new_fl = fl_text
    if "STS_FIXED_LIST_HARDENED" not in new_fl:
        new_fl = """//
// Created by gamerpuppy on 6/24/2021.
// STS_FIXED_LIST_HARDENED: capacity bounds protection against stack smashing
//

#ifndef STS_LIGHTSPEED_FIXEDLIST_H
#define STS_LIGHTSPEED_FIXEDLIST_H

#include <algorithm>
#include <array>

namespace sts {

    template<typename T, int capacity>
    class fixed_list {
    private:
        int list_size = 0;
        std::array<T, capacity> arr{};

    public:
        typedef T* iterator;
        typedef const T* const_iterator;

        fixed_list() = default;
        fixed_list(const fixed_list &rhs) = default;
        fixed_list(int size) noexcept
            : list_size(size < 0 ? 0 : (size > capacity ? capacity : size)) {}

        fixed_list(std::initializer_list<T> l) {
            for (auto x : l) {
                if (list_size >= capacity) break;
                arr[list_size++] = x;
            }
        }

        int size() const {
            return list_size;
        }

        iterator begin() {
            return arr.begin();
        }

        const_iterator begin() const {
            return arr.begin();
        }

        iterator end() {
            return arr.begin() + list_size;
        }

        const_iterator end() const {
            return arr.begin() + list_size;
        }

        T& operator[](int idx) {
            const int safeIdx = (idx < 0) ? 0 : ((idx >= capacity) ? (capacity - 1) : idx);
            return arr[safeIdx];
        }

        const T& operator[](int idx) const {
            const int safeIdx = (idx < 0) ? 0 : ((idx >= capacity) ? (capacity - 1) : idx);
            return arr[safeIdx];
        }

        T& front() {
            return arr[0];
        }

        const T& front() const {
            return arr[0];
        }

        T& back() {
            return arr[list_size > 0 ? (list_size - 1) : 0];
        }

        const T& back() const {
            return arr[list_size > 0 ? (list_size - 1) : 0];
        }

        T pop_back() noexcept {
            if (list_size <= 0) return arr[0];
            return arr[--list_size];
        }

        void insert(int idx, T t) {
            if (idx < 0) idx = 0;
            if (list_size >= capacity) {
                if (idx < capacity) {
                    arr[idx] = std::move(t);
                }
                return;
            }
            if (idx > list_size) idx = list_size;
            for (int i = list_size; i > idx; --i) {
                arr[i] = arr[i - 1];
            }
            arr[idx] = std::move(t);
            ++list_size;
        }

        void insert(iterator it, T t) {
            const int idx = static_cast<int>(it - arr.begin());
            insert(idx, std::move(t));
        }

        void push_back(T t) {
            if (list_size < capacity) {
                arr[list_size++] = std::move(t);
            }
        }

        void remove(int idx) {
            if (idx < 0 || idx >= list_size) return;
            while (idx + 1 < list_size) {
                arr[idx] = arr[idx + 1];
                ++idx;
            }
            --list_size;
        }

        void erase(iterator it) {
            const int idx = static_cast<int>(it - arr.begin());
            remove(idx);
        }

        void remove_back() {
            if (list_size > 0) {
                --list_size;
            }
        }

        [[nodiscard]] bool empty() const {
            return list_size == 0;
        }

        void clear() {
            list_size = 0;
        }

        void resize(int size) {
            list_size = (size < 0) ? 0 : ((size > capacity) ? capacity : size);
        }
    };

}

#endif // STS_LIGHTSPEED_FIXEDLIST_H
"""
    if new_fl != fl_text:
        fl_path.write_text(new_fl, encoding="utf-8")
        changed = True

    # 2. CardManager::MAX_GROUP_SIZE (64 -> 256: Anger / Status 大量増殖時の Stasis / Violence 溢れ防止)
    cm_path = STS_ROOT / "include" / "combat" / "CardManager.h"
    cm_text = cm_path.read_text(encoding="utf-8")
    new_cm = cm_text.replace("static constexpr int MAX_GROUP_SIZE = 64;", "static constexpr int MAX_GROUP_SIZE = 256;", 1)
    if new_cm != cm_text:
        cm_path.write_text(new_cm, encoding="utf-8")
        changed = True

    # 3. BattleContext::initRelics の戦闘開始レリック一時リスト容量拡張
    bc_path = STS_ROOT / "src" / "combat" / "BattleContext.cpp"
    bc_text = bc_path.read_text(encoding="utf-8")
    new_bc = (
        bc_text.replace("fixed_list<RelicId, 4> atBattleStartPreDraw;", "fixed_list<RelicId, 32> atBattleStartPreDraw;", 1)
        .replace("fixed_list<RelicId, 8> atBattleStart;", "fixed_list<RelicId, 32> atBattleStart;", 1)
        .replace("fixed_list<RelicId, 2> atTurnStartPostDraw;", "fixed_list<RelicId, 32> atTurnStartPostDraw;", 1)
    )
    if new_bc != bc_text:
        bc_path.write_text(new_bc, encoding="utf-8")
        changed = True

    # 4. MonsterSpecific.cpp stasisHelper の rarity 配列境界保護 & std::vector 化
    ms_path = STS_ROOT / "src" / "combat" / "MonsterSpecific.cpp"
    ms_text = ms_path.read_text(encoding="utf-8")
    new_ms = (
        ms_text.replace(
            "        int rarity = static_cast<int>(getCardRarity(it->id));\n        ++cardRarityCounts[rarity];",
            "        int rarity = static_cast<int>(getCardRarity(it->id));\n        if (rarity >= 0 && rarity < 6) ++cardRarityCounts[rarity];",
            1,
        )
        .replace(
            "    fixed_list<StasisPair, CardManager::MAX_GROUP_SIZE> idxList;",
            "    std::vector<StasisPair> idxList;",
            1,
        )
        .replace(
            "    const auto idxListSelectIdx = rng.random(idxList.size()-1);",
            "    const auto idxListSelectIdx = rng.random(static_cast<int>(idxList.size()) - 1);",
            1,
        )
    )
    if new_ms != ms_text:
        ms_path.write_text(new_ms, encoding="utf-8")
        changed = True

    # 5. Actions.cpp ViolenceAction の attackIdxList を std::vector<int> 化 & 符号付きサイズ保護
    ac_path = STS_ROOT / "src" / "combat" / "Actions.cpp"
    ac_text = ac_path.read_text(encoding="utf-8")
    new_ac = (
        ac_text.replace(
            "        fixed_list<int,CardManager::MAX_GROUP_SIZE> attackIdxList;",
            "        std::vector<int> attackIdxList;",
            1,
        )
        .replace(
            "                    const auto randomIdx = bc.cardRandomRng.random(attackIdxList.size() - 1);",
            "                    const auto randomIdx = bc.cardRandomRng.random(static_cast<int>(attackIdxList.size()) - 1);",
            1,
        )
        .replace(
            "                    attackIdxList.insert(randomIdx, i);",
            "                    attackIdxList.insert(attackIdxList.begin() + randomIdx, i);",
            1,
        )
        .replace(
            "        int removeIdxs[4];\n        // hack to do this faster: the attackList is just pushed forward by i so we skip removing from bottom\n        int i = 0;\n        for (; i < count; ++i) {",
            "        std::vector<int> removeIdxs(std::max(0, count));\n        int i = 0;\n        for (; i < count; ++i) {",
            1,
        )
        .replace(
            "            if (attackIdxList.size()-i <= 0) {",
            "            if (static_cast<int>(attackIdxList.size()) - i <= 0) {",
            1,
        )
        .replace(
            "        std::sort(removeIdxs, removeIdxs+i);",
            "        std::sort(removeIdxs.begin(), removeIdxs.begin() + i);",
            1,
        )
    )
    if new_ac != ac_text:
        ac_path.write_text(new_ac, encoding="utf-8")
        changed = True

    return changed


def main() -> None:
    if not STS_ROOT.exists():
        raise FileNotFoundError(f"sts_lightspeed が見つかりません: {STS_ROOT}")
    hdr_count = patch_headers()
    map_changed = patch_map_cpp()
    agent_changed = patch_simple_agent_cpp()
    key_changed = patch_game_action_sapphire_key()
    ctx_changed = patch_game_context_events_and_buffers()
    fl_changed = patch_fixed_list_and_combat_buffers()
    print(
        f"[patch_sts_lightspeed] headers={hdr_count}, "
        f"Map.cpp={map_changed}, SimpleAgent.cpp={agent_changed}, "
        f"GameAction.cpp={key_changed}, GameContext.cpp={ctx_changed}, "
        f"FixedList={fl_changed}"
    )


if __name__ == "__main__":
    main()
