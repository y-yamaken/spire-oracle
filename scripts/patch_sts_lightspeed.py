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
    """宝箱でレリック取得後に青鍵が消えず二重取りできてしまう off-by-one バグを修正する。"""
    path = STS_ROOT / "src" / "sim" / "search" / "GameAction.cpp"
    text = path.read_text(encoding="utf-8")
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
    if old_block in text:
        path.write_text(text.replace(old_block, new_block, 1), encoding="utf-8")
        return True
    return False


def main() -> None:
    if not STS_ROOT.exists():
        raise FileNotFoundError(f"sts_lightspeed が見つかりません: {STS_ROOT}")
    hdr_count = patch_headers()
    map_changed = patch_map_cpp()
    agent_changed = patch_simple_agent_cpp()
    key_changed = patch_game_action_sapphire_key()
    print(
        f"[patch_sts_lightspeed] headers={hdr_count}, "
        f"Map.cpp={map_changed}, SimpleAgent.cpp={agent_changed}, "
        f"GameAction.cpp={key_changed}"
    )


if __name__ == "__main__":
    main()
