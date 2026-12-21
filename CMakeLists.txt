cmake_minimum_required(VERSION 3.20)
project(
    spire_ai_core
    VERSION 0.1.0
    DESCRIPTION "Slay the Spire ハイブリッド AI 向け高速 C++ シミュレーター拡張"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Python と pybind11 の検出（.venv の pybind11 を優先）
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(STS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sts_lightspeed")
file(GLOB_RECURSE STS_SOURCES CONFIGURE_DEPENDS "${STS_ROOT}/src/*.cpp")

# sts_lightspeed のコアを静的ライブラリ化（将来の C++ 探索エンジン拡張でも再利用）
add_library(sts_lightspeed_core STATIC ${STS_SOURCES})
target_include_directories(sts_lightspeed_core BEFORE PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/compat"
)
target_include_directories(sts_lightspeed_core PUBLIC
    "${STS_ROOT}/include"
    "${STS_ROOT}/json/single_include"
    "${STS_ROOT}/json/include"
)

if (MSVC)
    target_compile_options(sts_lightspeed_core PUBLIC
        /O2 /utf-8 /EHsc /W2
        /wd4068 /wd4099 /wd4244 /wd4267 /wd4293 /wd4305 /wd4805 /wd4996
    )
    target_compile_definitions(sts_lightspeed_core PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(sts_lightspeed_core PUBLIC -O3 -Wno-shift-count-overflow)
endif()

# Python 拡張モジュール spire_core（インクルード順は sts_lightspeed_core の PUBLIC 定義を継承）
pybind11_add_module(spire_core cpp/spire_core.cpp)
target_link_libraries(spire_core PRIVATE sts_lightspeed_core)

# 生成された .pyd / .so を src/spire_ai 直下に出力してそのまま import 可能にする
set_target_properties(spire_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/spire_ai"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/spire_ai"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/src/spire_ai"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/src/spire_ai"
)
