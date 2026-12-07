"""spire_core の動作確認とスループット計測スクリプト。"""

from __future__ import annotations

import random
import time

from spire_ai import SpireEnvironment


def benchmark_cpp_rollouts(num_runs: int = 200, ascension: int = 0) -> None:
    """C++ ネイティブのランダムプレイアウト速度を計測する。"""
    t0 = time.perf_counter()
    total_steps = 0
    max_floor = 0
    victories = 0

    for seed in range(1, num_runs + 1):
        env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=ascension)
        res = env.rollout_random(rng_seed=seed * 17 + 1, max_steps=50000)
        total_steps += int(res["steps"])
        max_floor = max(max_floor, int(res["floor_num"]))
        if res["outcome"] == "VICTORY":
            victories += 1

    elapsed = time.perf_counter() - t0
    print(
        f"[C++ Rollout A{ascension:02d}] {num_runs} runs | {total_steps:,} steps | "
        f"{elapsed:.3f}s | {total_steps / elapsed:,.0f} steps/sec | "
        f"{num_runs / elapsed:,.1f} runs/sec | max_floor={max_floor} | wins={victories}"
    )


def benchmark_python_loop(num_runs: int = 30, ascension: int = 0) -> None:
    """Python 側ループ（合法手列挙＋ステップ実行）の速度を計測する。"""
    rng = random.Random(123)
    t0 = time.perf_counter()
    total_steps = 0
    max_floor = 0

    for seed in range(1, num_runs + 1):
        env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=ascension)
        while not env.is_done and env.steps < 20000:
            n = env.num_legal_actions()
            if n <= 0:
                break
            env.step(rng.randrange(n))
            total_steps += 1
        max_floor = max(max_floor, env.floor_num)

    elapsed = time.perf_counter() - t0
    print(
        f"[Python Loop A{ascension:02d}] {num_runs} runs | {total_steps:,} steps | "
        f"{elapsed:.3f}s | {total_steps / elapsed:,.0f} steps/sec | max_floor={max_floor}"
    )


def print_sample_trace(seed: int = 42, max_steps: int = 15) -> None:
    """人間可読な行動ラベルと状態遷移のサンプルを表示する。"""
    print(f"\n=== サンプル実行トレース (IRONCLAD A20, seed={seed}) ===")
    env = SpireEnvironment(character="IRONCLAD", seed=seed, ascension=20)
    rng = random.Random(seed)
    for step_idx in range(max_steps):
        if env.is_done:
            break
        actions = env.get_legal_actions()
        chosen = rng.choice(actions)
        mode = f"BATTLE T{env.turn}" if env.is_in_battle else env.screen_state
        print(
            f"  Step {step_idx:02d} | F{env.floor_num:02d} HP {env.cur_hp}/{env.max_hp} | "
            f"{mode:18s} | 合法手 {len(actions):2d}件 -> [{chosen.index}] {chosen.label}"
        )
        env.step(chosen.index)


if __name__ == "__main__":
    benchmark_cpp_rollouts(num_runs=200, ascension=0)
    benchmark_cpp_rollouts(num_runs=200, ascension=20)
    benchmark_python_loop(num_runs=30, ascension=0)
    print_sample_trace(seed=42, max_steps=15)
