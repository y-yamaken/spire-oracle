"""SpireNet / AlphaDefect 型 PPO アーキテクチャ一式の単体テスト。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spire_ai import spire_core
from spire_ai.bridge.comm_parser import CommAction
from spire_ai.ppo import (
    GumbelAlphaZeroTrainer,
    GumbelReplayBuffer,
    GumbelSearchParams,
    HybridTeacherDistiller,
    PPOTrainConfig,
    PPOTrainer,
    PolicyAgentConfig,
    PolicyModelConfig,
    SpirePolicyAgent,
    SpirePolicyNet,
    collect_gumbel_selfplay,
    collect_rollout,
    compute_macro_micro_gae,
    encode_comm_public_frame,
    evaluate_gumbel_fixed_panel,
    hl_gauss_loss,
    hl_gauss_probs,
    load_policy_checkpoint,
    obs_to_tensors,
    save_policy_checkpoint,
)


def test_batch_spire_env_non_leakage_and_seed_isolation() -> None:
    """公開モードで未公開山札順が一切リークせず、かつ評価シード帯が完全除外されることを検証する。"""
    benv = spire_core.BatchSpireEnv(
        num_envs=16,
        start_seed=123456,
        ascension_schedule=[0, 20],
        target_heart=True,
        num_threads=4,
    )
    obs_pub = benv.observe(include_privileged=False)
    assert np.all(obs_pub["priv_draw_order"] == -1)
    assert np.all(obs_pub["act_mask"].sum(axis=1) >= 1)

    for _ in range(40):
        seeds = obs_pub["seed"]
        for s in seeds:
            assert not (500 <= int(s) < 900), f"Validation seed leaked into training: {s}"
            assert not (3000 <= int(s) < 5000), f"Unseen test seed leaked into training: {s}"
        acts = [int(np.flatnonzero(obs_pub["act_mask"][i])[0]) for i in range(16)]
        res = benv.step(acts, include_privileged=False)
        obs_pub = res["obs"]
        assert np.all(obs_pub["priv_draw_order"] == -1)


def test_draw_pile_order_invariance_in_public_actor() -> None:
    """山札をシャッフル決定化しても公開フレームおよび Actor ロジットが不変であることを検証する。"""
    env = spire_core.SpireEnv("IRONCLAD", 4002, 20)
    guard = 0
    while not env.is_in_battle() and not env.is_done() and guard < 20:
        env.step(0)
        guard += 1
    assert env.is_in_battle()

    env2 = env.clone()
    env2.determinize_battle(99991)

    f1 = env.encode_policy_frame(target_heart=True, include_privileged=False)
    f2 = env2.encode_policy_frame(target_heart=True, include_privileged=False)
    assert np.array_equal(f1["card_ids"], f2["card_ids"])
    assert np.array_equal(f1["card_zones"], f2["card_zones"])

    net = SpirePolicyNet(PolicyModelConfig.preset("tiny")).eval()
    with torch.no_grad():
        o1 = net(obs_to_tensors(f1, "cpu", include_privileged=False))
        o2 = net(obs_to_tensors(f2, "cpu", include_privileged=False))
    assert torch.allclose(o1["logits"], o2["logits"], atol=1e-6)


def test_asymmetric_critic_gradient_isolation_and_hl_gauss() -> None:
    """非対称山札順 Critic の勾配が Actor 幹へ一切漏れないことと HL-Gauss 期待値整合性を検証する。"""
    benv = spire_core.BatchSpireEnv(num_envs=8, start_seed=500000, num_threads=2)
    obs = benv.observe(include_privileged=True)
    batch = obs_to_tensors(obs, "cpu", include_privileged=True)

    cfg = PolicyModelConfig.preset("tiny")
    net = SpirePolicyNet(cfg)
    net.zero_grad()
    out = net.forward_with_critic(batch)
    out["critic_v_comp"].sum().backward()

    for name, p in net.named_parameters():
        if name.startswith("asymmetric_critic."):
            continue
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0, f"Gradient leaked to {name}"

    targets = torch.tensor([-0.2, 0.0, 0.5, 1.0, 1.4], dtype=torch.float32)
    probs = hl_gauss_probs(targets, vmin=cfg.value_vmin, vmax=cfg.value_vmax, num_bins=cfg.value_bins, sigma=cfg.value_sigma)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(targets), atol=1e-5)
    exp_vals = (probs * net.value_bin_centers.unsqueeze(0)).sum(dim=-1)
    assert torch.allclose(exp_vals, targets, atol=0.05)

    loss = hl_gauss_loss(torch.zeros((5, cfg.value_bins)), targets)
    assert torch.isfinite(loss) and float(loss) > 0.0


def test_macro_micro_split_gae_preserves_credit_across_long_combat() -> None:
    """途中に長い戦闘ステップが挟まってもマクロ意思決定へ λ 希釈なく報酬が伝播することを検証する。"""
    # Step 0: 非戦闘マクロ (cid=-1)
    # Steps 1..20: 20手の戦闘 (cid=0), 最終手 Step 20 でエリート撃破報酬 +0.5
    # Step 21: 非戦闘マクロ (cid=-1), done=False, V=0
    t_len = 22
    rewards = np.zeros((t_len, 1, 3), dtype=np.float32)
    rewards[20, 0, 1] = 0.50
    v_comp = np.zeros((t_len, 1, 3), dtype=np.float32)
    boot_v = np.zeros((1, 3), dtype=np.float32)
    dones = np.zeros((t_len, 1), dtype=bool)
    in_combat = np.ones((t_len, 1), dtype=bool)
    combat_id = np.zeros((t_len, 1), dtype=np.int32)
    in_combat[0, 0] = False
    combat_id[0, 0] = -1
    in_combat[21, 0] = False
    combat_id[21, 0] = -1

    adv_c, ret_c, _, _ = compute_macro_micro_gae(
        rewards_comp=rewards,
        v_comp=v_comp,
        bootstrap_v_comp=boot_v,
        dones=dones,
        in_combat=in_combat,
        combat_id=combat_id,
        bootstrap_in_combat=np.array([False]),
        bootstrap_combat_id=np.array([-1], dtype=np.int32),
        gamma_macro=1.0,
        lam_macro=0.5,
        gamma_micro=1.0,
        lam_micro=0.5,
        normalize_by_domain=False,
    )
    # 従来の一律 GAE (lam=0.5) なら 20 手先で 0.5 * (0.5^20) ≈ 4.7e-7 に消滅するが、
    # Semi-MDP Macro/Micro 分離 GAE では Step 0 -> Step 21 の 1 マクロ遷移報酬として 0.5 がそのまま届く！
    assert np.isclose(ret_c[0, 0, 1], 0.50, atol=1e-5)


def test_kickstart_and_ppo_end_to_end_cycle_and_agent(tmp_path: Path) -> None:
    """Kickstart 1周 -> PPO 1周 -> チェックポイント保存復元 -> SpirePolicyAgent & CommFrame を一貫検証する。"""
    benv = spire_core.BatchSpireEnv(num_envs=4, start_seed=600000, num_threads=2)
    model = SpirePolicyNet(PolicyModelConfig.preset("tiny"))
    trainer = PPOTrainer(
        model=model,
        device="cpu",
        config=PPOTrainConfig(
            lr=5e-4,
            minibatch_size=16,
            kickstart_epochs=1,
            ppo_epochs=2,
            use_amp=False,
            enable_gpu_guard=False,
        ),
    )
    distiller = HybridTeacherDistiller(oracle_evaluator=None, combat_det=1, elite_det=1, boss_det=1, intra_beam=8, inter_beam=2)
    rng = np.random.default_rng(7)

    r_ks, obs = collect_rollout(benv, trainer.model, "cpu", num_steps=12, teacher_fn=distiller, teacher_exec_prob=0.5, rng=rng)
    ks_metrics = trainer.update_kickstart(r_ks, rng=rng)
    assert np.isfinite(ks_metrics["kd_loss"]) and np.isfinite(ks_metrics["val_loss"])

    trainer.freeze_kickstart_reference()
    r_ppo, _ = collect_rollout(benv, trainer.model, "cpu", num_steps=12, curr_obs=obs, rng=rng)
    ppo_metrics = trainer.update_ppo(r_ppo, kl_anchor_coef=0.05, rng=rng)
    assert np.isfinite(ppo_metrics["policy_loss"]) and ppo_metrics["epochs_ran"] >= 1.0

    ckpt_path = tmp_path / "policy_test.pt"
    save_policy_checkpoint(ckpt_path, trainer.model, ema=trainer.ema, optimizer=trainer.optimizer, step=trainer.global_env_steps)
    loaded, _ = load_policy_checkpoint(ckpt_path, device="cpu", use_ema=True)

    agent = SpirePolicyAgent(loaded, device="cpu", config=PolicyAgentConfig(mode="pure_policy", target_heart=True))
    summary = agent.play_run(seed=500, ascension=0)
    assert summary.outcome in ("VICTORY", "LOSS") and summary.floor_num >= 1

    # 実機 CommFrame 推論テスト
    comm_state = {
        "in_battle": True,
        "screen_state": "BATTLE",
        "ascension": 20,
        "act": 1,
        "floor_num": 3,
        "cur_hp": 64,
        "max_hp": 75,
        "gold": 132,
        "deck": [{"id": 25, "name": "Bash", "upgraded": False, "type": 0, "rarity": 3}],
        "relics": [{"id": 18, "name": "Burning Blood", "data": 0}],
        "potions": [],
        "battle": {
            "turn": 1,
            "energy": 3,
            "energy_per_turn": 3,
            "block": 0,
            "total_incoming_damage": 8,
            "hand": [{"id": 25, "name": "Bash", "upgraded": False, "cost_for_turn": 2, "type": 0}],
            "draw_pile": [],
            "discard_pile": [],
            "exhaust_pile": [],
            "monsters": [{"id": 35, "name": "Louse", "cur_hp": 11, "max_hp": 17, "block": 0, "alive": True, "is_attacking": True, "intent_damage": 8, "intent_hits": 1}],
        },
    }
    comm_actions = [
        CommAction(index=0, command="PLAY 1 0", kind="PLAY", label="Play Bash -> Louse", meta={"card_index": 1, "target_index": 0}),
        CommAction(index=1, command="END", kind="END", label="End Turn", meta={}),
    ]
    c_pred = agent.evaluate_comm_frame(comm_state, comm_actions)
    assert np.isclose(c_pred["probs"][:2].sum(), 1.0, atol=1e-4)
    assert encode_comm_public_frame(comm_state, comm_actions)["priv_draw_order"].max() == -1


def test_gumbel_alphazero_world_determinization_and_selfplay_cycle() -> None:
    """ワールド決定化の公開状態保持と BatchGumbelEnv による自己対戦・学習・固定パネル評価を検証する。"""
    e1 = spire_core.SpireEnv("IRONCLAD", 4002, 20)
    f_before = e1.encode_policy_frame(target_heart=True, include_privileged=False)
    e2 = e1.clone()
    e2.determinize_world(888888)
    f_after = e2.encode_policy_frame(target_heart=True, include_privileged=False)
    assert np.array_equal(f_before["global_feats"], f_after["global_feats"])
    assert np.array_equal(f_before["boss_id"], f_after["boss_id"])

    model = SpirePolicyNet(PolicyModelConfig.preset("tiny"))
    trainer = GumbelAlphaZeroTrainer(model=model, device="cpu", lr=3e-4)
    genv = spire_core.BatchGumbelEnv(num_envs=4, start_seed=700000, num_threads=2)
    params = GumbelSearchParams(num_sims=6, num_worlds=2, max_depth=3, wave_size=2, temperature=0.2)

    tracker = spire_ai_tracker = None
    from spire_ai.ppo import PersistentEpisodeTracker

    spire_ai_tracker = PersistentEpisodeTracker(num_envs=4, gamma=0.9998)
    replay = GumbelReplayBuffer(max_chunks=4)
    total_decisions = 0
    total_leaves = 0
    for round_idx in range(12):
        chunk, elites, sp_stats = collect_gumbel_selfplay(
            genv=genv,
            search_model=trainer.ema.shadow,
            learner_model=trainer.model,
            device="cpu",
            num_steps=16,
            params=params,
            base_seed=111 + round_idx * 97,
            tracker=spire_ai_tracker,
        )
        total_decisions += int(sp_stats["decisions"])
        total_leaves += int(sp_stats["mcts_leaves"])
        if chunk is not None:
            assert np.allclose(chunk["improved_probs"].sum(axis=1), 1.0, atol=1e-4)
            replay.add_chunk(chunk, elites)
        if replay.total_samples >= 16:
            break

    assert total_decisions >= 64 and total_leaves > 0
    assert replay.total_samples >= 16
    tr_stats = trainer.train_steps(replay, num_updates=2, batch_size=8, min_replay_samples=16)
    assert np.isfinite(tr_stats["pi_loss"]) and np.isfinite(tr_stats["val_loss"])
    assert tr_stats["pi_loss"] > 0.0

    panel_res = evaluate_gumbel_fixed_panel(
        model=trainer.ema.shadow,
        device="cpu",
        a0_seeds=[500, 501],
        a20_seeds=[800, 801],
        num_sims=4,
        num_worlds=2,
        max_depth=3,
        wave_size=2,
        num_threads=2,
    )
    assert panel_res["a0_runs"] == 2 and panel_res["a20_runs"] == 2

