"""SpireOracleNet・StateEncoder・OracleHybridAgent のユニットテスト。"""

from __future__ import annotations

from pathlib import Path

import torch

from spire_ai.env import SpireEnvironment
from spire_ai.neural_agent import OracleHybridAgent, OracleHybridConfig
from spire_ai.nn.encoder import StateEncoder
from spire_ai.nn.inference import OracleEvaluator, save_checkpoint
from spire_ai.nn.model import OracleModelConfig, SpireOracleNet


def test_encoder_and_model_forward_and_checkpoint(tmp_path: Path) -> None:
    """状態エンコード・順伝播・チェックポイント保存復元が一貫して動くこと。"""
    env = SpireEnvironment("IRONCLAD", seed=42, ascension=20)
    enc = StateEncoder()
    s0 = enc.encode(env.get_state())
    batch = enc.collate([s0, s0])

    net = SpireOracleNet(OracleModelConfig(d_model=64, nhead=4, num_layers=2, dim_feedforward=128))
    t_batch = {k: torch.from_numpy(v) for k, v in batch.items()}
    out = net(**t_batch)

    assert out["win_prob"].shape == (2,)
    assert out["floor_progress"].shape == (2,)
    assert out["battle_hp_ratio"].shape == (2,)
    assert torch.all((out["win_prob"] >= 0.0) & (out["win_prob"] <= 1.0))

    ckpt_path = save_checkpoint(tmp_path / "test_oracle.pt", net, metrics={"val_loss": 0.5}, epoch=1)
    evaluator = OracleEvaluator.from_checkpoint(ckpt_path, device="cpu")
    pred = evaluator.evaluate_state(env.get_state())
    assert 0.0 <= pred.win_prob <= 1.0
    assert 0.0 <= pred.expected_floor <= 56.0
    assert 0.0 <= pred.battle_hp_ratio <= 1.0


def test_oracle_hybrid_agent_macro_and_battle_step() -> None:
    """OracleHybridAgent が Afterstate 推論付きでマクロ・戦闘の両ステップを実行できること。"""
    net = SpireOracleNet(OracleModelConfig(d_model=64, nhead=4, num_layers=2, dim_feedforward=128))
    evaluator = OracleEvaluator(model=net, device="cpu")
    cfg = OracleHybridConfig(
        determinizations=2,
        boss_determinizations=2,
        lookahead_turns=1,
        boss_lookahead_turns=1,
        intra_turn_beam=8,
        inter_turn_beam=2,
        record_trace=True,
    )
    agent = OracleHybridAgent(evaluator=evaluator, config=cfg)
    env = SpireEnvironment("IRONCLAD", seed=123, ascension=0)

    saw_macro_nn = False
    saw_battle = False
    for step in range(40):
        if env.is_done:
            break
        idx, rec = agent.choose_action(env, step_seed=step + 1)
        assert rec is not None
        if rec.phase == "BATTLE":
            saw_battle = True
        elif "NN勝率" in rec.reason:
            saw_macro_nn = True
        env.step(idx)

    assert saw_macro_nn
    assert saw_battle


def test_v3_features_map_afterstate_and_v2_backward_compat(tmp_path: Path) -> None:
    """v3 エンコーダ（ボス・ポーション・5ゾーン・マップ特徴）と旧 v2 チェックポイント互換が両立すること。"""
    env = SpireEnvironment("IRONCLAD", seed=77, ascension=20)
    # F0 ネオーを抜けて MAP_SCREEN まで進める
    for _ in range(10):
        if env.screen_state == "MAP_SCREEN" or env.is_done:
            break
        env.step(0)
    assert env.screen_state == "MAP_SCREEN"

    st_map = env.get_state()
    enc_v3 = StateEncoder(version=3)
    e3 = enc_v3.encode(st_map)
    assert e3.global_feats.shape == (48,)
    assert e3.card_ids.shape == (64,)
    assert e3.boss_id is not None
    assert e3.potion_ids is not None and e3.potion_ids.shape == (5,)

    # 旧 v2 形式（arch_version キー無し）のチェックポイントが互換ロードできること
    net_v2 = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=2))
    v2_ckpt = tmp_path / "legacy_v2.pt"
    legacy_cfg = net_v2.config.to_dict()
    legacy_cfg.pop("arch_version")
    torch.save({"epoch": 1, "model_config": legacy_cfg, "model_state_dict": net_v2.state_dict(), "metrics": {}}, v2_ckpt)

    ev_v2 = OracleEvaluator.from_checkpoint(v2_ckpt, device="cpu")
    assert ev_v2.encoder.version == 2
    p2 = ev_v2.evaluate_state(st_map)
    assert 0.0 <= p2.win_prob <= 1.0

    # v3 モデルでは nn_map_weight > 0 / nn_battle_bonus > 0 指定時に MAP_SCREEN でも戦闘でも NN 評価が効くこと
    net_v3 = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=3))
    ev_v3 = OracleEvaluator(net_v3, device="cpu")
    agent_v3 = OracleHybridAgent(
        evaluator=ev_v3,
        config=OracleHybridConfig(nn_map_weight=0.35, nn_battle_bonus=35.0, record_trace=True),
    )
    _, rec_map = agent_v3.choose_action(env, step_seed=1)
    assert rec_map is not None
    if len(env.get_legal_actions()) > 1:
        assert "NN勝率" in rec_map.reason

    # 戦闘 Afterstate 価値（継続中・勝利確定・敗北確定）と自己対戦でのターン途中 Afterstate 収集が一貫動作すること
    pred = ev_v3.evaluate_state(st_map)
    v_win = pred.battle_value_for_afterstate({"in_battle": False, "outcome": "VICTORY", "cur_hp": 60, "max_hp": 80})
    v_loss = pred.battle_value_for_afterstate({"in_battle": False, "outcome": "LOSS", "cur_hp": 0, "max_hp": 80})
    assert v_win > v_loss

    from spire_ai.rl.self_play import SelfPlayConfig, run_self_play_batch

    sp_samples, _, _, sp_bhp, sp_bmask, _, sp_stats = run_self_play_batch(
        SelfPlayConfig(num_runs=2, workers=2, ascension_schedule=(0, 20), det=2, elite_det=2, boss_det=2),
        evaluator=ev_v3,
        verbose=False,
    )
    assert sp_stats["runs"] == 2
    assert len(sp_samples) == len(sp_bhp) == len(sp_bmask)
    assert sum(sp_bmask) > 0


def test_soft_span_blend_ranking_loss_and_rollout_td(tmp_path: Path) -> None:
    """ソフトスパン正規化ブレンド・条件付きランキング損失・2フロア先読みロールアウト・TD(λ)が一貫動作すること。"""
    from spire_ai.nn.inference import blend_macro_scores
    from spire_ai.rl.replay_buffer import ReplayBuffer
    from spire_ai.rl.self_play import SelfPlayConfig, run_self_play_batch
    from spire_ai.rl.trainer import TrainConfig, train_from_buffer

    # 1. ヒューリスティックが僅差 (0.2点差) でも NN が明確差 (4.0点差) を出していれば NN の最善手が勝つこと
    blended = blend_macro_scores(
        nn_values=[24.0, 20.0],
        heur_values=[50.0, 50.2],
        w_nn=0.65,
        nn_tau=3.5,
        heur_tau=25.0,
    )
    assert blended[0] > blended[1]

    # 2. 2フロア先読みロールアウト + TD(λ) 付き自己対戦からバッファ保存・ランキング損失付き学習が通ること
    net = SpireOracleNet(OracleModelConfig(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, arch_version=3))
    ev = OracleEvaluator(net, device="cpu")
    samples, win, fl, bhp, bmask, rids, stats = run_self_play_batch(
        SelfPlayConfig(
            num_runs=3,
            workers=2,
            ascension_schedule=(0, 20, 20),
            rollout_floors=2,
            max_rollouts_per_run=2,
            td_lambda=0.80,
            det=1,
            elite_det=1,
            boss_det=1,
            intra_beam=6,
            inter_beam=2,
        ),
        evaluator=ev,
        verbose=False,
    )
    assert stats["runs"] == 3
    assert len(samples) == len(win) == len(fl)
    assert all(0.0 <= w <= 1.0 for w in win)
    assert all(0.0 <= f <= 1.0 for f in fl)

    buf = ReplayBuffer(tmp_path / "buf", max_generations=4, max_samples=50_000)
    buf.add_generation(1, samples, win, fl, bhp, bmask, rids)
    merged, _ = buf.load_merged()

    out_ckpt = tmp_path / "trained.pt"
    metrics = train_from_buffer(
        arrays=merged,
        out_checkpoint=out_ckpt,
        cfg=TrainConfig(
            epochs=2,
            batch_size=32,
            ranking_weight=1.2,
            advantage_weighting=True,
            use_gpu_guard=False,
            device="cpu",
        ),
        verbose=False,
    )
    assert out_ckpt.exists()
    assert "val_rank_acc" in metrics

    # 3. elite_pool_only 取り込み + min_win_ratio 比例補完で勝率が目標比率へ自動調整されること
    buf2 = ReplayBuffer(tmp_path / "buf_ratio", max_generations=4, max_samples=50_000, min_win_ratio=0.40)
    win_ones = [1.0] * len(samples)
    fl_ones = [1.0] * len(samples)
    buf2.add_generation(99, samples, win_ones, fl_ones, bhp, bmask, [900 + r for r in rids])
    elite_src = buf2.shard_path(99)

    buf3 = ReplayBuffer(tmp_path / "buf_main", max_generations=4, max_samples=50_000, min_win_ratio=0.35)
    buf3.import_external_npz(elite_src, elite_pool_only=True)
    assert buf3.list_shards() == []
    buf3.add_generation(1, samples, [0.0] * len(samples), fl, bhp, bmask, rids)
    _, info3 = buf3.load_merged()
    assert info3["elite_retained_runs"] >= 1
    assert info3["sample_win_rate"] >= 0.30

    # 4. 大容量モデル (192d x 4L) と既存モデル (128d x 3L) の異種混合 Deep Value Ensemble 推論が動作すること
    large_ckpt = tmp_path / "large.pt"
    large_metrics = train_from_buffer(
        arrays=merged,
        out_checkpoint=large_ckpt,
        cfg=TrainConfig(
            epochs=2,
            batch_size=32,
            d_model=192,
            nhead=6,
            num_layers=4,
            dim_feedforward=512,
            token_mask_prob=0.10,
            max_samples_per_run_per_epoch=12,
            use_gpu_guard=False,
            device="cpu",
        ),
        verbose=False,
    )
    assert large_ckpt.exists()
    assert "val_loss" in large_metrics

    ens_spec = f"{out_ckpt}@0.4;{large_ckpt}@0.6"
    ens_ev = OracleEvaluator.from_checkpoint(ens_spec, device="cpu")
    assert len(ens_ev.models) == 2
    st_sample = SpireEnvironment("IRONCLAD", seed=7, ascension=20).get_state()
    p_ens = ens_ev.evaluate_state(st_sample)
    assert 0.0 <= p_ens.win_prob <= 1.0
    assert 0.0 <= p_ens.expected_floor <= 56.0

    # 5. 単一 .pt ファイルへの自己完結型アンサンブルバンドル保存・復元で出力が完全一致すること
    from spire_ai.nn.inference import save_ensemble_bundle

    bundle_pt = save_ensemble_bundle(ens_spec, tmp_path / "bundled_best.pt", metrics={"score": 70.0})
    bundle_ev = OracleEvaluator.from_checkpoint(bundle_pt, device="cpu")
    assert len(bundle_ev.models) == 2
    p_bundle = bundle_ev.evaluate_state(st_sample)
    assert abs(p_bundle.win_prob - p_ens.win_prob) < 1e-6
    assert abs(p_bundle.expected_floor - p_ens.expected_floor) < 1e-5

    # 6. C++ 決定化ホライゾン葉ノード出力・アクティブパワートークン・リークフリー戦闘再ランキングが一貫動作すること
    from spire_ai.nn.inference import score_combat_horizon_leaves

    b_env = SpireEnvironment("IRONCLAD", seed=101, ascension=20)
    for _ in range(25):
        if b_env.is_in_battle or b_env.is_done:
            break
        b_env.step(0)
    assert b_env.is_in_battle
    b_out = b_env.search_battle(determinizations=3, lookahead_turns=1, rng_seed=777)
    assert len(b_out.candidates) >= 1
    leaves0 = b_out.candidates[0].get_leaf_states()
    assert 1 <= len(leaves0) <= 3
    assert "cur_hp" in leaves0[0] and "outcome" in leaves0[0]

    # active_powers が zone=1 カードトークンとしてエンコードされること
    st_with_pwr = b_env.get_state()
    st_with_pwr["battle"] = dict(st_with_pwr["battle"])
    st_with_pwr["battle"]["active_powers"] = [{"id": 18, "name": "Demon Form", "amount": 3}]
    enc_p = StateEncoder(version=3, encode_active_powers=True).encode(st_with_pwr)
    assert int((enc_p.card_zones == 1).sum()) >= 1

    st_for_leaf = dict(b_env.get_state())
    st_for_leaf["battle"] = dict(st_for_leaf["battle"])
    st_for_leaf["battle"]["is_elite"] = True
    leaf_scores = score_combat_horizon_leaves(
        base_state=st_for_leaf,
        candidates=b_out.candidates,
        evaluator=bundle_ev,
        nn_battle_bonus=140.0,
        top_k=4,
    )
    for sc_b, pred_b in leaf_scores.values():
        assert sc_b >= -1e-6
        assert 0.0 <= pred_b.battle_hp_ratio <= 1.0

    # 7. C++ 連続戦闘評価重みベクトル (16次元) が初期値 1.0 で完全一致し、playout_battle とバンドル保存・復元が動作すること
    from spire_ai import spire_core

    w_names = spire_core.combat_eval_weight_names()
    w_def = spire_core.get_default_combat_eval_weights()
    assert len(w_names) == 16 and len(w_def) == 16
    assert all(abs(x - 1.0) < 1e-12 for x in w_def)

    b_out_explicit = b_env.search_battle(
        determinizations=3,
        lookahead_turns=1,
        rng_seed=777,
        eval_weights=[1.0] * 16,
    )
    assert [c.action_index for c in b_out_explicit.candidates] == [c.action_index for c in b_out.candidates]
    for c1, c2 in zip(b_out_explicit.candidates, b_out.candidates):
        assert abs(c1.mean_score - c2.mean_score) < 1e-9

    custom_w = [1.05, 1.0, 1.0, 1.1, 1.15, 1.0, 1.05, 1.05, 1.0, 1.0, 1.0, 1.1, 1.1, 1.0, 1.0, 1.0]
    play_res = b_env.playout_battle(determinizations=2, lookahead_turns=1, rng_seed=123, eval_weights=custom_w)
    assert play_res["outcome"] in ("VICTORY", "LOSS", "UNDECIDED")
    assert play_res["max_hp"] >= 1

    bundle_cw_pt = save_ensemble_bundle(
        ens_spec,
        tmp_path / "bundled_with_cw.pt",
        metrics={"score": 71.0},
        combat_eval_weights=custom_w,
    )
    bundle_cw_ev = OracleEvaluator.from_checkpoint(bundle_cw_pt, device="cpu")
    assert bundle_cw_ev.combat_eval_weights == tuple(custom_w)

    # 8. 対数オッズ集約 (pool=logit) アンサンブルおよびマルチ教師ソフトターゲット蒸留学習が動作すること
    logit_spec = f"{out_ckpt}@0.4;{large_ckpt}@0.6;pool=logit"
    logit_ev = OracleEvaluator.from_checkpoint(logit_spec, device="cpu")
    assert logit_ev.pool_mode == "logit"
    p_logit = logit_ev.evaluate_state(st_sample)
    assert 0.0 < p_logit.win_prob < 1.0

    bundle_logit_pt = save_ensemble_bundle(logit_spec, tmp_path / "bundled_logit.pt")
    bundle_logit_ev = OracleEvaluator.from_checkpoint(bundle_logit_pt, device="cpu")
    assert bundle_logit_ev.pool_mode == "logit"
    assert abs(bundle_logit_ev.evaluate_state(st_sample).win_prob - p_logit.win_prob) < 1e-6

    distill_ckpt = tmp_path / "distilled.pt"
    d_metrics = train_from_buffer(
        arrays=merged,
        out_checkpoint=distill_ckpt,
        cfg=TrainConfig(
            epochs=2,
            batch_size=32,
            distill_weight=0.35,
            use_gpu_guard=False,
            device="cpu",
        ),
        distill_teacher_path=bundle_logit_pt,
        verbose=False,
    )
    assert distill_ckpt.exists()
    assert "val_loss" in d_metrics
