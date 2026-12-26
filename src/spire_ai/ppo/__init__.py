"""SpireNet / AlphaDefect / Amber Eye 型 Actor-Critic & Gumbel AlphaZero モジュール群。"""

from spire_ai.ppo.comm_frame import encode_comm_public_frame
from spire_ai.ppo.gumbel_az import (
    GumbelAlphaZeroTrainer,
    GumbelReplayBuffer,
    GumbelSearchParams,
    PersistentEpisodeTracker,
    collect_gumbel_selfplay,
    evaluate_gumbel_fixed_panel,
    step_batched_gumbel_mcts,
)
from spire_ai.ppo.policy_agent import PolicyAgentConfig, SpirePolicyAgent
from spire_ai.ppo.policy_net import (
    AsymmetricCriticTower,
    ModelEMA,
    PolicyModelConfig,
    SpirePolicyNet,
    hl_gauss_loss,
    hl_gauss_probs,
    load_policy_checkpoint,
    obs_to_tensors,
    save_policy_checkpoint,
)
from spire_ai.ppo.ppo_trainer import HybridTeacherDistiller, PPOTrainConfig, PPOTrainer
from spire_ai.ppo.rollout import RolloutBatch, collect_rollout, compute_macro_micro_gae

__all__ = [
    "AsymmetricCriticTower",
    "GumbelAlphaZeroTrainer",
    "GumbelReplayBuffer",
    "GumbelSearchParams",
    "HybridTeacherDistiller",
    "ModelEMA",
    "PPOTrainConfig",
    "PPOTrainer",
    "PersistentEpisodeTracker",
    "PolicyAgentConfig",
    "PolicyModelConfig",
    "RolloutBatch",
    "SpirePolicyAgent",
    "SpirePolicyNet",
    "collect_gumbel_selfplay",
    "compute_macro_micro_gae",
    "encode_comm_public_frame",
    "evaluate_gumbel_fixed_panel",
    "hl_gauss_loss",
    "hl_gauss_probs",
    "load_policy_checkpoint",
    "obs_to_tensors",
    "save_policy_checkpoint",
    "step_batched_gumbel_mcts",
]
