"""SpireNet / AlphaDefect 型 Pointer-Style Actor-Critic + 非対称山札順 Critic モデル。

主な構成要素:
1. AdaLN / FiLM 条件付き Entity Set Transformer (118 トークン固定座標系)
2. Pointer-Style Policy Head (`_dispersed_gather` による CUDA backward atomicAdd 競合回避付き)
3. 51-bin HL-Gauss Distributional Value Head (`[-0.5, 2.5]`, `sigma=0.05`) + 3 補助予測ヘッド
4. 学習専用の非対称山札順 Critic (`AsymmetricCriticTower`, `.detach()` で Actor 幹へのリークを完全遮断)
5. EMA 重み管理 (`ModelEMA`, `decay=0.998`) とチェックポイント入出力
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# C++ ppo_batch_env.hpp と完全一致するトークン座標系定数
TOK_GLOBAL = 0
TOK_BOSS = 1
TOK_CARD_BASE = 2
MAX_CARDS = 64        # 2..65
TOK_RELIC_BASE = 66
MAX_RELICS = 24       # 66..89
TOK_POTION_BASE = 90
MAX_POTIONS = 5       # 90..94
TOK_MONSTER_BASE = 95
MAX_MONSTERS = 6      # 95..100
TOK_OPTION_BASE = 101
MAX_OPTIONS = 17      # 101..117
TOTAL_TOKENS = 118

MAX_ACTIONS = 64
PRIV_DRAW_K = 24

COND_DIM = 4
GLOBAL_FEAT_DIM = 64
CARD_FEAT_DIM = 16
RELIC_FEAT_DIM = 4
POTION_FEAT_DIM = 4
MONSTER_FEAT_DIM = 16
OPTION_FEAT_DIM = 20
ACT_FEAT_DIM = 8

CARD_VOCAB_SIZE = 420
CARD_ZONE_VOCAB_SIZE = 8
RELIC_VOCAB_SIZE = 220
POTION_VOCAB_SIZE = 64
MONSTER_VOCAB_SIZE = 100
BOSS_VOCAB_SIZE = 80
VERB_VOCAB_SIZE = 24


@dataclass(frozen=True)
class PolicyModelConfig:
    """SpirePolicyNet および AsymmetricCriticTower のハイパーパラメータ構成。"""

    d_model: int = 192
    nhead: int = 6
    num_layers: int = 4
    dim_feedforward: int = 768
    dropout: float = 0.0
    critic_layers: int = 2
    value_bins: int = 51
    value_vmin: float = -0.5
    value_vmax: float = 2.5
    value_sigma: float = 0.05

    @classmethod
    def preset(cls, name: str) -> "PolicyModelConfig":
        """用途別プリセット ('tiny', 'base', 'large') を返す。"""
        key = name.strip().lower()
        if key == "tiny":
            return cls(
                d_model=64,
                nhead=4,
                num_layers=2,
                dim_feedforward=256,
                critic_layers=1,
            )
        if key == "base":
            return cls(
                d_model=192,
                nhead=6,
                num_layers=4,
                dim_feedforward=768,
                critic_layers=2,
            )
        if key == "large":
            return cls(
                d_model=256,
                nhead=8,
                num_layers=5,
                dim_feedforward=1024,
                critic_layers=2,
            )
        raise ValueError(f"未知のモデルプリセットです: {name}")


def hl_gauss_probs(
    targets: torch.Tensor,
    vmin: float = -0.5,
    vmax: float = 2.5,
    num_bins: int = 51,
    sigma: float = 0.05,
) -> torch.Tensor:
    """スカラー目標値をガウス平滑化したヒストグラム確率分布 [..., num_bins] へ変換する。"""
    edges = torch.linspace(vmin, vmax, num_bins + 1, device=targets.device, dtype=torch.float32)
    clamped = targets.float().clamp(vmin, vmax).unsqueeze(-1)
    denom = max(1e-6, sigma * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf((edges - clamped) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return probs


def hl_gauss_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    vmin: float = -0.5,
    vmax: float = 2.5,
    num_bins: int = 51,
    sigma: float = 0.05,
    reduction: str = "mean",
) -> torch.Tensor:
    """51-bin HL-Gauss 分布価値ヘッドのクロスエントロピー損失を計算する。"""
    target_probs = hl_gauss_probs(targets, vmin=vmin, vmax=vmax, num_bins=num_bins, sigma=sigma)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    loss = -(target_probs * log_probs).sum(dim=-1)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def _dispersed_gather(h: torch.Tensor, tok_idx: torch.Tensor) -> torch.Tensor:
    """Pointer Head 用の高速トークン Gather。

    無効インデックス (-1) をすべて 0 に潰すと CUDA backward の atomicAdd がトークン 0 に直列集中するため、
    SpireNet と同様に無効インデックスを `arange(B*A) % T` へ均等分散させてからゼロマスクする。
    """
    bsz, num_tok, dim = h.shape
    num_act = tok_idx.shape[1]
    valid = (tok_idx >= 0) & (tok_idx < num_tok)
    alt = torch.arange(bsz * num_act, device=h.device, dtype=torch.long).view(bsz, num_act) % num_tok
    safe_idx = torch.where(valid, tok_idx.clamp(0, num_tok - 1), alt)
    expanded_idx = safe_idx.unsqueeze(-1).expand(-1, -1, dim)
    gathered = torch.gather(h, dim=1, index=expanded_idx)
    return gathered * valid.unsqueeze(-1).to(h.dtype)


class _AdaLNModulation(nn.Module):
    """条件ベクトル c から (gamma, beta) を出力して LayerNorm を FiLM 変調する層。"""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        gb = self.proj(F.silu(cond_vec)).unsqueeze(1)
        gamma, beta = gb.chunk(2, dim=-1)
        return self.norm(x) * (1.0 + gamma) + beta


class _AdaLNTransformerBlock(nn.Module):
    """AdaLN / FiLM 条件付き Pre-LN Multi-Head Self-Attention ブロック。"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.adaln1 = _AdaLNModulation(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.adaln2 = _AdaLNModulation(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h1 = self.adaln1(x, cond_vec)
        attn_out, _ = self.attn(
            h1,
            h1,
            h1,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        h2 = self.adaln2(x, cond_vec)
        x = x + self.ffn(h2)
        return x


def obs_to_tensors(
    obs: dict[str, Any],
    device: torch.device | str,
    include_privileged: bool = False,
) -> dict[str, torch.Tensor]:
    """NumPy 観測フレーム辞書を指定デバイス上の PyTorch Tensor 辞書へ変換する。"""
    dev = torch.device(device)

    def _to_long(arr: Any) -> torch.Tensor:
        t = torch.as_tensor(arr, dtype=torch.long)
        return t.to(dev, non_blocking=True)

    def _to_float(arr: Any) -> torch.Tensor:
        t = torch.as_tensor(arr, dtype=torch.float32)
        return t.to(dev, non_blocking=True)

    def _to_bool(arr: Any) -> torch.Tensor:
        t = torch.as_tensor(arr, dtype=torch.bool)
        return t.to(dev, non_blocking=True)

    out: dict[str, torch.Tensor] = {
        "cond": _to_long(obs["cond"]),
        "global_feats": _to_float(obs["global_feats"]),
        "boss_id": _to_long(obs["boss_id"]),
        "card_ids": _to_long(obs["card_ids"]),
        "card_zones": _to_long(obs["card_zones"]),
        "card_feats": _to_float(obs["card_feats"]),
        "card_mask": _to_bool(obs["card_mask"]),
        "relic_ids": _to_long(obs["relic_ids"]),
        "relic_feats": _to_float(obs["relic_feats"]),
        "relic_mask": _to_bool(obs["relic_mask"]),
        "potion_ids": _to_long(obs["potion_ids"]),
        "potion_feats": _to_float(obs["potion_feats"]),
        "potion_mask": _to_bool(obs["potion_mask"]),
        "monster_ids": _to_long(obs["monster_ids"]),
        "monster_feats": _to_float(obs["monster_feats"]),
        "monster_mask": _to_bool(obs["monster_mask"]),
        "option_feats": _to_float(obs["option_feats"]),
        "option_mask": _to_bool(obs["option_mask"]),
        "act_verbs": _to_long(obs["act_verbs"]),
        "act_src_tok": _to_long(obs["act_src_tok"]),
        "act_dst_tok": _to_long(obs["act_dst_tok"]),
        "act_feats": _to_float(obs["act_feats"]),
        "act_mask": _to_bool(obs["act_mask"]),
    }
    if include_privileged and "priv_draw_order" in obs:
        out["priv_draw_order"] = _to_long(obs["priv_draw_order"])
    return out


class AsymmetricCriticTower(nn.Module):
    """学習専用の非対称山札順 Critic。

    Actor 幹の出力 `h.detach()` と `c.detach()` に加え、山札上位 24 枚のドロー順位置埋め込みを
    該当カードトークンに注入して 3 成分価値 `(V_WIN, V_PROG, V_SURV)` を予測する。
    本番推論・評価・実機プレイでは一切呼び出されず、幹への勾配も遮断されている。
    """

    def __init__(self, cfg: PolicyModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.in_proj = nn.Linear(d, d)
        self.draw_pos_emb = nn.Embedding(PRIV_DRAW_K, d)
        self.blocks = nn.ModuleList(
            [
                _AdaLNTransformerBlock(
                    d_model=d,
                    nhead=cfg.nhead,
                    dim_feedforward=cfg.dim_feedforward,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.critic_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 3),  # [V_WIN, V_PROG, V_SURV]
        )

    def forward(
        self,
        h_detached: torch.Tensor,
        c_detached: torch.Tensor,
        token_mask: torch.Tensor,
        priv_draw_order: torch.Tensor,
    ) -> torch.Tensor:
        """非対称 3 成分価値 [B, 3] を返す。念のため内部でも .detach() を強制する。"""
        x = self.in_proj(h_detached.detach())
        c = c_detached.detach()

        bsz, num_tok, dim = x.shape
        pos_ids = torch.arange(PRIV_DRAW_K, device=x.device, dtype=torch.long)
        pos_vecs = self.draw_pos_emb(pos_ids).to(x.dtype).unsqueeze(0).expand(bsz, -1, -1)  # [B, K, D]

        valid_draw = (priv_draw_order >= TOK_CARD_BASE) & (priv_draw_order < TOK_CARD_BASE + MAX_CARDS)
        # 無効スロット (-1) はダミー位置 0 に逃がしつつ重み 0 を掛ける
        safe_tok = torch.where(valid_draw, priv_draw_order.clamp(0, num_tok - 1), torch.zeros_like(priv_draw_order))
        masked_pos_vecs = (pos_vecs * valid_draw.unsqueeze(-1).to(x.dtype)).to(x.dtype)

        delta = torch.zeros_like(x)
        delta.scatter_add_(
            dim=1,
            index=safe_tok.unsqueeze(-1).expand(-1, -1, dim),
            src=masked_pos_vecs,
        )
        x = x + delta

        pad_mask = ~token_mask
        for blk in self.blocks:
            x = blk(x, c, key_padding_mask=pad_mask)
        x = self.final_norm(x)

        # Global トークンと山札上位トークン平均を結合して 3 成分価値を出力
        h_glob = x[:, TOK_GLOBAL, :]
        top_draw = _dispersed_gather(x, priv_draw_order[:, :8])
        top_cnt = valid_draw[:, :8].sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
        h_draw = top_draw.sum(dim=1) / top_cnt
        return self.head(torch.cat([h_glob, h_draw], dim=-1))


class SpirePolicyNet(nn.Module):
    """Pointer-Style Policy + 51-bin HL-Gauss Distributional Value + 非対称 Critic 統合ネットワーク。"""

    def __init__(self, config: PolicyModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or PolicyModelConfig()
        d = self.config.d_model

        # 条件埋め込み: [asc(0..20), act(0..4), screen(0..11), target_heart(0..1)]
        self.asc_emb = nn.Embedding(24, d)
        self.act_emb = nn.Embedding(8, d)
        self.screen_emb = nn.Embedding(16, d)
        self.heart_emb = nn.Embedding(4, d)
        self.cond_mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # エンティティ種別埋め込み: [GLOBAL, BOSS, CARD, RELIC, POTION, MONSTER, OPTION]
        self.entity_type_emb = nn.Embedding(7, d)

        # 各エンティティトークナイザ
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_FEAT_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.boss_id_emb = nn.Embedding(BOSS_VOCAB_SIZE, d)

        self.card_id_emb = nn.Embedding(CARD_VOCAB_SIZE, d)
        self.card_zone_emb = nn.Embedding(CARD_ZONE_VOCAB_SIZE, d)
        self.card_feat_proj = nn.Linear(CARD_FEAT_DIM, d)

        self.relic_id_emb = nn.Embedding(RELIC_VOCAB_SIZE, d)
        self.relic_feat_proj = nn.Linear(RELIC_FEAT_DIM, d)

        self.potion_id_emb = nn.Embedding(POTION_VOCAB_SIZE, d)
        self.potion_feat_proj = nn.Linear(POTION_FEAT_DIM, d)

        self.monster_id_emb = nn.Embedding(MONSTER_VOCAB_SIZE, d)
        self.monster_feat_proj = nn.Linear(MONSTER_FEAT_DIM, d)

        self.option_proj = nn.Sequential(
            nn.Linear(OPTION_FEAT_DIM, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # AdaLN / FiLM 条件付き Transformer 幹
        self.blocks = nn.ModuleList(
            [
                _AdaLNTransformerBlock(
                    d_model=d,
                    nhead=self.config.nhead,
                    dim_feedforward=self.config.dim_feedforward,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Pointer-Style Policy Head
        self.verb_emb = nn.Embedding(VERB_VOCAB_SIZE, d)
        self.act_feat_proj = nn.Linear(ACT_FEAT_DIM, d)
        self.ptr_src_proj = nn.Linear(d, d, bias=False)
        self.ptr_dst_proj = nn.Linear(d, d, bias=False)
        self.ptr_glob_proj = nn.Linear(d, d, bias=False)
        self.policy_mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Public Value Head (51-bin HL-Gauss) & 補助予測ヘッド
        bin_centers = torch.linspace(
            self.config.value_vmin,
            self.config.value_vmax,
            self.config.value_bins,
            dtype=torch.float32,
        )
        # ビン境界の中点ではなくエッジ間の区間中点を使うと HL-Gauss CDF 積分と完全整合する
        edges = torch.linspace(
            self.config.value_vmin,
            self.config.value_vmax,
            self.config.value_bins + 1,
            dtype=torch.float32,
        )
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("value_bin_centers", bin_centers, persistent=False)

        self.value_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.config.value_bins),
        )
        self.aux_win_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.aux_floors_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.aux_hp_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # 学習専用の非対称山札順 Critic
        self.asymmetric_critic = AsymmetricCriticTower(self.config)

    def _encode_trunk(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """公開観測のみから Transformer 幹の隠れ表現 h[B, 118, D] を構築する。"""
        cond = batch["cond"]
        bsz = cond.shape[0]
        dev = cond.device

        c_raw = (
            self.asc_emb(cond[:, 0].clamp(0, 23))
            + self.act_emb(cond[:, 1].clamp(0, 7))
            + self.screen_emb(cond[:, 2].clamp(0, 15))
            + self.heart_emb(cond[:, 3].clamp(0, 3))
        )
        c_vec = self.cond_mlp(c_raw)

        et = self.entity_type_emb.weight  # [7, D]

        t_glob = (self.global_proj(batch["global_feats"]) + et[0]).unsqueeze(1)  # [B, 1, D]
        t_boss = (self.boss_id_emb(batch["boss_id"].clamp(0, BOSS_VOCAB_SIZE - 1)) + et[1]).unsqueeze(1)

        t_cards = (
            self.card_id_emb(batch["card_ids"].clamp(0, CARD_VOCAB_SIZE - 1))
            + self.card_zone_emb(batch["card_zones"].clamp(0, CARD_ZONE_VOCAB_SIZE - 1))
            + self.card_feat_proj(batch["card_feats"])
            + et[2]
        )
        t_relics = (
            self.relic_id_emb(batch["relic_ids"].clamp(0, RELIC_VOCAB_SIZE - 1))
            + self.relic_feat_proj(batch["relic_feats"])
            + et[3]
        )
        t_potions = (
            self.potion_id_emb(batch["potion_ids"].clamp(0, POTION_VOCAB_SIZE - 1))
            + self.potion_feat_proj(batch["potion_feats"])
            + et[4]
        )
        t_monsters = (
            self.monster_id_emb(batch["monster_ids"].clamp(0, MONSTER_VOCAB_SIZE - 1))
            + self.monster_feat_proj(batch["monster_feats"])
            + et[5]
        )
        t_options = self.option_proj(batch["option_feats"]) + et[6]

        tokens = torch.cat(
            [t_glob, t_boss, t_cards, t_relics, t_potions, t_monsters, t_options],
            dim=1,
        )  # [B, 118, D]

        always_true = torch.ones((bsz, 2), dtype=torch.bool, device=dev)
        token_mask = torch.cat(
            [
                always_true,
                batch["card_mask"],
                batch["relic_mask"],
                batch["potion_mask"],
                batch["monster_mask"],
                batch["option_mask"],
            ],
            dim=1,
        )  # [B, 118]

        # Padding トークンの特徴ベクトルもゼロクリアして浮動小数ノイズ混入を防ぐ
        tokens = tokens * token_mask.unsqueeze(-1).to(tokens.dtype)
        pad_mask = ~token_mask

        h = tokens
        for blk in self.blocks:
            h = blk(h, c_vec, key_padding_mask=pad_mask)
        h = self.final_norm(h)
        return h, c_vec, token_mask

    def _decode_heads(
        self,
        h: torch.Tensor,
        batch: dict[str, torch.Tensor],
        value_trunk_grad_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """幹表現 h から Pointer 方策ロジット・51-bin 分布価値・3 補助予測を出力する。"""
        h_glob = h[:, TOK_GLOBAL, :]  # [B, D]
        if value_trunk_grad_scale <= 0.0:
            h_val = h_glob.detach()
        elif value_trunk_grad_scale < 1.0:
            s = float(value_trunk_grad_scale)
            h_val = h_glob * s + h_glob.detach() * (1.0 - s)
        else:
            h_val = h_glob

        h_src = _dispersed_gather(h, batch["act_src_tok"])
        h_dst = _dispersed_gather(h, batch["act_dst_tok"])
        act_repr = (
            self.verb_emb(batch["act_verbs"].clamp(0, VERB_VOCAB_SIZE - 1))
            + self.act_feat_proj(batch["act_feats"])
            + self.ptr_src_proj(h_src)
            + self.ptr_dst_proj(h_dst)
            + self.ptr_glob_proj(h_glob).unsqueeze(1)
        )
        raw_logits = self.policy_mlp(act_repr).squeeze(-1)  # [B, 64]
        act_mask = batch["act_mask"]
        # 全マスク異常行があった場合でも NaN にならないよう 0 番を緊急開放
        safe_act_mask = act_mask.clone()
        empty_rows = ~safe_act_mask.any(dim=-1)
        if empty_rows.any():
            safe_act_mask[empty_rows, 0] = True
        logits = raw_logits.float().masked_fill(~safe_act_mask, -1e9)

        value_logits = self.value_head(h_val).float()  # [B, 51]
        value_probs = F.softmax(value_logits, dim=-1)
        value = (value_probs * self.value_bin_centers.unsqueeze(0)).sum(dim=-1)

        pwin_logit = self.aux_win_head(h_val).squeeze(-1).float()
        floors_pred = F.softplus(self.aux_floors_head(h_val).squeeze(-1).float())
        hp_pred = torch.sigmoid(self.aux_hp_head(h_val).squeeze(-1).float())

        return {
            "logits": logits,
            "value": value,
            "value_logits": value_logits,
            "pwin_logit": pwin_logit,
            "floors_pred": floors_pred,
            "hp_pred": hp_pred,
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """公開情報のみを用いた本番・評価・実機共通の 1-pass 推論。"""
        h, _, _ = self._encode_trunk(batch)
        return self._decode_heads(h, batch)

    def forward_with_critic(
        self,
        batch: dict[str, torch.Tensor],
        value_trunk_grad_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """学習専用の順伝播: 公開ヘッド出力に加えて非対称山札順 Critic の 3 成分価値を返す。"""
        h, c_vec, token_mask = self._encode_trunk(batch)
        out = self._decode_heads(h, batch, value_trunk_grad_scale=value_trunk_grad_scale)
        priv_draw = batch["priv_draw_order"]
        critic_comp = self.asymmetric_critic(
            h_detached=h.detach(),
            c_detached=c_vec.detach(),
            token_mask=token_mask,
            priv_draw_order=priv_draw,
        ).float()
        out["critic_v_comp"] = critic_comp
        out["critic_value"] = critic_comp.sum(dim=-1)
        return out


class ModelEMA:
    """評価・本番用の指数移動平均 (Exponential Moving Average) 重みシャドウ管理クラス。"""

    def __init__(self, model: SpirePolicyNet, decay: float = 0.998) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: SpirePolicyNet) -> None:
        self.num_updates += 1
        # 初期ステップでランダム初期重みが残り続けないよう標準的なウォームアップ減衰率を適用
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(d).add_(m_param.data, alpha=1.0 - d)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.data.copy_(m_buf.data)


def save_policy_checkpoint(
    path: str | Path,
    model: SpirePolicyNet,
    ema: ModelEMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    metrics: dict[str, Any] | None = None,
) -> None:
    """学習済み SpirePolicyNet（および EMA シャドウ重み）をチェックポイント保存する。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "SpirePolicyNet_v1",
        "config": asdict(model.config),
        "model_state": model.state_dict(),
        "step": int(step),
        "metrics": metrics or {},
    }
    if ema is not None:
        payload["ema_state"] = ema.shadow.state_dict()
        payload["ema_decay"] = ema.decay
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, p)


def load_policy_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> tuple[SpirePolicyNet, dict[str, Any]]:
    """保存済みチェックポイントから SpirePolicyNet を復元する（デフォルトで EMA 重みを優先使用）。"""
    dev = torch.device(device)
    ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = PolicyModelConfig(**ckpt["config"])
    model = SpirePolicyNet(cfg).to(dev)
    if use_ema and "ema_state" in ckpt:
        model.load_state_dict(ckpt["ema_state"], strict=True)
    else:
        model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, ckpt
