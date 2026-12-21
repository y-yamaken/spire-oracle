"""Spire Oracle: キャラ非依存セット／Transformer マルチタスク価値予測ネットワーク（v2 互換 & v3 対応）。

v3 トークン構成:
  [GLOBAL, BOSS, CARDS(5ゾーン)..., RELICS..., POTIONS..., MONSTERS...]
を Transformer Encoder に通し、以下の 3 つの価値指標を同時に予測する：
  1. win_prob        : このランをクリアできる予測確率 (0..1)
  2. floor_progress  : 最終到達フロアの期待値 (floor / 56.0, 0..1)
  3. battle_hp_ratio : 現在戦闘の終了時残HP比率の期待値 (0..1, 敗北時は0)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from spire_ai.nn.encoder import (
    BOSS_VOCAB_SIZE,
    CARD_FEAT_DIM,
    CARD_VOCAB_SIZE,
    GLOBAL_DIM,
    GLOBAL_DIM_V3,
    MONSTER_FEAT_DIM,
    MONSTER_VOCAB_SIZE,
    POTION_FEAT_DIM,
    POTION_VOCAB_SIZE,
    RELIC_FEAT_DIM,
    RELIC_VOCAB_SIZE,
    ZONE_VOCAB_SIZE,
    ZONE_VOCAB_SIZE_V3,
)


@dataclass
class OracleModelConfig:
    """SpireOracleNet のハイパーパラメータ構成。"""

    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1
    arch_version: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OracleModelConfig:
        """チェックポイント辞書から設定を復元する（旧 v1/v2 チェックポイントは arch_version=2 として扱う）。"""
        data = dict(d)
        if "arch_version" not in data:
            data["arch_version"] = 2
        return cls(**data)


class SpireOracleNet(nn.Module):
    """セット／トークン Transformer によるマルチタスク状態価値ネットワーク。"""

    def __init__(self, config: OracleModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or OracleModelConfig()
        d = self.config.d_model
        is_v3 = self.config.arch_version >= 3

        # トークン種別埋め込み（v2: 4種 / v3: 0=GLOBAL, 1=CARD, 2=RELIC, 3=MONSTER, 4=BOSS, 5=POTION）
        self.type_emb = nn.Embedding(6 if is_v3 else 4, d)

        # 1. グローバル状態トークン
        g_dim = GLOBAL_DIM_V3 if is_v3 else GLOBAL_DIM
        self.global_proj = nn.Sequential(
            nn.Linear(g_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # 2. カードトークン（ID + ゾーン + 数値属性）
        z_vocab = ZONE_VOCAB_SIZE_V3 if is_v3 else ZONE_VOCAB_SIZE
        self.card_id_emb = nn.Embedding(CARD_VOCAB_SIZE, d)
        self.card_zone_emb = nn.Embedding(z_vocab, d)
        self.card_feat_proj = nn.Linear(CARD_FEAT_DIM, d)
        self.card_norm = nn.LayerNorm(d)

        # 3. レリックトークン
        self.relic_id_emb = nn.Embedding(RELIC_VOCAB_SIZE, d)
        self.relic_feat_proj = nn.Linear(RELIC_FEAT_DIM, d)
        self.relic_norm = nn.LayerNorm(d)

        # 4. 敵トークン
        self.monster_id_emb = nn.Embedding(MONSTER_VOCAB_SIZE, d)
        self.monster_feat_proj = nn.Linear(MONSTER_FEAT_DIM, d)
        self.monster_norm = nn.LayerNorm(d)

        # 5. v3 追加トークン（待ち受けボス & 所持ポーション列）
        if is_v3:
            self.boss_id_emb = nn.Embedding(BOSS_VOCAB_SIZE, d)
            self.boss_norm = nn.LayerNorm(d)
            self.potion_id_emb = nn.Embedding(POTION_VOCAB_SIZE, d)
            self.potion_feat_proj = nn.Linear(POTION_FEAT_DIM, d)
            self.potion_norm = nn.LayerNorm(d)

        # 共有 Transformer Encoder（順序非依存のセット間クロスアテンション）
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.config.nhead,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.config.num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(d)

        # グローバルCLS＋有効トークン平均プーリングの結合（2*d -> d）
        self.head_trunk = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )

        # 3 つの予測ヘッド
        self.win_head = nn.Linear(d, 1)       # ロジット（BCEWithLogitsLoss 用）
        self.floor_head = nn.Linear(d, 1)     # Sigmoid で 0..1 (floor / 56)
        self.battle_hp_head = nn.Linear(d, 1) # Sigmoid で 0..1 (戦闘終了時HP比率)

    def forward(
        self,
        global_feats: torch.Tensor,
        card_ids: torch.Tensor,
        card_zones: torch.Tensor,
        card_feats: torch.Tensor,
        card_mask: torch.Tensor,
        relic_ids: torch.Tensor,
        relic_feats: torch.Tensor,
        relic_mask: torch.Tensor,
        monster_ids: torch.Tensor,
        monster_feats: torch.Tensor,
        monster_mask: torch.Tensor,
        boss_id: torch.Tensor | None = None,
        potion_ids: torch.Tensor | None = None,
        potion_feats: torch.Tensor | None = None,
        potion_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = global_feats.size(0)
        device = global_feats.device
        is_v3 = self.config.arch_version >= 3

        t0 = self.type_emb(torch.zeros(1, dtype=torch.long, device=device)).view(1, 1, -1)
        t1 = self.type_emb(torch.ones(1, dtype=torch.long, device=device)).view(1, 1, -1)
        t2 = self.type_emb(torch.full((1,), 2, dtype=torch.long, device=device)).view(1, 1, -1)
        t3 = self.type_emb(torch.full((1,), 3, dtype=torch.long, device=device)).view(1, 1, -1)

        g_tok = self.global_proj(global_feats).unsqueeze(1) + t0

        c_tok = self.card_norm(
            self.card_id_emb(card_ids) + self.card_zone_emb(card_zones) + self.card_feat_proj(card_feats)
        ) + t1

        r_tok = self.relic_norm(
            self.relic_id_emb(relic_ids) + self.relic_feat_proj(relic_feats)
        ) + t2

        m_tok = self.monster_norm(
            self.monster_id_emb(monster_ids) + self.monster_feat_proj(monster_feats)
        ) + t3

        g_valid = torch.ones((bsz, 1), dtype=torch.bool, device=device)

        if is_v3:
            t4 = self.type_emb(torch.full((1,), 4, dtype=torch.long, device=device)).view(1, 1, -1)
            t5 = self.type_emb(torch.full((1,), 5, dtype=torch.long, device=device)).view(1, 1, -1)

            b_ids = boss_id if boss_id is not None else torch.zeros(bsz, dtype=torch.long, device=device)
            b_tok = self.boss_norm(self.boss_id_emb(b_ids.clamp(0, BOSS_VOCAB_SIZE - 1))).unsqueeze(1) + t4
            b_valid = torch.ones((bsz, 1), dtype=torch.bool, device=device)

            if potion_ids is not None and potion_feats is not None and potion_mask is not None:
                p_tok = self.potion_norm(
                    self.potion_id_emb(potion_ids.clamp(0, POTION_VOCAB_SIZE - 1)) + self.potion_feat_proj(potion_feats)
                ) + t5
                p_valid = potion_mask
            else:
                p_tok = torch.zeros((bsz, 0, self.config.d_model), device=device)
                p_valid = torch.zeros((bsz, 0), dtype=torch.bool, device=device)

            tokens = torch.cat([g_tok, b_tok, c_tok, r_tok, p_tok, m_tok], dim=1)
            valid_mask = torch.cat([g_valid, b_valid, card_mask, relic_mask, p_valid, monster_mask], dim=1)
        else:
            tokens = torch.cat([g_tok, c_tok, r_tok, m_tok], dim=1)
            valid_mask = torch.cat([g_valid, card_mask, relic_mask, monster_mask], dim=1)

        pad_mask = ~valid_mask
        h = self.out_norm(self.transformer(tokens, src_key_padding_mask=pad_mask))

        # CLS（グローバルトークン）+ 有効トークン平均プーリング
        cls_repr = h[:, 0, :]
        valid_f = valid_mask.unsqueeze(-1).float()
        mean_repr = (h * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

        pooled = self.head_trunk(torch.cat([cls_repr, mean_repr], dim=-1))

        win_logit = self.win_head(pooled).squeeze(-1)
        win_prob = torch.sigmoid(win_logit)
        floor_pred = torch.sigmoid(self.floor_head(pooled).squeeze(-1))
        battle_hp_pred = torch.sigmoid(self.battle_hp_head(pooled).squeeze(-1))

        return {
            "win_logit": win_logit,
            "win_prob": win_prob,
            "floor_progress": floor_pred,
            "battle_hp_ratio": battle_hp_pred,
        }
