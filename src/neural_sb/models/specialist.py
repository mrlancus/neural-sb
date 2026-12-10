"""Dual-stream Spatial CNN + 720p HUD Context + GRU Specialist policy (~15.5M params, PPO-ready)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from neural_sb.capture.action_space import NUM_KEYS, NUM_MOUSE_BUTTONS


@dataclass(frozen=True)
class SpecialistConfig:
    mouse_num_bins: int = 21
    num_keys: int = NUM_KEYS
    num_mouse_buttons: int = NUM_MOUSE_BUTTONS
    num_hotbar_slots: int = 9
    embed_dim: int = 512
    hud_embed_dim: int = 128
    gru_hidden_dim: int = 512
    gru_layers: int = 2
    dropout: float = 0.1


class ResBlock(nn.Module):
    """Residual Conv2D block with GroupNorm (batch-size invariant for live inference & PPO)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(8, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class SpatialVisionEncoder(nn.Module):
    """Encodes (3, 144, 256) fast frames while preserving a 5x8 spatial layout for aiming."""

    def __init__(self, embed_dim: int = 512) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResBlock(64, 64, 1), ResBlock(64, 64, 1))
        self.stage2 = nn.Sequential(ResBlock(64, 128, 2), ResBlock(128, 128, 1))
        self.stage3 = nn.Sequential(ResBlock(128, 256, 2), ResBlock(256, 256, 1))
        self.stage4 = nn.Sequential(ResBlock(256, 512, 2), ResBlock(512, 512, 1))

        self.spatial_pool = nn.AdaptiveAvgPool2d((5, 8))
        self.reduce = nn.Sequential(
            nn.Conv2d(512, 32, kernel_size=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        return self.proj(self.reduce(self.spatial_pool(x)))


class HudContextEncoder(nn.Module):
    """Lightweight CNN reading the 720p-sourced (3, 96, 128) bossbar/hotbar/scoreboard composite."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Conv2d(96, 24, kernel_size=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Flatten(),
            nn.Linear(24 * 3 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, hud: torch.Tensor) -> torch.Tensor:
        return self.net(hud)


class SpecialistPolicy(nn.Module):
    """Dual-stream Vision + HUD + Proprioception + GRU Actor-Critic policy."""

    def __init__(self, cfg: SpecialistConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision = SpatialVisionEncoder(embed_dim=cfg.embed_dim)
        self.hud_encoder = HudContextEncoder(out_dim=cfg.hud_embed_dim)

        self.dx_emb = nn.Embedding(cfg.mouse_num_bins, 16)
        self.dy_emb = nn.Embedding(cfg.mouse_num_bins, 16)
        self.hotbar_emb = nn.Embedding(cfg.num_hotbar_slots, 16)
        self.btn_proj = nn.Sequential(
            nn.Linear(cfg.num_keys + cfg.num_mouse_buttons, 48),
            nn.SiLU(inplace=True),
        )

        # Proprioception (16 + 16 + 16 + 48 + 1 hq_age = 97)
        fusion_in = cfg.embed_dim + cfg.hud_embed_dim + 97
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )

        self.gru = nn.GRU(
            input_size=cfg.embed_dim,
            hidden_size=cfg.gru_hidden_dim,
            num_layers=cfg.gru_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.gru_layers > 1 else 0.0,
        )
        self.head_norm = nn.LayerNorm(cfg.gru_hidden_dim)

        # Actor heads
        self.mouse_dx_head = nn.Linear(cfg.gru_hidden_dim, cfg.mouse_num_bins)
        self.mouse_dy_head = nn.Linear(cfg.gru_hidden_dim, cfg.mouse_num_bins)
        self.keys_head = nn.Linear(cfg.gru_hidden_dim, cfg.num_keys)
        self.mouse_btn_head = nn.Linear(cfg.gru_hidden_dim, cfg.num_mouse_buttons)

        # PPO-ready Critic head
        self.value_head = nn.Linear(cfg.gru_hidden_dim, 1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        frames: torch.Tensor,
        hud_frames: torch.Tensor,
        hq_age: torch.Tensor,
        prev_dx: torch.Tensor,
        prev_dy: torch.Tensor,
        prev_hotbar: torch.Tensor,
        prev_buttons: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        bsz, seq_len, ch, h, w = frames.shape
        vis = self.vision(frames.reshape(bsz * seq_len, ch, h, w)).reshape(bsz, seq_len, -1)

        _, _, hch, hh, hw = hud_frames.shape
        hud = self.hud_encoder(hud_frames.reshape(bsz * seq_len, hch, hh, hw)).reshape(bsz, seq_len, -1)

        proprio = torch.cat(
            [
                self.dx_emb(prev_dx),
                self.dy_emb(prev_dy),
                self.hotbar_emb(prev_hotbar),
                self.btn_proj(prev_buttons),
                hq_age.unsqueeze(-1),
            ],
            dim=-1,
        )
        fused = self.fusion(torch.cat([vis, hud, proprio], dim=-1))
        seq_out, next_hidden = self.gru(fused, hidden)
        feat = self.head_norm(seq_out)

        outputs = {
            "mouse_dx": self.mouse_dx_head(feat),
            "mouse_dy": self.mouse_dy_head(feat),
            "keys": self.keys_head(feat),
            "mouse_btn": self.mouse_btn_head(feat),
            "value": self.value_head(feat).squeeze(-1),
        }
        return outputs, next_hidden