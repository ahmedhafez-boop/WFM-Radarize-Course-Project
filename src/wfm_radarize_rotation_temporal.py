"""Temporal WFM rotation models and training helpers."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[1]
WAVESFM_ROOT = PROJECT / "wavesfm"
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(WAVESFM_ROOT))

from wfm_radarize_rotation_only import (  # noqa: E402
    BASE_CHECKPOINT,
    IMAGE_SIZE,
    MAX_LAG,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
    normalize_angle,
)


SUBSAMPLE_FACTOR = 2


class TemporalPairWFMRotation(nn.Module):
    """WFM rotation model with frame-role embeddings."""

    def __init__(self):
        super().__init__()
        import models_vit

        self.backbone = models_vit.vit_multi_small(
            modality="vision",
            num_outputs=1,
            global_pool="token",
            vis_img_size=IMAGE_SIZE,
            vis_patch=16,
            vis_in_chans_actual=1,
            iq_segment_len=256,
            iq_downsample=None,
            iq_target_len=1024,
            use_conditional_ln=False,
        )
        self.embed_size = self.backbone.embed_dim
        self.frame_adapter = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.frame_adapter.weight.fill_(1.0 / 3.0)

        # Add a role for previous/current frame tokens.
        self.temporal_role = nn.Parameter(torch.zeros(2, 1, self.embed_size))
        nn.init.normal_(self.temporal_role, std=0.02)

        hidden = max(64, self.embed_size // 2)
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    @staticmethod
    def reverse_pair(pair):
        # Reverse the temporal order.
        return torch.flip(pair, dims=[1])

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0),
            joint_tokens.size(1),
            dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])

    def forward(self, pair):
        # Average the two directions.
        reverse = self.reverse_pair(pair)
        scores = self._score(torch.cat([pair, reverse], dim=0))
        forward, backward = scores.chunk(2, dim=0)
        return (forward - backward) / 2.0


class TemporalFusionWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with pooled frame features."""

    def __init__(self):
        super().__init__()
        hidden = max(128, self.embed_size // 2)
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size * 4),
            nn.Linear(self.embed_size * 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        token_count = previous_tokens.size(1)
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool, device=joint_tokens.device
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        cls = encoded[:, 0]
        previous_mean = encoded[:, 1 : 1 + token_count].mean(dim=1)
        current_mean = encoded[:, 1 + token_count : 1 + 2 * token_count].mean(dim=1)
        fused = torch.cat([cls, previous_mean, current_mean, current_mean - previous_mean], dim=1)
        return self.rotation_head(fused)


class CorrelationWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with circular azimuth correlation."""

    def __init__(self, max_shift=6):
        super().__init__()
        self.max_shift = int(max_shift)
        correlation_bins = 2 * self.max_shift + 1
        feature_size = self.embed_size * 3 + correlation_bins
        hidden = max(128, self.embed_size // 2)
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(feature_size),
            nn.Linear(feature_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]

        # Use mean patch features as the global descriptor.
        previous_global = previous_tokens.mean(dim=1)
        current_global = current_tokens.mean(dim=1)
        previous_patch = previous_tokens
        current_patch = current_tokens
        side = int(previous_patch.size(1) ** 0.5)
        if side * side != previous_patch.size(1):
            raise RuntimeError("WFM patch tokens are not a square spatial grid")
        previous_patch = previous_patch.reshape(-1, side, side, self.embed_size)
        current_patch = current_patch.reshape(-1, side, side, self.embed_size)
        previous_patch = F.normalize(previous_patch, dim=-1)
        current_patch = F.normalize(current_patch, dim=-1)

        correlations = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(current_patch, shifts=shift, dims=2)
            correlations.append((previous_patch * shifted).sum(dim=-1).mean(dim=(1, 2)))
        correlations = torch.stack(correlations, dim=1)
        fused = torch.cat(
            [previous_global, current_global, current_global - previous_global, correlations],
            dim=1,
        )
        return self.rotation_head(fused)


class CorrelationResidualWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM plus a correlation correction."""

    def __init__(self, max_shift=6):
        super().__init__()
        self.max_shift = int(max_shift)
        correlation_bins = 2 * self.max_shift + 1
        feature_size = self.embed_size * 3 + correlation_bins
        hidden = max(128, self.embed_size // 2)
        self.correlation_head = nn.Sequential(
            nn.LayerNorm(feature_size),
            nn.Linear(feature_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.correlation_head[-1].weight)
        nn.init.zeros_(self.correlation_head[-1].bias)

    def _correlation_features(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        previous_global = previous_tokens.mean(dim=1)
        current_global = current_tokens.mean(dim=1)
        side = int(previous_tokens.size(1) ** 0.5)
        previous_tokens = F.normalize(
            previous_tokens.reshape(-1, side, side, self.embed_size), dim=-1
        )
        current_tokens = F.normalize(
            current_tokens.reshape(-1, side, side, self.embed_size), dim=-1
        )
        correlations = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(current_tokens, shifts=shift, dims=2)
            correlations.append((previous_tokens * shifted).sum(dim=-1).mean(dim=(1, 2)))
        correlations = torch.stack(correlations, dim=1)
        return torch.cat(
            [previous_global, current_global, current_global - previous_global, correlations],
            dim=1,
        )

    def forward(self, pair):
        base = super().forward(pair)
        reverse = self.reverse_pair(pair)
        residual = 0.5 * (
            self.correlation_head(self._correlation_features(pair))
            - self.correlation_head(self._correlation_features(reverse))
        )
        return base + residual


class LocalInputResidualWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with a radar input correction."""

    def __init__(self):
        super().__init__()
        self.local_adapter = nn.Conv2d(3, 1, kernel_size=5, padding=2, bias=False)
        nn.init.zeros_(self.local_adapter.weight)

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        embedded = self.frame_adapter(frames) + self.local_adapter(frames)
        tokens, _ = self.backbone._tokens_from_vision(embedded)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool, device=joint_tokens.device
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])


class DeepInputResidualWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with a nonlinear radar front end."""

    def __init__(self):
        super().__init__()
        self.deep_input = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, padding=2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.deep_input[-1].weight)

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        embedded = self.frame_adapter(frames) + self.deep_input(frames)
        tokens, _ = self.backbone._tokens_from_vision(embedded)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool, device=joint_tokens.device
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])


class NativeThreeChannelWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with separate range channels."""

    def __init__(self):
        super().__init__()
        import models_vit

        # Keep the transformer and replace only the patch tokenizer.
        self.backbone.vis_patch_embed = models_vit.PatchEmbed(
            IMAGE_SIZE, 16, 3, self.embed_size
        )
        self.range_channels_native = True
        del self.frame_adapter

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        tokens, _ = self.backbone._tokens_from_vision(frames)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])


class RadarFrontEndWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with a trainable radar front end."""

    def __init__(self):
        super().__init__()
        self.radar_frontend = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=(3, 7), padding=(1, 3)),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.radar_frontend[-1].weight)

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        embedded = self.frame_adapter(frames) + self.radar_frontend(frames)
        tokens, _ = self.backbone._tokens_from_vision(embedded)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])


class RawCorrelationResidualWFMRotation(TemporalPairWFMRotation):
    """Accepted WFM model plus a zero-initialized raw radar correlation cue."""

    def __init__(self, max_shift=20):
        super().__init__()
        self.max_shift = int(max_shift)
        shifts = torch.arange(-self.max_shift, self.max_shift + 1, dtype=torch.float32)
        self.register_buffer("raw_correlation_shifts", shifts)
        feature_size = 3 * len(shifts) + len(shifts) + 2
        hidden = max(128, self.embed_size // 2)
        self.raw_correlation_head = nn.Sequential(
            nn.LayerNorm(feature_size),
            nn.Linear(feature_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.raw_correlation_head[-1].weight)
        nn.init.zeros_(self.raw_correlation_head[-1].bias)

    def _raw_correlation_features(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        previous = previous - previous.mean(dim=(2, 3), keepdim=True)
        current = current - current.mean(dim=(2, 3), keepdim=True)
        previous = previous / torch.sqrt(previous.square().sum(dim=(2, 3), keepdim=True) + 1e-6)
        current = current / torch.sqrt(current.square().sum(dim=(2, 3), keepdim=True) + 1e-6)
        values = []
        for shift in self.raw_correlation_shifts.to(pair.device).long():
            shifted = torch.roll(current, shifts=int(shift), dims=3)
            values.append((previous * shifted).mean(dim=(2, 3)))
        per_channel = torch.stack(values, dim=2)
        mean_correlation = per_channel.mean(dim=1)
        weights = torch.softmax(8.0 * mean_correlation, dim=1)
        soft_shift = (
            weights * self.raw_correlation_shifts.to(pair.device)
        ).sum(dim=1, keepdim=True) / max(1, self.max_shift)
        confidence = (
            mean_correlation - mean_correlation.mean(dim=1, keepdim=True)
        ).max(dim=1, keepdim=True).values
        return torch.cat(
            [per_channel.flatten(1), mean_correlation, soft_shift, confidence], dim=1
        )

    def forward(self, pair):
        base = super().forward(pair)
        reverse = self.reverse_pair(pair)
        residual = 0.5 * (
            self.raw_correlation_head(self._raw_correlation_features(pair))
            - self.raw_correlation_head(self._raw_correlation_features(reverse))
        )
        return base + residual


class RawCorrelationAdaptedWFMRotation(RawCorrelationResidualWFMRotation):
    """Raw correlation correction with a small trainable WFM task adapter."""

    pass


class RadarAwareCorrelationWFMRotation(TemporalPairWFMRotation):
    """Radar-aware temporal WFM rotation model."""

    def __init__(self, max_shift=8, azimuth_bins=14):
        super().__init__()
        self.max_shift = int(max_shift)
        self.radar_frontend = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.radar_frontend[-1].weight)

        # Add a trainable azimuth embedding.
        positional = self.backbone.vis_pos_embed.detach().clone()
        self.backbone._buffers.pop("vis_pos_embed", None)
        self.backbone.register_parameter(
            "vis_pos_embed", nn.Parameter(positional, requires_grad=True)
        )
        self.azimuth_embedding = nn.Parameter(
            torch.zeros(1, int(azimuth_bins), self.embed_size)
        )

        correlation_bins = 2 * self.max_shift + 1
        feature_size = self.embed_size * 4 + correlation_bins
        hidden = max(128, self.embed_size // 2)
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(feature_size),
            nn.Linear(feature_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def _add_azimuth_embedding(self, tokens):
        token_count = tokens.size(1)
        side = int(round(token_count ** 0.5))
        if side * side != token_count:
            raise RuntimeError("WFM patch tokens are not a square spatial grid")
        azimuth = self.azimuth_embedding.transpose(1, 2)
        azimuth = F.interpolate(
            azimuth, size=side, mode="linear", align_corners=False
        )
        azimuth = azimuth.transpose(1, 2).repeat(1, side, 1)
        return tokens + azimuth

    def _score_sincos(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        # Use the same front end for both frames.
        embedded = self.frame_adapter(frames) + self.radar_frontend(frames)
        tokens, _ = self.backbone._tokens_from_vision(embedded)
        tokens = self._add_azimuth_embedding(tokens)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]

        token_count = previous_tokens.size(1)
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0),
            joint_tokens.size(1),
            dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        cls = encoded[:, 0]
        previous_mean = encoded[:, 1 : 1 + token_count].mean(dim=1)
        current_mean = encoded[:, 1 + token_count : 1 + 2 * token_count].mean(dim=1)

        # Correlate along the azimuth dimension.
        side = int(round(token_count ** 0.5))
        previous_grid = F.normalize(
            previous_tokens.reshape(-1, side, side, self.embed_size), dim=-1
        )
        current_grid = F.normalize(
            current_tokens.reshape(-1, side, side, self.embed_size), dim=-1
        )
        correlations = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(current_grid, shifts=shift, dims=2)
            correlations.append(
                (previous_grid * shifted).sum(dim=-1).mean(dim=(1, 2))
            )
        correlations = torch.stack(correlations, dim=1)

        fused = torch.cat(
            [cls, previous_mean, current_mean, current_mean - previous_mean, correlations],
            dim=1,
        )
        return self.rotation_head(fused)

    def forward_sincos(self, pair):
        """Return an antisymmetric, normalized [sin(yaw), cos(yaw)] vector."""
        forward = F.normalize(self._score_sincos(pair), dim=-1)
        reverse = F.normalize(self._score_sincos(self.reverse_pair(pair)), dim=-1)
        # Reversing yaw changes sine's sign.
        reverse_as_forward = torch.stack((-reverse[:, 0], reverse[:, 1]), dim=1)
        return F.normalize(0.5 * (forward + reverse_as_forward), dim=-1)

    def forward(self, pair):
        vector = self.forward_sincos(pair)
        return torch.atan2(vector[:, 0:1], vector[:, 1:2])


class RawCorrelationAzimuthWFMRotation(RawCorrelationAdaptedWFMRotation):
    """Raw-correlation model with a radar azimuth embedding."""

    def __init__(self, azimuth_bins=14):
        super().__init__()
        # Make WFM's spatial embedding trainable.
        positional = self.backbone.vis_pos_embed.detach().clone()
        self.backbone._buffers.pop("vis_pos_embed", None)
        self.backbone.register_parameter(
            "vis_pos_embed", nn.Parameter(positional, requires_grad=True)
        )
        self.azimuth_embedding = nn.Parameter(
            torch.zeros(1, int(azimuth_bins), self.embed_size)
        )

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        token_count = tokens.size(1)
        grid = int(round(token_count ** 0.5))
        azimuth = self.azimuth_embedding.transpose(1, 2)
        azimuth = F.interpolate(azimuth, size=grid, mode="linear", align_corners=False)
        azimuth = azimuth.transpose(1, 2).repeat(1, grid, 1)
        tokens = tokens + azimuth
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0),
            joint_tokens.size(1),
            dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])


class RawCorrelationReWFMRotation(RawCorrelationAdaptedWFMRotation):
    """Raw and de-echoed range channels in one rotation model."""

    def __init__(self):
        super().__init__()
        old_adapter = self.frame_adapter
        self.frame_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.frame_adapter.weight.zero_()
            self.frame_adapter.weight[:, :3] = old_adapter.weight

    @staticmethod
    def _current_frame(pair):
        current = pair[:, 6:]
        return current[:, [2, 1, 0, 5, 4, 3]]

    @staticmethod
    def reverse_pair(pair):
        previous = pair[:, :6]
        current = RawCorrelationReWFMRotation._current_frame(pair)
        previous_reversed = previous[:, [2, 1, 0, 5, 4, 3]]
        return torch.cat([current, previous_reversed], dim=1)

    def _score(self, pair):
        previous = pair[:, :6]
        current = self._current_frame(pair)
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])

    def _raw_correlation_features(self, pair):
        raw_pair = torch.cat([pair[:, :3], self._current_frame(pair)[:, :3]], dim=1)
        return super()._raw_correlation_features(raw_pair)


def load_base(model):
    state = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else state
    current = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    # Expand the one-channel patch filters to three channels.
    if getattr(model, "range_channels_native", False):
        key = "vis_patch_embed.proj.weight"
        if key in state and key in current:
            source = state[key]
            if source.ndim == 4 and source.shape[1] == 1 and current[key].shape[1] == 3:
                compatible[key] = source.repeat(1, 3, 1, 1) / 3.0
    model.backbone.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} official WFM tensors from {BASE_CHECKPOINT}")


def load_compatible(model, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    model.load_state_dict(compatible, strict=False)
    print(f"Initialized {len(compatible)} compatible tensors from {checkpoint}")
    return saved


def configure_trainable(model, mode):
    if mode not in ("frozen", "frozen_input", "last2", "full"):
        raise ValueError(f"Unknown training mode: {mode}")
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode in ("frozen", "frozen_input", "last2"):
        if isinstance(model, RadarAwareCorrelationWFMRotation):
            modules = (
                model.radar_frontend,
                model.frame_adapter,
                model.temporal_role,
                model.rotation_head,
                model.azimuth_embedding,
                model.backbone.vis_pos_embed,
            )
        elif isinstance(model, CorrelationResidualWFMRotation):
            modules = (model.correlation_head,)
        elif isinstance(model, LocalInputResidualWFMRotation):
            modules = (model.local_adapter,)
        elif isinstance(model, DeepInputResidualWFMRotation):
            modules = (model.deep_input,)
        elif isinstance(model, NativeThreeChannelWFMRotation):
            modules = (model.backbone.vis_patch_embed, model.temporal_role, model.rotation_head)
        elif isinstance(model, RadarFrontEndWFMRotation):
            modules = (model.frame_adapter, model.radar_frontend, model.temporal_role, model.rotation_head)
        elif isinstance(model, RawCorrelationResidualWFMRotation):
            if isinstance(model, RawCorrelationAdaptedWFMRotation):
                modules = (
                    model.raw_correlation_head,
                    model.frame_adapter,
                    model.temporal_role,
                    model.rotation_head,
                )
                if hasattr(model, "azimuth_embedding"):
                    modules = modules + (model.azimuth_embedding,)
                if isinstance(getattr(model.backbone, "vis_pos_embed", None), nn.Parameter):
                    modules = modules + (model.backbone.vis_pos_embed,)
            else:
                modules = (model.raw_correlation_head,)
        else:
            modules = (model.frame_adapter, model.temporal_role, model.rotation_head)
        for module in modules:
            parameters = [module] if isinstance(module, nn.Parameter) else module.parameters()
            for parameter in parameters:
                parameter.requires_grad = True
        if mode == "last2":
            # Adapt the final two transformer blocks too.
            for block in list(model.backbone.blocks)[-2:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
        if mode == "frozen_input":
            # Adapt only the WFM input embedding.
            for parameter in model.backbone.vis_patch_embed.parameters():
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _weighted_rmse(error, target, turn_weight):
    """RMSE with extra emphasis on non-zero turns."""
    weight = 1.0 + turn_weight * target.abs()
    return torch.sqrt((weight * error.square()).sum() / weight.sum() + 1e-8)


def rotation_loss(
    model,
    batch,
    turn_weight,
    reverse_weight=0.25,
    accumulated_weight=0.5,
):
    # Accumulate consecutive pairs from the same sequence.
    if "range_pairs" in batch:
        pairs = batch["range_pairs"]
        batch_size, horizon_steps = pairs.shape[:2]
        flat_pairs = pairs.reshape(batch_size * horizon_steps, *pairs.shape[2:])
        step_target = batch["rotation_steps"]
        accumulated_target = batch["rotation_accumulated"]
    else:
        flat_pairs = batch["range_pair"]
        batch_size, horizon_steps = flat_pairs.shape[0], 1
        # Match the multi-horizon target shape.
        step_target = batch["rotation"].reshape(batch_size, 1, 1)
        accumulated_target = step_target

    if hasattr(model, "forward_sincos"):
        # Predict sine and cosine to avoid angle wraparound.
        prediction_vector = model.forward_sincos(flat_pairs)
        target_angle = step_target.reshape(-1, 1)
        target_vector = torch.cat(
            [torch.sin(target_angle), torch.cos(target_angle)], dim=1
        )
        reverse_vector = torch.stack(
            (-prediction_vector[:, 0], prediction_vector[:, 1]), dim=1
        )
        reverse_target_vector = torch.stack(
            (-target_vector[:, 0], target_vector[:, 1]), dim=1
        )
        weights = 1.0 + turn_weight * target_angle.abs().squeeze(1)
        direct_per_sample = F.smooth_l1_loss(
            prediction_vector, target_vector, reduction="none"
        ).mean(dim=1)
        reverse_per_sample = F.smooth_l1_loss(
            reverse_vector, reverse_target_vector, reduction="none"
        ).mean(dim=1)
        direct_loss = (weights * direct_per_sample).sum() / weights.sum().clamp_min(1e-6)
        reverse_loss = (weights * reverse_per_sample).sum() / weights.sum().clamp_min(1e-6)
        prediction = torch.atan2(
            prediction_vector[:, 0], prediction_vector[:, 1]
        ).reshape(batch_size, horizon_steps, 1)
        reverse_prediction = torch.atan2(
            reverse_vector[:, 0], reverse_vector[:, 1]
        ).reshape(batch_size, horizon_steps, 1)
    else:
        prediction = model(flat_pairs).reshape(batch_size, horizon_steps, 1)
        reverse_prediction = model(torch.flip(flat_pairs, dims=[1])).reshape(
            batch_size, horizon_steps, 1
        )

        step_error = prediction - step_target
        reverse_error = reverse_prediction + step_target
        direct_loss = _weighted_rmse(step_error, step_target, turn_weight)
        reverse_loss = _weighted_rmse(reverse_error, step_target, turn_weight)

    # Penalize accumulated yaw drift.
    if horizon_steps > 1 and accumulated_weight > 0:
        accumulated_prediction = torch.cumsum(prediction, dim=1)
        accumulated_error = accumulated_prediction - accumulated_target
        accumulated_loss = torch.sqrt(accumulated_error.square().mean() + 1e-8)
    else:
        accumulated_loss = prediction.new_zeros(())

    loss = direct_loss + reverse_weight * reverse_loss + accumulated_weight * accumulated_loss
    return loss, prediction[:, 0], step_target[:, 0]


def verify_label_convention(dataset):
    """Check that forward and reverse yaw labels are exact opposites."""
    file_index, start = dataset.samples[0]
    sequence = dataset._load_sequence(dataset.files[file_index])
    lag = dataset.fixed_lag if dataset.fixed_lag is not None else MAX_LAG
    forward = float(normalize_angle(sequence["yaw"][start + lag] - sequence["yaw"][start]))
    reverse = float(normalize_angle(sequence["yaw"][start] - sequence["yaw"][start + lag]))
    if not np.isclose(reverse, -forward, atol=1e-6):
        raise RuntimeError(
            f"Rotation label sign check failed: forward={forward}, reverse={reverse}"
        )
    print(
        f"label_check forward={forward:.8f} rad reverse={reverse:.8f} rad "
        "(reverse = -forward)"
    )


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    total_loss = absolute = squared = count = 0.0
    accumulated_squared = accumulated_count = 0.0
    accumulated_final_squared = accumulated_final_count = 0.0
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            loss, estimate, target = rotation_loss(
                model,
                batch,
                turn_weight=0.0,
                reverse_weight=0.25,
                accumulated_weight=0.0,
            )
        error = estimate.float() - target.float()
        total_loss += float(loss)
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
        predictions.append(estimate.float().cpu().numpy().reshape(-1))
        targets.append(target.float().cpu().numpy().reshape(-1))
        if "range_pairs" in batch:
            # Report accumulated-yaw error.
            pairs = batch["range_pairs"]
            batch_size, horizon_steps = pairs.shape[:2]
            flat_pairs = pairs.reshape(batch_size * horizon_steps, *pairs.shape[2:])
            if hasattr(model, "forward_sincos"):
                vectors = model.forward_sincos(flat_pairs)
                step_predictions = torch.atan2(vectors[:, 0], vectors[:, 1])
            else:
                step_predictions = model(flat_pairs).reshape(-1)
            step_predictions = step_predictions.reshape(batch_size, horizon_steps, 1)
            accumulated_predictions = torch.cumsum(step_predictions, dim=1)
            accumulated_targets = batch["rotation_accumulated"].float()
            accumulated_error = accumulated_predictions - accumulated_targets
            accumulated_squared += float(accumulated_error.square().sum())
            accumulated_count += accumulated_error.numel()
            final_error = accumulated_error[:, -1]
            accumulated_final_squared += float(final_error.square().sum())
            accumulated_final_count += final_error.numel()
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    result = {
        "loss": total_loss / max(1, len(loader)),
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
        "prediction_std": float(predictions.std()),
        "target_std": float(targets.std()),
        "correlation": float(np.corrcoef(predictions, targets)[0, 1]),
    }
    if accumulated_count:
        result["accumulated_rmse"] = float(
            np.sqrt(accumulated_squared / accumulated_count)
        )
        result["accumulated_final_rmse"] = float(
            np.sqrt(accumulated_final_squared / accumulated_final_count)
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["frozen", "frozen_input", "last2", "full"], required=True
    )
    parser.add_argument(
        "--architecture",
        choices=[
            "temporal",
            "fusion",
            "correlation",
            "correlation_residual",
            "local_input_residual",
            "deep_input_residual",
            "native_three_channel",
            "radar_frontend",
            "raw_correlation_residual",
            "raw_correlation_adapted",
            "raw_correlation_azimuth",
            "radar_adapter",
            "raw_correlation_re",
        ],
        default="temporal",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Accumulate this many small batches before one optimizer update.",
    )
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=None,
        help="Optional smaller learning rate for WFM backbone during full fine-tuning.",
    )
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument(
        "--reverse-weight",
        type=float,
        default=0.25,
        help="Weight for the explicit forward/reverse label consistency loss.",
    )
    parser.add_argument(
        "--accumulated-weight",
        type=float,
        default=0.5,
        help="Weight for multi-step accumulated-yaw supervision.",
    )
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument(
        "--fixed-lag",
        type=int,
        default=None,
        help="Fixed lag in subsampled frames; use 4 to match the 8-raw-frame exporter interval.",
    )
    parser.add_argument(
        "--horizon-steps",
        type=int,
        default=1,
        help="Number of consecutive fixed-lag steps used for accumulated-yaw loss.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Keep decoded sequences in memory only; useful when disk space is limited.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Do not load official WFM weights; train the same rotation architecture from scratch.",
    )
    parser.add_argument(
        "--range-mode", choices=("normalized", "global", "raw"), default="normalized"
    )
    parser.add_argument(
        "--include-re",
        action="store_true",
        help="Include Radarize de-echoed range channels in the rotation input.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    splits = load_splits()
    cache_dir = None if args.no_cache else args.cache_dir
    train_data = RadarizeRotationDataset(
        splits["TRAIN_SPLIT"],
        stride=args.train_stride,
        cache_dir=cache_dir,
        random_lag=args.random_train_lag and args.fixed_lag is None,
        range_mode=args.range_mode,
        include_re=args.include_re,
        fixed_lag=args.fixed_lag,
        horizon_steps=args.horizon_steps,
    )
    val_data = RadarizeRotationDataset(
        splits["VAL_SPLIT"],
        stride=args.val_stride,
        cache_dir=cache_dir,
        random_lag=False,
        range_mode=args.range_mode,
        include_re=args.include_re,
        fixed_lag=args.fixed_lag,
        horizon_steps=args.horizon_steps,
    )
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        num_workers=args.num_workers,
        pin_memory=amp_enabled,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        num_workers=args.num_workers,
        pin_memory=amp_enabled,
    )

    if args.architecture == "fusion":
        model = TemporalFusionWFMRotation()
    elif args.architecture == "correlation":
        model = CorrelationWFMRotation()
    elif args.architecture == "correlation_residual":
        model = CorrelationResidualWFMRotation()
    elif args.architecture == "local_input_residual":
        model = LocalInputResidualWFMRotation()
    elif args.architecture == "deep_input_residual":
        model = DeepInputResidualWFMRotation()
    elif args.architecture == "native_three_channel":
        model = NativeThreeChannelWFMRotation()
    elif args.architecture == "radar_frontend":
        model = RadarFrontEndWFMRotation()
    elif args.architecture == "raw_correlation_residual":
        model = RawCorrelationResidualWFMRotation()
    elif args.architecture == "raw_correlation_adapted":
        model = RawCorrelationAdaptedWFMRotation()
    elif args.architecture == "raw_correlation_azimuth":
        model = RawCorrelationAzimuthWFMRotation()
    elif args.architecture == "radar_adapter":
        model = RadarAwareCorrelationWFMRotation()
    elif args.architecture == "raw_correlation_re":
        model = RawCorrelationReWFMRotation()
    else:
        model = TemporalPairWFMRotation()
    if not args.random_init:
        load_base(model)
    else:
        print("Random initialization selected: official WFM weights are not loaded")
    initial_checkpoint = None
    if args.init_checkpoint is not None:
        initial_checkpoint = load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model, args.mode)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={trainable_parameters}/{total_parameters} "
        f"random_train_lag={args.random_train_lag and args.fixed_lag is None} "
        f"fixed_lag={args.fixed_lag} horizon_steps={args.horizon_steps}"
    )
    verify_label_convention(train_data)
    grad_accum_steps = max(1, int(args.grad_accum_steps))

    lr = args.lr if args.lr is not None else (1e-3 if args.mode == "frozen" else 1e-4)
    if args.backbone_lr is not None and args.mode == "full":
        backbone_parameters = []
        task_parameters = []
        trainable_ids = {id(parameter) for parameter in trainable}
        for name, parameter in model.named_parameters():
            if id(parameter) not in trainable_ids:
                continue
            if name.startswith("backbone."):
                backbone_parameters.append(parameter)
            else:
                task_parameters.append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_parameters, "lr": args.backbone_lr},
                {"params": task_parameters, "lr": lr},
            ],
            weight_decay=1e-4,
        )
        print(
            f"discriminative learning rates: backbone={args.backbone_lr} "
            f"task={lr}"
        )
    else:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    initial_validation = {}
    if isinstance(initial_checkpoint, dict):
        initial_validation = initial_checkpoint.get("validation", {})
    if args.horizon_steps > 1 and initial_checkpoint is not None:
        # Score a starting checkpoint with the current horizon metric.
        initial_validation = evaluate(model, val_loader, device, amp_enabled)
        print(f"Initial multi-horizon validation: {initial_validation}")
    selection_key = (
        "accumulated_final_rmse" if args.horizon_steps > 1 else "rmse"
    )
    best = float(initial_validation.get(selection_key, "inf"))
    if initial_checkpoint is not None and best < float("inf"):
        # Keep the starting checkpoint if continuation is worse.
        torch.save(initial_checkpoint, args.output_dir / "best.pth")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"rotation_temporal {args.mode} {epoch}/{args.epochs}")
        for batch_index, batch in enumerate(progress):
            batch = move_batch(batch, device)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                raw_loss, _, _ = rotation_loss(
                    model,
                    batch,
                    args.turn_weight,
                    reverse_weight=args.reverse_weight,
                    accumulated_weight=args.accumulated_weight,
                )
            scaler.scale(raw_loss / grad_accum_steps).backward()
            should_step = (
                (batch_index + 1) % grad_accum_steps == 0
                or (batch_index + 1) == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running += float(raw_loss.detach())
            progress.set_postfix(loss=f"{float(raw_loss.detach()):.4f}")

        validation = evaluate(model, val_loader, device, amp_enabled)
        selection_metric = validation.get("accumulated_final_rmse", validation["rmse"])
        scheduler.step(selection_metric)
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": running / max(1, len(train_loader)),
            "validation": validation,
        }
        history.append(record)
        print(record)
        checkpoint = {
            "model": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "validation": validation,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "random_train_lag": args.random_train_lag,
            "turn_weight": args.turn_weight,
            "reverse_weight": args.reverse_weight,
            "accumulated_weight": args.accumulated_weight,
            "fixed_lag": args.fixed_lag,
            "horizon_steps": args.horizon_steps,
            "grad_accum_steps": grad_accum_steps,
            "input": "joint previous/current WFM patch tokens with temporal role embeddings",
            "architecture": args.architecture,
            "range_mode": args.range_mode,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if selection_metric < best - args.min_delta:
            best = selection_metric
            epochs_without_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(
                f"Saved new best checkpoint: selection_metric={best:.6f}"
            )
        else:
            epochs_without_improvement += 1
            print(
                f"No validation improvement for {epochs_without_improvement}/"
                f"{args.patience} epochs"
            )
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation metric stopped improving.")
                break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
