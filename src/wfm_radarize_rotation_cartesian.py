"""Radar-aware Cartesian residual for the temporal WFM rotation estimator.

Radarize range maps are sampled in polar coordinates (range x azimuth).  This
module adds a small, zero-initialized CNN branch that sees a fixed
polar-to-Cartesian bird's-eye transform.  At initialization the branch is
exactly zero, so the checkpoint starts with the selected temporal WFM
predictions.  The official Radarize rotation network is not used.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_temporal import (
    IMAGE_SIZE,
    PROJECT,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    TemporalPairWFMRotation,
    evaluate,
    load_compatible,
    load_splits,
    move_batch,
    rotation_loss,
)


class CartesianResidualWFMRotation(TemporalPairWFMRotation):
    """Best temporal WFM plus an antisymmetric Cartesian radar residual."""

    def __init__(self):
        super().__init__()
        self.cartesian_encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.cartesian_pool = nn.AdaptiveAvgPool2d(1)
        self.cartesian_head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Preserve the temporal WFM checkpoint exactly at initialization.
        nn.init.zeros_(self.cartesian_head[-1].weight)
        nn.init.zeros_(self.cartesian_head[-1].bias)

        # Target grid: x/y are Cartesian coordinates in [-1, 1].  The source
        # image uses x=azimuth and y=range for grid_sample.
        height, width = 96, 88
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        radius = torch.sqrt(x.square() + y.square())
        angle = torch.atan2(y, x)
        grid = torch.stack([angle / np.pi, 2.0 * radius - 1.0], dim=-1)
        mask = (radius <= 1.0).to(torch.float32)
        self.register_buffer("polar_to_cart_grid", grid.unsqueeze(0))
        self.register_buffer("polar_to_cart_mask", mask.view(1, 1, height, width))

    def _polar_to_cartesian(self, frame):
        grid = self.polar_to_cart_grid.expand(frame.size(0), -1, -1, -1)
        cartesian = F.grid_sample(
            frame,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return cartesian * self.polar_to_cart_mask

    def _cartesian_residual(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        cartesian = torch.cat(
            [self._polar_to_cartesian(previous), self._polar_to_cartesian(current)],
            dim=1,
        )
        features = self.cartesian_encoder(cartesian)
        return self.cartesian_head(self.cartesian_pool(features).flatten(1))

    def forward(self, range_pair):
        base = super().forward(range_pair)
        reverse = self.reverse_pair(range_pair)
        residual = 0.5 * (
            self._cartesian_residual(range_pair)
            - self._cartesian_residual(reverse)
        )
        return base + residual


def configure_trainable(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in (model.cartesian_encoder, model.cartesian_head):
        for parameter in module.parameters():
            parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=32)
    parser.add_argument("--val-stride", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = RadarizeRotationDataset(
        splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir, args.random_train_lag
    )
    val_data = RadarizeRotationDataset(
        splits["VAL_SPLIT"], args.val_stride, args.cache_dir, False
    )
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        pin_memory=amp_enabled,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        pin_memory=amp_enabled,
    )
    model = CartesianResidualWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"trainable={sum(p.numel() for p in trainable)}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"cartesian residual {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss, _, _ = rotation_loss(model, batch, args.turn_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "model_type": "cartesian",
            "architecture": "temporal_cartesian_residual",
            "epoch": epoch,
            "validation": validation,
            "input": "normalized polar range maps plus fixed Cartesian residual branch",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.6f}")


if __name__ == "__main__":
    main()
