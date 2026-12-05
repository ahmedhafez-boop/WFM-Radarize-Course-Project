"""Radar-native temporal WFM rotation estimator.

Compared with the earlier temporal model, this version does not average the
three range channels before WFM.  It embeds r1/r3/r5 separately, adds learned
range and time roles, adds circular azimuth coordinates, and applies a small
cross-frame attention residual before the WFM transformer.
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
    PROJECT,
    IMAGE_SIZE,
    TemporalPairWFMRotation,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_compatible,
    load_splits,
    move_batch,
    rotation_loss,
    evaluate,
)


class RadarNativeTemporalWFM(TemporalPairWFMRotation):
    """Temporal WFM with separate range-channel patch embeddings."""

    def __init__(self, num_heads: int = 8):
        super().__init__()
        self.grid = IMAGE_SIZE // 16
        self.range_role = nn.Parameter(torch.zeros(3, 1, self.embed_size))
        nn.init.normal_(self.range_role, std=0.01)
        self.range_fusion = nn.Linear(3 * self.embed_size, self.embed_size, bias=False)
        with torch.no_grad():
            self.range_fusion.weight.zero_()
            eye = torch.eye(self.embed_size)
            for channel in range(3):
                start = channel * self.embed_size
                self.range_fusion.weight[:, start : start + self.embed_size].copy_(eye / 3.0)

        azimuth = torch.linspace(-np.pi, np.pi, self.grid)
        azimuth_grid = azimuth[None, :].repeat(self.grid, 1)
        self.azimuth_projection = nn.Linear(2, self.embed_size, bias=False)
        nn.init.zeros_(self.azimuth_projection.weight)
        self.register_buffer(
            "azimuth_position",
            torch.stack([torch.sin(azimuth_grid), torch.cos(azimuth_grid)], dim=-1),
        )

        self.cross_norm = nn.LayerNorm(self.embed_size)
        self.cross_attention = nn.MultiheadAttention(
            self.embed_size, num_heads, batch_first=True
        )
        # Zero initialization makes the new cross-frame branch an identity at
        # initialization; the optimizer learns it only when useful.
        nn.init.zeros_(self.cross_attention.out_proj.weight)
        nn.init.zeros_(self.cross_attention.out_proj.bias)

    def _encode_frame_channels(self, frames: torch.Tensor) -> torch.Tensor:
        """Return one fused patch-token sequence per frame."""
        n, channels, height, width = frames.shape
        if channels != 3:
            raise ValueError(f"Expected three range channels, got {channels}")
        single = frames.reshape(n * 3, 1, height, width)
        tokens, _ = self.backbone._tokens_from_vision(single)
        tokens = tokens.reshape(n, 3, tokens.shape[1], tokens.shape[2])
        tokens = tokens + self.range_role[None, :, :, :]
        patch_count = tokens.shape[2]
        tokens = tokens.permute(0, 2, 1, 3).reshape(n, patch_count, -1)
        tokens = self.range_fusion(tokens)
        azimuth = self.azimuth_projection(self.azimuth_position)
        azimuth = azimuth.reshape(1, self.grid * self.grid, self.embed_size)
        return tokens + azimuth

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
        tokens = self._encode_frame_channels(frames)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]

        previous_query = self.cross_norm(previous_tokens)
        current_query = self.cross_norm(current_tokens)
        previous_cross, _ = self.cross_attention(
            previous_query, current_query, current_query, need_weights=False
        )
        current_cross, _ = self.cross_attention(
            current_query, previous_query, previous_query, need_weights=False
        )
        previous_tokens = previous_tokens + previous_cross
        current_tokens = current_tokens + current_cross

        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1),
            dtype=torch.bool, device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode == "frozen":
        modules = (
            model.range_role,
            model.range_fusion,
            model.azimuth_projection,
            model.cross_norm,
            model.cross_attention,
            model.temporal_role,
            model.rotation_head,
        )
        for module in modules:
            parameters = [module] if isinstance(module, nn.Parameter) else module.parameters()
            for parameter in parameters:
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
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

    model = RadarNativeTemporalWFM().to(device)
    load_compatible(model, args.init_checkpoint)
    trainable = configure_trainable(model, args.mode)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={sum(p.numel() for p in trainable)}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"native_rotation {args.mode} {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss, _, _ = rotation_loss(model, batch, args.turn_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())

        validation = evaluate(model, val_loader, device, amp_enabled)
        scheduler.step(validation["rmse"])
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
            "architecture": "radar_native_temporal",
            "mode": args.mode,
            "epoch": epoch,
            "validation": validation,
            "input": "separate r1/r3/r5 patch embeddings with circular azimuth and cross-frame attention",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        if len(history) > args.patience and all(
            x["validation"]["rmse"] >= best for x in history[-args.patience:]
        ):
            print("Early stopping")
            break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
