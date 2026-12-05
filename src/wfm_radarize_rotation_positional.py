"""Temporal positional CNN + WFM rotation model.

Each range-azimuth frame is encoded separately with a shared CNN that receives
the heatmap, explicit azimuth sine/cosine coordinates, a range coordinate, and
a previous/current role channel.  The two position-aware vectors are kept
separate and combined with concatenation, absolute interaction, and product;
the model does not represent time only as current-minus-previous.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_geometric import (
    BASE_LAG,
    IMAGE_SIZE,
    PhaseRotationWFM,
    RotationSequenceDataset,
    SequenceBatchSampler,
    evaluate,
    fit_calibration,
    load_initialization,
    load_splits,
    move_batch,
    rotation_loss,
    seed_everything,
)


class TemporalPositionalRotationWFM(nn.Module):
    """WFM frame features plus a position-preserving temporal CNN branch."""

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
        self.grid = IMAGE_SIZE // 16
        self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        self.azimuth_projection = nn.Linear(2, self.embed_size)
        with torch.no_grad():
            self.range_adapter.weight.fill_(1.0 / 6.0)

        # The CNN sees the three RA channels plus explicit physical coordinates
        # and a scalar identifying whether the frame is previous or current.
        self.temporal_cnn = nn.Sequential(
            nn.Conv2d(7, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
        )
        self.temporal_avg = nn.AdaptiveAvgPool2d(1)
        self.temporal_max = nn.AdaptiveMaxPool2d(1)
        self.cnn_size = 384
        self.frame_size = 3 * self.embed_size + self.cnn_size
        feature_size = 4 * self.frame_size
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(feature_size),
            nn.Linear(feature_size, self.embed_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.embed_size, 1),
        )

        azimuth = torch.linspace(-np.pi, np.pi, 88)
        az_grid = azimuth[None, :].repeat(96, 1)
        range_grid = torch.linspace(-1.0, 1.0, 96)[:, None].repeat(1, 88)
        self.register_buffer("input_position", torch.stack(
            [torch.sin(az_grid), torch.cos(az_grid), range_grid], dim=0
        ).unsqueeze(0))

        azimuth_wfm = torch.linspace(-np.pi, np.pi, self.grid)
        az_grid_wfm = azimuth_wfm[None, :].repeat(self.grid, 1)
        self.register_buffer(
            "azimuth_position",
            torch.stack([torch.sin(az_grid_wfm), torch.cos(az_grid_wfm)], dim=-1),
        )

    def _wfm_frame(self, frame):
        pair = torch.cat([frame, torch.flip(frame, dims=[1])], dim=1)
        pair = F.interpolate(
            pair, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        tokens, token_mask = self.backbone._tokens_from_vision(
            self.range_adapter(pair)
        )
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        cls = encoded[:, 0]
        patches = encoded[:, 1:].transpose(1, 2)
        patches = patches.reshape(-1, self.embed_size, self.grid, self.grid)
        position = self.azimuth_projection(self.azimuth_position)
        position = position.permute(2, 0, 1).unsqueeze(0)
        patches = patches + position
        return torch.cat(
            [cls, patches.mean(dim=(2, 3)), patches.std(dim=(2, 3), unbiased=False)],
            dim=1,
        )

    def _cnn_frame(self, frame, role):
        batch_size = frame.size(0)
        position = self.input_position.expand(batch_size, -1, -1, -1)
        role_map = torch.full(
            (batch_size, 1, frame.size(2), frame.size(3)),
            float(role),
            device=frame.device,
            dtype=frame.dtype,
        )
        features = self.temporal_cnn(torch.cat([frame, position, role_map], dim=1))
        return torch.cat(
            [self.temporal_avg(features).flatten(1), self.temporal_max(features).flatten(1)],
            dim=1,
        )

    def _frame_vector(self, frame, role):
        return torch.cat([self._wfm_frame(frame), self._cnn_frame(frame, role)], dim=1)

    def _score(self, previous, current):
        previous_vector = self._frame_vector(previous, 0.0)
        current_vector = self._frame_vector(current, 1.0)
        # Keep both absolute vectors. Interaction features add temporal
        # information without collapsing the frames to a subtraction.
        features = torch.cat(
            [
                previous_vector,
                current_vector,
                torch.abs(current_vector - previous_vector),
                previous_vector * current_vector,
            ],
            dim=1,
        )
        return self.rotation_head(features)

    def forward(self, previous, current):
        forward = self._score(previous, current)
        reverse = self._score(current, previous)
        return forward, reverse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train_data = RotationSequenceDataset(splits["TRAIN_SPLIT"], args.train_stride)
    val_data = RotationSequenceDataset(splits["VAL_SPLIT"], args.val_stride)
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = TemporalPositionalRotationWFM()
    load_initialization(model, args.init_checkpoint)
    model.to(device)
    trainable = list(model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.evaluate_only:
        best = torch.load(args.output_dir / "best.pth", map_location=device, weights_only=False)
        model.load_state_dict(best["model"], strict=True)
        calibrated = evaluate(model, None, val_loader, device, 0.0, False)
        calibration = fit_calibration(calibrated["predictions"], calibrated["targets"])
        (args.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
        (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        print("Validation calibration:", json.dumps(calibration))
        print("Best validation drift:", best.get("validation", {}).get("validation_yaw_trajectory_drift"))
        return

    best_drift = float("inf")
    no_improvement = 0
    history = []

    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"trainable={sum(p.numel() for p in trainable)}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"temporal positional rotation {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss, _, _ = rotation_loss(model, None, batch, device, 0.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        validation = evaluate(model, None, val_loader, device, 0.0, False)
        scheduler.step(validation["validation_yaw_trajectory_drift"])
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "validation": {
                key: value
                for key, value in validation.items()
                if key not in ("predictions", "targets")
            },
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "architecture": "temporal_positional",
            "initialization": "wfm_supervised_checkpoint",
            "validation": record["validation"],
            "teacher": None,
            "teacher_weight": 0.0,
            "input": "separate RA frame vectors + explicit range/azimuth/frame-role coordinates",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        drift = validation["validation_yaw_trajectory_drift"]
        if drift < best_drift:
            best_drift = drift
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best temporal-positional checkpoint: drift={best_drift:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping on validation yaw trajectory drift")
                break

    best = torch.load(args.output_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    calibrated = evaluate(model, None, val_loader, device, 0.0, False)
    calibration = fit_calibration(calibrated["predictions"], calibrated["targets"])
    (args.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print("Validation calibration:", json.dumps(calibration))
    print("Best validation drift:", best_drift)


if __name__ == "__main__":
    main()
