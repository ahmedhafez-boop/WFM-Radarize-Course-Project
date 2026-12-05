"""Temporal WFM rotation using native radar geometry instead of 224x224 warp.

The stored range heatmaps are 96x88.  The previous implementation resized them
to 224x224, which is convenient for the WFM image interface but changes the
range/azimuth aspect ratio.  This model keeps the native grid, uses the WFM
patch projection, and bilinearly interpolates the fixed 2-D positional
embedding from 14x14 patches to the actual 6x5 patch grid.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import (
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
)
from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    configure_trainable,
    load_compatible,
    move_batch,
    rotation_loss,
)


PROJECT = Path(__file__).resolve().parents[1]
PATCH = 16


class NativeResolutionTemporalWFMRotation(TemporalPairWFMRotation):
    """Same temporal WFM model, but with physically faithful patch geometry."""

    def __init__(self):
        super().__init__()
        # timm normally enforces the 224x224 construction size.  The radar
        # grid is exactly divisible by the 16-pixel patch size, so allowing a
        # different grid is safe; positional tokens are interpolated below.
        self.backbone.vis_patch_embed.strict_img_size = False

    def _native_tokens(self, images):
        images = self.frame_adapter(images)
        pad_h = (PATCH - images.shape[-2] % PATCH) % PATCH
        pad_w = (PATCH - images.shape[-1] % PATCH) % PATCH
        if pad_h or pad_w:
            # The heatmap is 96x88, so only eight zero-valued azimuth columns
            # are added.  This preserves the original aspect ratio much better
            # than stretching the whole image to a square.
            images = F.pad(images, (0, pad_w, 0, pad_h))
        tokens = self.backbone.vis_patch_embed(images)
        _, token_count, embed_size = tokens.shape
        grid_h = images.shape[-2] // PATCH
        grid_w = images.shape[-1] // PATCH
        position = self.backbone.vis_pos_embed[:, 1:]
        source_grid = int(position.shape[1] ** 0.5)
        position = position.reshape(1, source_grid, source_grid, embed_size)
        position = position.permute(0, 3, 1, 2)
        position = F.interpolate(
            position,
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        )
        position = position.permute(0, 2, 3, 1).reshape(1, token_count, embed_size)
        return tokens + position

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        previous_tokens, current_tokens = self._native_tokens(frames).chunk(2, dim=0)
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


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    absolute = squared = count = 0.0
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            _, estimate, target = rotation_loss(model, batch, turn_weight=0.0)
        error = estimate.float() - target.float()
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
        predictions.append(estimate.float().cpu().numpy().reshape(-1))
        targets.append(target.float().cpu().numpy().reshape(-1))
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return {
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
        "prediction_std": float(predictions.std()),
        "target_std": float(targets.std()),
        "correlation": float(np.corrcoef(predictions, targets)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = RadarizeRotationDataset(
        splits["TRAIN_SPLIT"],
        args.train_stride,
        PROJECT / "wfm_radarize_rotation_cache",
        True,
    )
    val_data = RadarizeRotationDataset(
        splits["VAL_SPLIT"],
        args.val_stride,
        PROJECT / "wfm_radarize_rotation_cache",
        False,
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
    model = NativeResolutionTemporalWFMRotation()
    saved = load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model, args.mode)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={sum(p.numel() for p in trainable)}/{total}"
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float(saved.get("validation", {}).get("rmse", "inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"native_resolution {args.mode} {epoch}/{args.epochs}")
        for batch in progress:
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
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "validation": validation,
        }
        history.append(record)
        print(record)
        checkpoint = {
            "model": model.state_dict(),
            "model_type": "native_resolution",
            "mode": args.mode,
            "epoch": epoch,
            "validation": validation,
            "input": "native 96x88 range geometry with interpolated WFM 2-D positional embedding",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        elif epoch >= args.patience:
            print("No validation improvement; stopping native-resolution screen")
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
