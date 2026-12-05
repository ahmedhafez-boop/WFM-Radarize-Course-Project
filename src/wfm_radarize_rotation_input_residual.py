"""Identity-preserving local radar input stem for temporal WFM rotation.

The best temporal checkpoint first mixes each three-channel range frame with a
1x1 adapter.  This adds a zero-initialized 3x3 residual convolution, allowing
local range/azimuth and cross-channel interactions while preserving the exact
old model at initialization.  The first screen trains only this new stem.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import RadarizeRotationDataset, SequenceBatchSampler, load_splits
from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    configure_trainable,
    load_compatible,
    move_batch,
    rotation_loss,
    IMAGE_SIZE,
)
import torch.nn.functional as F


PROJECT = Path(__file__).resolve().parents[1]


class InputResidualTemporalWFMRotation(TemporalPairWFMRotation):
    def __init__(self):
        super().__init__()
        self.input_residual = nn.Conv2d(3, 1, kernel_size=3, padding=1, bias=False)
        nn.init.zeros_(self.input_residual.weight)

    def _score(self, pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        adapted = self.frame_adapter(frames) + self.input_residual(frames)
        tokens, _ = self.backbone._tokens_from_vision(adapted)
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool, device=joint_tokens.device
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
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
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
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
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
    train_data = RadarizeRotationDataset(splits["TRAIN_SPLIT"], args.train_stride, PROJECT / "wfm_radarize_rotation_cache", True)
    val_data = RadarizeRotationDataset(splits["VAL_SPLIT"], args.val_stride, PROJECT / "wfm_radarize_rotation_cache", False)
    train_loader = DataLoader(train_data, batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True), pin_memory=amp_enabled)
    val_loader = DataLoader(val_data, batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False), pin_memory=amp_enabled)
    model = InputResidualTemporalWFMRotation()
    saved = load_compatible(model, args.init_checkpoint)
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.input_residual.parameters():
        parameter.requires_grad = True
    trainable = list(model.input_residual.parameters())
    print(f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} trainable={sum(p.numel() for p in trainable)}")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float(saved.get("validation", {}).get("rmse", "inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"input_residual {epoch}/{args.epochs}"):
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
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(record)
        checkpoint = {
            "model": model.state_dict(),
            "model_type": "input_residual",
            "epoch": epoch,
            "validation": validation,
            "input": "temporal WFM plus zero-initialized 3x3 radar input residual",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        elif epoch >= args.patience:
            print("No validation improvement; stopping input-residual screen")
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
