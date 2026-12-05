"""Signed azimuth-mirror augmentation for temporal WFM rotation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import RadarizeRotationDataset, SequenceBatchSampler, load_splits
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible, move_batch, rotation_loss, evaluate


PROJECT = Path(__file__).resolve().parents[1]


class MirrorAugmentedDataset(RadarizeRotationDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        if np.random.random() < 0.5:
            # Mirror azimuth in both time frames, not the six-channel order.
            pair = item["range_pair"].reshape(2, 3, *item["range_pair"].shape[-2:])
            item["range_pair"] = pair.flip(-1).reshape_as(item["range_pair"])
            item["rotation"] = -item["rotation"]
        return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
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
    train_data = MirrorAugmentedDataset(splits["TRAIN_SPLIT"], args.train_stride, PROJECT / "wfm_radarize_rotation_cache", True)
    val_data = RadarizeRotationDataset(splits["VAL_SPLIT"], args.val_stride, PROJECT / "wfm_radarize_rotation_cache", False)
    train_loader = DataLoader(train_data, batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True), pin_memory=amp_enabled)
    val_loader = DataLoader(val_data, batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False), pin_memory=amp_enabled)
    model = TemporalPairWFMRotation()
    saved = load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = list(model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float(saved.get("validation", {}).get("rmse", "inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"mirror_aug {epoch}/{args.epochs}"):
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
        checkpoint = {"model": model.state_dict(), "model_type": "temporal", "augmentation": "azimuth_mirror_with_yaw_sign", "epoch": epoch, "validation": validation}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        elif epoch >= args.patience:
            print("No validation improvement; stopping mirror-augmentation screen")
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
