"""Fine-tune the temporal WFM checkpoint on Radarize's native [0,1] inputs."""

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

import wfm_radarize_rotation_only as base
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible, load_splits, move_batch, rotation_loss, evaluate


PROJECT = Path(__file__).resolve().parents[1]


def raw01(array):
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    return np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=64)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    base.normalize_range = raw01
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = base.RadarizeRotationDataset(splits["TRAIN_SPLIT"], args.train_stride, cache_dir=None, random_lag=True)
    val_data = base.RadarizeRotationDataset(splits["VAL_SPLIT"], args.val_stride, cache_dir=None, random_lag=False)
    train_loader = DataLoader(train_data, batch_sampler=base.SequenceBatchSampler(train_data, args.batch_size, True), pin_memory=amp_enabled)
    val_loader = DataLoader(val_data, batch_sampler=base.SequenceBatchSampler(val_data, args.batch_size, False), pin_memory=amp_enabled)
    model = TemporalPairWFMRotation()
    saved = load_compatible(model, args.init_checkpoint)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float(saved.get("validation", {}).get("rmse", "inf"))
    history = []
    print(f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} input=raw01")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"raw01_full {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss, _, _ = rotation_loss(model, batch, args.turn_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(record)
        checkpoint = {"model": model.state_dict(), "model_type": "temporal", "input": "raw01", "epoch": epoch, "validation": validation}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
        elif epoch >= args.patience:
            print("No validation improvement; stopping raw-input screen")
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
