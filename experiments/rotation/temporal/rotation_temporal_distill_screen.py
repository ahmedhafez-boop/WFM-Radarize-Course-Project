"""Temporal WFM rotation with ground-truth plus Radarize-teacher distillation."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[3]
_SRC_ROOT = _REPO_ROOT / 'src'
_EXPERIMENT_DIRS = (
    _REPO_ROOT / 'experiments' / 'pipeline',
    _REPO_ROOT / 'experiments' / 'rotation',
    _REPO_ROOT / 'experiments' / 'rotation' / 'temporal',
    _REPO_ROOT / 'experiments' / 'finetuning',
    _REPO_ROOT / 'experiments' / 'mapping',
    _REPO_ROOT / 'experiments' / 'evaluation',
)
for _path in (_REPO_ROOT, _SRC_ROOT, *_EXPERIMENT_DIRS):
    if str(_path) not in _sys.path:
        _sys.path.insert(0, str(_path))


import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_geometric import (
    RotationSequenceDataset,
    SequenceBatchSampler,
    load_splits,
    load_teacher,
    teacher_prediction,
    move_batch,
)
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible


def wrap_error(prediction, target):
    return torch.atan2(torch.sin(prediction - target), torch.cos(prediction - target))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        pair = torch.cat([batch["previous"], torch.flip(batch["current"][:, 0], dims=[1])], dim=1)
        predictions.append(model(pair).float().cpu().numpy().reshape(-1))
        targets.append(batch["target"][:, 0].float().cpu().numpy().reshape(-1))
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    error = np.arctan2(np.sin(prediction - target), np.cos(prediction - target))
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "correlation": float(np.corrcoef(prediction, target)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--teacher-weight", type=float, default=0.15)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train = RotationSequenceDataset(splits["TRAIN_SPLIT"], args.train_stride)
    val = RotationSequenceDataset(splits["VAL_SPLIT"], args.val_stride)
    train_loader = DataLoader(train, batch_sampler=SequenceBatchSampler(train, args.batch_size, True), pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, batch_sampler=SequenceBatchSampler(val, args.batch_size, False), pin_memory=device.type == "cuda")
    model = TemporalPairWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    teacher = load_teacher(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"distill {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            pair = torch.cat([batch["previous"], torch.flip(batch["current"][:, 0], dims=[1])], dim=1)
            target = batch["target"][:, 0]
            with torch.no_grad():
                teacher_target = teacher_prediction(teacher, batch["teacher_previous"], batch["teacher_current"][:, 0]).reshape_as(target)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(pair).reshape_as(target)
                gt_loss = F.smooth_l1_loss(wrap_error(prediction, target), torch.zeros_like(target))
                teacher_loss = F.smooth_l1_loss(wrap_error(prediction, teacher_target), torch.zeros_like(target))
                value = gt_loss + args.teacher_weight * teacher_loss
            scaler.scale(value).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(value.detach())

        validation = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(json.dumps(record))
        checkpoint = {"model": model.state_dict(), "architecture": "temporal_distill", "epoch": epoch, "validation": validation, "teacher_weight": args.teacher_weight}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.6f}")


if __name__ == "__main__":
    main()
