"""Screen WFM-style FT2 adaptation for the temporal Radarize rotation task."""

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
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    evaluate,
    load_compatible,
    load_splits,
    move_batch,
    rotation_loss,
)


def configure_ft2(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable_modules = [
        model.frame_adapter,
        model.temporal_role,
        model.rotation_head,
        model.backbone.norm,
        model.backbone.blocks[-1],
        model.backbone.blocks[-2],
    ]
    for module in trainable_modules:
        parameters = [module] if isinstance(module, torch.nn.Parameter) else module.parameters()
        for parameter in parameters:
            parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train = RadarizeRotationDataset(splits["TRAIN_SPLIT"], args.train_stride, cache_dir=None, random_lag=True)
    val = RadarizeRotationDataset(splits["VAL_SPLIT"], args.val_stride, cache_dir=None, random_lag=False)
    train_loader = DataLoader(train, batch_sampler=SequenceBatchSampler(train, args.batch_size, True), pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, batch_sampler=SequenceBatchSampler(val, args.batch_size, False), pin_memory=device.type == "cuda")
    model = TemporalPairWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_ft2(model)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(f"trainable={sum(p.numel() for p in trainable)} total={sum(p.numel() for p in model.parameters())}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"FT2 {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                value, _, _ = rotation_loss(model, batch, 4.0)
            scaler.scale(value).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(value.detach())
        validation = evaluate(model, val_loader, device, device.type == "cuda")
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(json.dumps(record))
        checkpoint = {"model": model.state_dict(), "architecture": "temporal_ft2", "epoch": epoch, "validation": validation}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=float))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.6f}")


if __name__ == "__main__":
    main()
