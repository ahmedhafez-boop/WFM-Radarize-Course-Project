"""Screen common circular azimuth-shift augmentation for temporal WFM rotation."""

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
    configure_trainable,
    evaluate,
    load_compatible,
    load_splits,
    move_batch,
    rotation_loss,
)


class CircularAugmentedDataset(RadarizeRotationDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        shift = int(np.random.randint(0, item["range_pair"].shape[-1]))
        item["range_pair"] = torch.roll(item["range_pair"], shifts=shift, dims=-1)
        return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    splits = load_splits()
    train = CircularAugmentedDataset(
        splits["TRAIN_SPLIT"], args.train_stride, cache_dir=None, random_lag=True
    )
    val = RadarizeRotationDataset(
        splits["VAL_SPLIT"], args.val_stride, cache_dir=None, random_lag=False
    )
    train_loader = DataLoader(
        train, batch_sampler=SequenceBatchSampler(train, args.batch_size, True), pin_memory=amp
    )
    val_loader = DataLoader(
        val, batch_sampler=SequenceBatchSampler(val, args.batch_size, False), pin_memory=amp
    )
    model = TemporalPairWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model, "full")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    print(json.dumps({"device": str(device), "train_windows": len(train), "val_windows": len(val)}))
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"circular_aug {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss, _, _ = rotation_loss(model, batch, turn_weight=4.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
        validation = evaluate(model, val_loader, device, amp)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(json.dumps(record))
        checkpoint = {"model": model.state_dict(), "architecture": "temporal_circular_aug", "epoch": epoch, "validation": validation}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.8f}")


if __name__ == "__main__":
    main()
