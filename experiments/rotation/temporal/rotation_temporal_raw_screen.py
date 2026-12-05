"""Screen the temporal WFM rotation model with Radarize-compatible raw inputs.

Radarize's official rotation dataloader feeds the stored range heatmaps directly
(their values are already in [0, 1]); it does not apply the per-frame z-score
used by the first WFM adaptation.  This script keeps the WFM backbone and the
same four-step temporal pair, changing only that input contract.
"""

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

import wfm_radarize_rotation_temporal as temporal


def raw_input(array: np.ndarray, mode: str = "raw01") -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    array = np.clip(array, 0.0, 1.0)
    if mode == "centered":
        array = 2.0 * array - 1.0
    return array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("raw01", "centered"), default="raw01")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    # Radarize-compatible preprocessing, deliberately bypassing the old cache.
    temporal.normalize_range = lambda x: raw_input(x, args.mode)
    splits = temporal.load_splits()
    train = temporal.RadarizeRotationDataset(
        splits["TRAIN_SPLIT"], args.train_stride, cache_dir=None, random_lag=True
    )
    val = temporal.RadarizeRotationDataset(
        splits["VAL_SPLIT"], args.val_stride, cache_dir=None, random_lag=False
    )
    train_loader = DataLoader(
        train,
        batch_sampler=temporal.SequenceBatchSampler(train, args.batch_size, True),
        pin_memory=amp,
    )
    val_loader = DataLoader(
        val,
        batch_sampler=temporal.SequenceBatchSampler(val, args.batch_size, False),
        pin_memory=amp,
    )

    model = temporal.TemporalPairWFMRotation()
    temporal.load_base(model)
    model.to(device)
    trainable = temporal.configure_trainable(model, "frozen")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")

    print(
        json.dumps(
            {
                "device": str(device),
                "input_mode": args.mode,
                "train_windows": len(train),
                "val_windows": len(val),
                "trainable": sum(p.numel() for p in trainable),
            }
        )
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"raw {args.mode} {epoch}/{args.epochs}"):
            batch = temporal.move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss, _, _ = temporal.rotation_loss(model, batch, turn_weight=4.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())

        validation = temporal.evaluate(model, val_loader, device, amp)
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "architecture": "temporal_raw",
            "input_mode": args.mode,
            "epoch": epoch,
            "validation": validation,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.8f}")


if __name__ == "__main__":
    main()
