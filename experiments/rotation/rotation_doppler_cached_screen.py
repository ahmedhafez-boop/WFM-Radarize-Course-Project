"""Efficient Doppler-residual screen with the frozen WFM prediction cached once."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[2]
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from rotation_temporal_doppler_screen import DopplerRotationDataset
from wfm_radarize_rotation_temporal import (
    RawCorrelationAdaptedWFMRotation,
    RawCorrelationAzimuthWFMRotation,
    TemporalPairWFMRotation,
    SequenceBatchSampler,
    load_compatible,
    load_splits,
    move_batch,
)


class DopplerResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, doppler):
        forward = self.head(self.encoder(doppler).flatten(1))
        reverse = torch.cat([doppler[:, 2:], doppler[:, :2]], dim=1)
        backward = self.head(self.encoder(reverse).flatten(1))
        return 0.5 * (forward - backward)


@torch.inference_mode()
def cache_split(model, dataset, batch_size, device):
    # This is inference-only caching, so windows from different sequences can
    # be batched together.  The sequence-grouped sampler is needed for the
    # training protocol, but would create one tiny GPU batch per sequence here.
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    base_values, doppler_values, target_values = [], [], []
    for batch in tqdm(loader, desc="cache WFM predictions"):
        batch = move_batch(batch, device)
        base_values.append(model(batch["range_pair"]).float().cpu())
        doppler_values.append(batch["doppler_pair"].float().cpu())
        target_values.append(batch["rotation"].float().cpu())
    return (
        torch.cat(base_values),
        torch.cat(doppler_values),
        torch.cat(target_values),
    )


def metric(prediction, target):
    error = torch.atan2(torch.sin(prediction - target), torch.cos(prediction - target))
    return {
        "mae": float(error.abs().mean()),
        "rmse": float(error.square().mean().sqrt()),
        "correlation": float(np.corrcoef(prediction.numpy().reshape(-1), target.numpy().reshape(-1))[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("wfm_radarize_complete_cache"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-stride", type=int, default=64)
    parser.add_argument("--val-stride", type=int, default=32)
    parser.add_argument("--cache-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--base-model-type",
        choices=("temporal", "raw_correlation_adapted", "raw_correlation_azimuth"),
        default="temporal",
        help="Rotation model that supplies the frozen range-only base prediction.",
    )
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train = DopplerRotationDataset(splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir)
    val = DopplerRotationDataset(splits["VAL_SPLIT"], args.val_stride, args.cache_dir)
    base_class = {
        "temporal": TemporalPairWFMRotation,
        "raw_correlation_adapted": RawCorrelationAdaptedWFMRotation,
        "raw_correlation_azimuth": RawCorrelationAzimuthWFMRotation,
    }[args.base_model_type]
    base = base_class()
    load_compatible(base, args.init_checkpoint)
    base.to(device).eval()
    train_base, train_doppler, train_target = cache_split(base, train, args.cache_batch_size, device)
    val_base, val_doppler, val_target = cache_split(base, val, args.cache_batch_size, device)
    print(f"cached train={len(train_target)} val={len(val_target)}")
    baseline = metric(val_base, val_target)

    train_loader = DataLoader(TensorDataset(train_base, train_doppler, train_target), batch_size=args.batch_size, shuffle=True)
    residual = DopplerResidual().to(device)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        residual.train()
        running = 0.0
        for base_value, doppler, target in train_loader:
            base_value = base_value.to(device)
            doppler = doppler.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = base_value + residual(doppler)
                error = torch.atan2(torch.sin(prediction - target), torch.cos(prediction - target))
                weight = 1.0 + 4.0 * target.abs()
                value = torch.sqrt((weight * error.square()).sum() / weight.sum() + 1e-8)
            scaler.scale(value).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(value.detach())
        residual.eval()
        with torch.no_grad():
            validation_prediction = val_base.to(device) + residual(val_doppler.to(device)).float()
        validation = metric(validation_prediction.cpu(), val_target)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(json.dumps(record))
        checkpoint = {"model": residual.state_dict(), "architecture": "doppler_residual", "validation": validation, "base_checkpoint": str(args.init_checkpoint)}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    result = {
        "baseline": baseline,
        "history": history,
        "best_validation_rmse": best,
        "base_model_type": args.base_model_type,
    }
    (args.output_dir / "history.json").write_text(json.dumps(result, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
