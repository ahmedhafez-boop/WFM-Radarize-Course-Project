"""Add a small Doppler residual head to the selected temporal WFM rotation model."""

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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    SequenceBatchSampler,
    load_compatible,
    load_splits,
    move_batch,
)
from wfm_radarize_multitask import (
    MultiTaskRadarizeDataset,
    yaw_from_quaternion,
    wrap_angle,
)


class DopplerRotationDataset(Dataset):
    """Return Radarize's exact range pair plus previous/current Doppler maps."""

    def __init__(self, files, stride, cache_dir):
        self.base = MultiTaskRadarizeDataset(
            files, rotation_lag=8, stride=stride, cache_dir=cache_dir
        )
        self.files = self.base.files
        self.samples = self.base.samples

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        file_index, end = self.base.samples[index]
        path = self.base.files[file_index]
        data = self.base._load_sequence(path, self.base._needed_frames[file_index])
        current = data["positions"][end]
        previous = data["positions"][end - self.base.rotation_lag]
        frames = data["frames"]
        previous_range = frames[previous, 2:5]
        current_range = frames[current, 2:5]
        range_pair = np.concatenate(
            [previous_range, current_range[::-1]], axis=0
        ).astype(np.float32, copy=False)
        doppler_pair = np.concatenate(
            [frames[previous, :2], frames[current, :2]], axis=0
        ).astype(np.float32, copy=False)
        yaw_previous = yaw_from_quaternion(data["pose"][previous, 3:7][None])[0]
        yaw_current = yaw_from_quaternion(data["pose"][current, 3:7][None])[0]
        target = wrap_angle(yaw_current - yaw_previous)
        return {
            "range_pair": torch.from_numpy(range_pair),
            "doppler_pair": torch.from_numpy(doppler_pair),
            "rotation": torch.tensor([target], dtype=torch.float32),
        }


class DopplerAugmentedRotation(TemporalPairWFMRotation):
    """Temporal WFM plus an antisymmetric Doppler residual correction."""

    def __init__(self):
        super().__init__()
        self.doppler_encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.doppler_head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Start exactly at the selected range-only WFM model.
        nn.init.zeros_(self.doppler_head[-1].weight)
        nn.init.zeros_(self.doppler_head[-1].bias)

    def forward(self, range_pair, doppler_pair):
        base = super().forward(range_pair)
        forward_features = self.doppler_encoder(doppler_pair).flatten(1)
        reverse_doppler = torch.cat([doppler_pair[:, 2:], doppler_pair[:, :2]], dim=1)
        reverse_features = self.doppler_encoder(reverse_doppler).flatten(1)
        residual = 0.5 * (
            self.doppler_head(forward_features)
            - self.doppler_head(reverse_features)
        )
        return base + residual


def configure(model, train_doppler_only):
    for parameter in model.parameters():
        parameter.requires_grad = not train_doppler_only
    if train_doppler_only:
        for module in (model.doppler_encoder, model.doppler_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        predictions.append(
            model(batch["range_pair"], batch["doppler_pair"])
            .float().cpu().numpy().reshape(-1)
        )
        targets.append(batch["rotation"].float().cpu().numpy().reshape(-1))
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
    parser.add_argument("--cache-dir", type=Path, default=Path("wfm_radarize_complete_cache"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--full", action="store_true", help="Also fine-tune the WFM backbone.")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train = DopplerRotationDataset(splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir)
    val = DopplerRotationDataset(splits["VAL_SPLIT"], args.val_stride, args.cache_dir)
    train_loader = DataLoader(train, batch_sampler=SequenceBatchSampler(train.base, args.batch_size, True), pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, batch_sampler=SequenceBatchSampler(val.base, args.batch_size, False), pin_memory=device.type == "cuda")
    model = DopplerAugmentedRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure(model, train_doppler_only=not args.full)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(f"device={device} trainable={sum(p.numel() for p in trainable)} full={args.full}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"doppler rotation {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(batch["range_pair"], batch["doppler_pair"])
                error = torch.atan2(
                    torch.sin(prediction - batch["rotation"]),
                    torch.cos(prediction - batch["rotation"]),
                )
                weight = 1.0 + 4.0 * batch["rotation"].abs()
                value = torch.sqrt((weight * error.square()).sum() / weight.sum() + 1e-8)
            scaler.scale(value).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(value.detach())
        validation = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(json.dumps(record))
        checkpoint = {"model": model.state_dict(), "architecture": "temporal_doppler", "epoch": epoch, "validation": validation, "full": args.full}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.6f}")


if __name__ == "__main__":
    main()
