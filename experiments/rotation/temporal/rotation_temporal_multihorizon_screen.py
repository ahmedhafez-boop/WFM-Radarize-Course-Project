"""Train temporal WFM rotation with deployment and longer motion horizons."""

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
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import wfm_radarize_rotation_temporal as temporal


class MultiHorizonDataset(temporal.RadarizeRotationDataset):
    def __init__(self, files, stride, cache_dir, random_lag, horizons):
        self.horizons = tuple(int(x) for x in horizons)
        super().__init__(files, stride, cache_dir, random_lag=False)
        # Rebuild samples because the parent reserves only MAX_LAG=4 frames.
        self.samples = []
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = int(data["time"].shape[0]) // temporal.SUBSAMPLE_FACTOR
            self.samples.extend(
                (file_index, start)
                for start in range(0, max(0, count - max(self.horizons)), self.stride)
            )
        self.random_horizon = bool(random_lag)

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        data = self._load_sequence(self.files[file_index])
        lag = int(np.random.choice(self.horizons)) if self.random_horizon else max(self.horizons)
        end = start + lag
        pair = np.concatenate([data["ranges"][start], data["ranges"][end][::-1]], axis=0)
        delta = data["yaw"][end] - data["yaw"][start]
        target = np.arctan2(np.sin(delta), np.cos(delta))
        return {
            "range_pair": torch.from_numpy(pair.copy()).float(),
            "rotation": torch.tensor([target], dtype=torch.float32),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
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
    splits = temporal.load_splits()
    train = MultiHorizonDataset(
        splits["TRAIN_SPLIT"], args.train_stride, None, True, horizons=(4, 8)
    )
    val = MultiHorizonDataset(
        splits["VAL_SPLIT"], args.val_stride, None, False, horizons=(4,)
    )
    train_loader = DataLoader(
        train, batch_sampler=temporal.SequenceBatchSampler(train, args.batch_size, True), pin_memory=amp
    )
    val_loader = DataLoader(
        val, batch_sampler=temporal.SequenceBatchSampler(val, args.batch_size, False), pin_memory=amp
    )
    model = temporal.TemporalPairWFMRotation()
    temporal.load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = temporal.configure_trainable(model, "full")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(json.dumps({"device": str(device), "train_windows": len(train), "val_windows": len(val), "horizons": [4, 8]}))
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"multihorizon {epoch}/{args.epochs}"):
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
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(json.dumps(record))
        checkpoint = {"model": model.state_dict(), "architecture": "temporal_multihorizon", "epoch": epoch, "validation": validation, "horizons": [4, 8]}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.8f}")


if __name__ == "__main__":
    main()
