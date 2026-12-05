"""Exact-pair WFM rotation adaptation with a small Radarize teacher loss.

This is a controlled experiment only.  The WFM input and the deployed
exporter use the same Radarize pair contract; the official rotation network is
used only as a training-time teacher and is not used at inference.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import (
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
)
from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    load_compatible,
    move_batch,
)
from wfm_radarize_rotation_geometric import OFFICIAL_ROTATION


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "radarize_ae"))


class ExactTeacherDataset(RadarizeRotationDataset):
    """Parent dataset plus raw channels for the official Radarize teacher."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._raw_cache_path = None
        self._raw_cache = None

    def _load_raw(self, path):
        if self._raw_cache_path == path:
            return self._raw_cache
        with np.load(path, allow_pickle=False) as data:
            indices = np.arange(0, len(data["time"]), 2)
            raw = np.concatenate(
                [
                    data["radar_r_1"][indices],
                    data["radar_r_3"][indices],
                    data["radar_r_5"][indices],
                ],
                axis=1,
            ).astype(np.float32, copy=False)
        self._raw_cache_path = path
        self._raw_cache = raw
        return raw

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        path = self.files[file_index]
        lag = int(np.random.randint(1, 5)) if self.random_lag else 4
        data = self._load_sequence(path)
        previous = data["ranges"][start]
        current = data["ranges"][start + lag][::-1]
        pair = np.concatenate([previous, current], axis=0).copy()
        target = np.arctan2(
            np.sin(data["yaw"][start + lag] - data["yaw"][start]),
            np.cos(data["yaw"][start + lag] - data["yaw"][start]),
        )
        sample = {
            "range_pair": torch.from_numpy(pair).float(),
            "rotation": torch.tensor([target], dtype=torch.float32),
        }
        raw = self._load_raw(path)
        raw_pair = np.concatenate([raw[start], raw[start + lag][::-1]], axis=0)
        sample["teacher_pair"] = torch.from_numpy(raw_pair.copy()).float()
        return sample


def load_teacher(device):
    from radarize.rotnet.model import ECAResNet18

    saved = torch.load(OFFICIAL_ROTATION, map_location="cpu", weights_only=False)
    teacher = ECAResNet18(**saved["model_kwargs"])
    teacher.load_state_dict(saved["model_state_dict"])
    return teacher.to(device).eval()


@torch.inference_mode()
def teacher_prediction(teacher, pair):
    reverse = torch.flip(pair, dims=[1])
    scores = teacher(torch.cat([pair, reverse], dim=0)).reshape(2, -1)
    return (scores[0] - scores[1]) / 2.0


def circular_error(prediction, target):
    return torch.atan2(torch.sin(prediction - target), torch.cos(prediction - target))


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    prediction_values, target_values = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            prediction = model(batch["range_pair"]).reshape(-1)
        prediction_values.append(prediction.float().cpu().numpy())
        target_values.append(batch["rotation"].reshape(-1).float().cpu().numpy())
    prediction = np.concatenate(prediction_values)
    target = np.concatenate(target_values)
    error = np.arctan2(np.sin(prediction - target), np.cos(prediction - target))
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_std": float(prediction.std()),
        "target_std": float(target.std()),
        "correlation": float(np.corrcoef(prediction, target)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--teacher-weight", type=float, default=0.10)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    splits = load_splits()
    train = ExactTeacherDataset(
        splits["TRAIN_SPLIT"], stride=args.train_stride,
        cache_dir=PROJECT / "wfm_radarize_rotation_cache", random_lag=True,
    )
    val = ExactTeacherDataset(
        splits["VAL_SPLIT"], stride=args.val_stride,
        cache_dir=PROJECT / "wfm_radarize_rotation_cache", random_lag=False,
    )
    train_loader = DataLoader(
        train, batch_sampler=SequenceBatchSampler(train, args.batch_size, True),
        pin_memory=amp_enabled,
    )
    val_loader = DataLoader(
        val, batch_sampler=SequenceBatchSampler(val, args.batch_size, False),
        pin_memory=amp_enabled,
    )

    model = TemporalPairWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    teacher = load_teacher(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []

    print(
        f"device={device} train_windows={len(train)} val_windows={len(val)} "
        f"teacher_weight={args.teacher_weight}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"exact distill {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            with torch.no_grad():
                teacher_target = teacher_prediction(teacher, batch["teacher_pair"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(batch["range_pair"]).reshape(-1)
                gt = batch["rotation"].reshape(-1)
                gt_loss = F.smooth_l1_loss(circular_error(prediction, gt), torch.zeros_like(gt))
                teacher_loss = F.smooth_l1_loss(
                    circular_error(prediction, teacher_target), torch.zeros_like(gt)
                )
                loss = gt_loss + args.teacher_weight * teacher_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())

        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "model_type": "temporal",
            "architecture": "temporal_exact_pair_teacher_distillation",
            "epoch": epoch,
            "validation": validation,
            "teacher_weight": args.teacher_weight,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.6f}")


if __name__ == "__main__":
    main()
