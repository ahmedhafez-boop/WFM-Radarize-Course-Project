"""Temporal WFM rotation with a separate elevation-aware radar branch.

This experiment adds Radarize's ``radar_re_1/3/5`` channels to the existing
range-pair rotation model.  The new six-channel input adapter is initialized so
that its range half exactly reproduces the previous temporal model and its
elevation half starts at zero.  This makes the comparison controlled: any
validation change comes from learning to use the additional radar information.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from wfm_radarize_rotation_temporal import (
    PROJECT,
    BASE_CHECKPOINT,
    IMAGE_SIZE,
    MAX_LAG,
    SUBSAMPLE_FACTOR,
    SequenceBatchSampler,
    TemporalPairWFMRotation,
    evaluate,
    load_base,
    load_compatible,
    load_splits,
    move_batch,
)


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def normalize_range(array):
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.log1p(np.abs(array)).astype(np.float32)
    mean = array.mean(axis=(1, 2), keepdims=True)
    std = array.std(axis=(1, 2), keepdims=True)
    return np.where(std > 1e-6, (array - mean) / std, array).astype(np.float32)


class RangeElevationRotationDataset(Dataset):
    def __init__(self, files, stride=1, cache_dir=None, random_lag=False):
        self.files = [Path(path) for path in files]
        self.stride = int(stride)
        self.random_lag = bool(random_lag)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self._cache_path = None
        self._cache = None
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = int(data["time"].shape[0]) // SUBSAMPLE_FACTOR
            self.samples.extend(
                (file_index, start)
                for start in range(0, max(0, count - MAX_LAG), self.stride)
            )

    def __len__(self):
        return len(self.samples)

    def _load_sequence(self, path):
        if self._cache_path == path:
            return self._cache
        cache_file = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"rotation_range_elevation_v1_{path.stem}.npz"
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                ranges = np.asarray(data["ranges"])
                elevation = np.asarray(data["elevation"])
                yaw = np.asarray(data["yaw"])
        else:
            with np.load(path, allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
                ranges = np.stack(
                    [normalize_range(data[name][indices]) for name in
                     ("radar_r_1", "radar_r_3", "radar_r_5")], axis=1
                )
                elevation = np.stack(
                    [normalize_range(data[name][indices]) for name in
                     ("radar_re_1", "radar_re_3", "radar_re_5")], axis=1
                )
                pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
                yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
            if cache_file is not None:
                temporary = cache_file.with_suffix(f".{id(self)}.tmp.npz")
                # Uncompressed NPZ is much faster to create and load for this
                # local cache; the source dataset remains untouched.
                np.savez(temporary, ranges=ranges, elevation=elevation, yaw=yaw)
                temporary.replace(cache_file)
        self._cache = {"ranges": ranges, "elevation": elevation, "yaw": yaw}
        self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        sequence = self._load_sequence(self.files[file_index])
        lag = int(np.random.randint(1, MAX_LAG + 1)) if self.random_lag else MAX_LAG
        end = start + lag
        previous_range = sequence["ranges"][start]
        current_range = sequence["ranges"][end][::-1]
        previous_elevation = sequence["elevation"][start]
        current_elevation = sequence["elevation"][end][::-1]
        return {
            "range_pair": torch.from_numpy(
                np.concatenate([previous_range, current_range], axis=0).copy()
            ).float(),
            "elevation_pair": torch.from_numpy(
                np.concatenate([previous_elevation, current_elevation], axis=0).copy()
            ).float(),
            "rotation": torch.tensor(
                [normalize_angle(sequence["yaw"][end] - sequence["yaw"][start])],
                dtype=torch.float32,
            ),
        }


class RangeElevationTemporalWFM(TemporalPairWFMRotation):
    def __init__(self):
        super().__init__()
        old_adapter = self.frame_adapter
        self.frame_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.frame_adapter.weight.zero_()
            self.frame_adapter.weight[:, :3] = old_adapter.weight
        self.elevation_gain = nn.Parameter(torch.tensor(0.10))

    def _score(self, pair, elevation_pair):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        previous_elevation = elevation_pair[:, :3]
        current_elevation = torch.flip(elevation_pair[:, 3:], dims=[1])
        range_frames = torch.cat([previous, current], dim=0)
        elevation_frames = torch.cat([previous_elevation, current_elevation], dim=0)
        range_frames = F.interpolate(
            range_frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        elevation_frames = F.interpolate(
            elevation_frames, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        # The first three channels preserve the old model.  The last three are
        # a separate elevation-aware branch controlled by a learnable gain.
        images = torch.cat([range_frames, self.elevation_gain * elevation_frames], dim=1)
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(images))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1), dtype=torch.bool, device=joint_tokens.device
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])

    def forward(self, pair, elevation_pair):
        reverse_pair = self.reverse_pair(pair)
        reverse_elevation = self.reverse_pair(elevation_pair)
        # Encode both directions in one transformer call, matching the
        # efficient forward/reverse implementation of the temporal baseline.
        scores = self._score(
            torch.cat([pair, reverse_pair], dim=0),
            torch.cat([elevation_pair, reverse_elevation], dim=0),
        )
        forward, reverse = scores.chunk(2, dim=0)
        return (forward - reverse) / 2.0


def rotation_loss(model, batch, turn_weight):
    prediction = model(batch["range_pair"], batch["elevation_pair"])
    target = batch["rotation"]
    weight = 1.0 + turn_weight * target.abs()
    error = prediction - target
    loss = torch.sqrt((weight * error.square()).sum() / weight.sum() + 1e-8)
    return loss, prediction, target


@torch.inference_mode()
def evaluate_range_elevation(model, loader, device, amp_enabled):
    model.eval()
    total_loss = absolute = squared = count = 0.0
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            loss, estimate, target = rotation_loss(model, batch, turn_weight=0.0)
        error = estimate.float() - target.float()
        total_loss += float(loss)
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
        predictions.append(estimate.float().cpu().numpy().reshape(-1))
        targets.append(target.float().cpu().numpy().reshape(-1))
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return {
        "loss": total_loss / max(1, len(loader)),
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
        "prediction_std": float(predictions.std()),
        "target_std": float(targets.std()),
        "correlation": float(np.corrcoef(predictions, targets)[0, 1]),
    }


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode == "frozen":
        for module in (model.frame_adapter, model.rotation_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
        model.temporal_role.requires_grad = True
        model.elevation_gain.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("frozen", "full"), default="frozen")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    parser.add_argument(
        "--init-checkpoint", type=Path,
        default=PROJECT / "wfm_radarize_runs" / "rotation_temporal_continued_50" / "best.pth",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT / "wfm_radarize_runs" / "rotation_range_elevation_screening",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = RangeElevationRotationDataset(
        splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir, random_lag=True
    )
    val_data = RangeElevationRotationDataset(
        splits["VAL_SPLIT"], args.val_stride, args.cache_dir, random_lag=False
    )
    loader_options = {"num_workers": 0, "pin_memory": amp_enabled}
    train_loader = DataLoader(
        train_data, batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True), **loader_options
    )
    val_loader = DataLoader(
        val_data, batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False), **loader_options
    )

    model = RangeElevationTemporalWFM()
    if args.init_checkpoint.exists():
        load_compatible(model, args.init_checkpoint)
    else:
        load_base(model)
    model.to(device)
    trainable = configure_trainable(model, args.mode)
    trainable_count = sum(parameter.numel() for parameter in trainable)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={trainable_count}/{total_count} "
        f"elevation_gain={float(model.elevation_gain.detach()):.4f}"
    )

    lr = args.lr if args.lr is not None else (1e-3 if args.mode == "frozen" else 3e-5)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    no_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"range+elevation {args.mode} {epoch}/{args.epochs}")
        for batch in progress:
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
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        validation = evaluate_range_elevation(model, val_loader, device, amp_enabled)
        scheduler.step(validation["rmse"])
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": running / max(1, len(train_loader)),
            "elevation_gain": float(model.elevation_gain.detach()),
            "validation": validation,
        }
        history.append(record)
        print(record)
        checkpoint = {
            "model": model.state_dict(),
            "method": "temporal WFM with separate range/elevation-aware radar input",
            "epoch": epoch,
            "validation": validation,
            "trainable_parameters": trainable_count,
            "total_parameters": total_count,
            "mode": args.mode,
            "input": "range pair plus radar_re elevation-aware pair",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping: validation metric stopped improving.")
                break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
