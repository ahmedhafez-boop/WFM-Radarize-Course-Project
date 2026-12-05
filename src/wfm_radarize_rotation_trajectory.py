"""Train a WFM rotation head with an explicit Radarize trajectory-loss term."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import (
    DATA_DIR,
    MAX_LAG,
    SUBSAMPLE_FACTOR,
    normalize_angle,
    normalize_range,
    load_splits,
)
from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    configure_trainable,
    load_compatible,
    move_batch,
)


PROJECT = Path(__file__).resolve().parents[1]


def wrap_torch(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class TrajectoryWindowDataset(Dataset):
    """Fixed-length consecutive windows matching Radarize's four-frame lag."""

    def __init__(self, files, window=32, stride=128, cache_dir=None, limit=None):
        self.files = [Path(path) for path in files]
        self.window = int(window)
        self.stride = int(stride)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.segments = []
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = int(data["time"].shape[0]) // SUBSAMPLE_FACTOR
            for start in range(0, max(0, count - self.window), self.stride):
                self.segments.append((file_index, start))
        if limit is not None:
            self.segments = self.segments[: int(limit)]
        self._last_file = None
        self._last_data = None

    def __len__(self):
        return len(self.segments)

    def _load(self, file_index):
        path = self.files[file_index]
        if self._last_file == path:
            return self._last_data
        cache_file = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"rotation_only_v1_normalized_{path.stem}.npz"
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                ranges = np.asarray(data["ranges"], dtype=np.float32)
                yaw = np.asarray(data["yaw"], dtype=np.float32)
        else:
            with np.load(path, allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
                ranges = np.stack(
                    [
                        normalize_range(data["radar_r_1"][indices]),
                        normalize_range(data["radar_r_3"][indices]),
                        normalize_range(data["radar_r_5"][indices]),
                    ],
                    axis=1,
                ).astype(np.float32, copy=False)
                from scipy.spatial.transform import Rotation

                yaw = Rotation.from_quat(data["pose_gt"][indices, 3:7]).as_euler("ZYX")[:, 0]
        self._last_file = path
        self._last_data = {"ranges": ranges, "yaw": np.asarray(yaw, dtype=np.float32)}
        return self._last_data

    def __getitem__(self, index):
        file_index, start = self.segments[index]
        data = self._load(file_index)
        positions = np.arange(start, start + self.window, dtype=np.int64)
        pair_positions = positions[MAX_LAG:]
        pairs = np.stack(
            [
                np.concatenate(
                    [data["ranges"][i - MAX_LAG], data["ranges"][i][::-1]], axis=0
                )
                for i in pair_positions
            ],
            axis=0,
        )
        target = np.asarray(
            [normalize_angle(data["yaw"][i] - data["yaw"][i - MAX_LAG]) for i in pair_positions],
            dtype=np.float32,
        )
        return {
            "pairs": torch.from_numpy(pairs).float(),
            "target": torch.from_numpy(target).float(),
            "yaw": torch.from_numpy(data["yaw"][positions]).float(),
        }


def trajectory_loss(prediction, target, yaw, drift_weight, turn_weight):
    weight = 1.0 + turn_weight * target.abs()
    direct = torch.sqrt((weight * (prediction - target).square()).sum() / weight.sum() + 1e-8)
    states = [yaw[:, i] for i in range(MAX_LAG)]
    for i in range(MAX_LAG, yaw.size(1)):
        states.append(states[i - MAX_LAG] + prediction[:, i - MAX_LAG])
    estimated = torch.stack(states, dim=1)
    drift_error = wrap_torch(estimated[:, MAX_LAG:] - yaw[:, MAX_LAG:])
    drift = torch.sqrt(drift_error.square().mean() + 1e-8)
    return direct + drift_weight * drift, direct, drift


@torch.inference_mode()
def evaluate(model, loader, device, drift_weight, turn_weight):
    model.eval()
    direct_values, drift_values, absolute_values = [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        shape = batch["pairs"].shape
        prediction = model(batch["pairs"].reshape(-1, *shape[2:])).reshape(shape[0], shape[1])
        _, direct, drift = trajectory_loss(
            prediction, batch["target"], batch["yaw"], drift_weight, turn_weight
        )
        direct_values.append(float(direct))
        drift_values.append(float(drift))
        absolute_values.append(float((prediction - batch["target"]).abs().mean()))
    return {
        "direct_rmse": float(np.mean(direct_values)),
        "trajectory_rmse": float(np.mean(drift_values)),
        "direct_mae": float(np.mean(absolute_values)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--train-stride", type=int, default=128)
    parser.add_argument("--val-stride", type=int, default=128)
    parser.add_argument("--drift-weight", type=float, default=0.25)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train = TrajectoryWindowDataset(
        splits["TRAIN_SPLIT"], args.window, args.train_stride, args.cache_dir
    )
    val = TrajectoryWindowDataset(splits["VAL_SPLIT"], args.window, args.val_stride, args.cache_dir)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=amp_enabled)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, pin_memory=amp_enabled)
    model = TemporalPairWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model, "frozen")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(f"device={device} train_segments={len(train)} val_segments={len(val)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = []
        for batch in tqdm(train_loader, desc=f"trajectory {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            shape = batch["pairs"].shape
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(batch["pairs"].reshape(-1, *shape[2:])).reshape(shape[0], shape[1])
                loss, direct, drift = trajectory_loss(
                    prediction, batch["target"], batch["yaw"], args.drift_weight, args.turn_weight
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running.append((float(loss), float(direct), float(drift)))
        validation = evaluate(model, val_loader, device, args.drift_weight, args.turn_weight)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean([x[0] for x in running])),
            "train_direct": float(np.mean([x[1] for x in running])),
            "train_drift": float(np.mean([x[2] for x in running])),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "model_type": "temporal",
            "architecture": "temporal_trajectory_loss",
            "epoch": epoch,
            "validation": validation,
            "input": "normalized polar range maps",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["trajectory_rmse"] < best:
            best = validation["trajectory_rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best trajectory checkpoint: {best:.6f}")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
