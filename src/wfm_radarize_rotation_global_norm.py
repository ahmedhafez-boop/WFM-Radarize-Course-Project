"""Test train-only global range normalization for temporal WFM rotation.

The original adaptation z-scored every frame independently.  This version
computes one mean/std per stored range channel using only the training split,
then applies those constants to train and validation (and later test) data.
Absolute echo-strength relationships are therefore retained without leaking
validation or test statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import (
    MAX_LAG,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
    normalize_angle,
)
from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    configure_trainable,
    load_compatible,
    move_batch,
    rotation_loss,
)


PROJECT = Path(__file__).resolve().parents[1]
CHANNEL_KEYS = ("radar_r_1", "radar_r_3", "radar_r_5")


def heatmap(array):
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.log1p(np.abs(array)).astype(np.float32)


def compute_global_stats(files, output):
    output = Path(output)
    if output.exists():
        return json.loads(output.read_text())
    sums = np.zeros(3, dtype=np.float64)
    squares = np.zeros(3, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    for path in tqdm(files, desc="computing train-only range statistics"):
        with np.load(path, allow_pickle=False) as data:
            for channel, key in enumerate(CHANNEL_KEYS):
                values = heatmap(data[key]).astype(np.float64, copy=False)
                sums[channel] += values.sum()
                squares[channel] += np.square(values).sum()
                counts[channel] += values.size
    mean = sums / counts
    variance = np.maximum(squares / counts - mean * mean, 1e-8)
    stats = {"mean": mean.tolist(), "std": np.sqrt(variance).tolist()}
    output.write_text(json.dumps(stats, indent=2))
    return stats


class GlobalNormDataset(RadarizeRotationDataset):
    def __init__(self, files, stats, stride, cache_dir, random_lag):
        self.global_mean = np.asarray(stats["mean"], dtype=np.float32)
        self.global_std = np.asarray(stats["std"], dtype=np.float32)
        super().__init__(files, stride=stride, cache_dir=cache_dir, random_lag=random_lag)

    def _cache_file(self, path):
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"rotation_global_log_v1_{path.stem}.npz"

    def _load_sequence(self, path):
        if self._cache_path == path:
            return self._cache
        cache_file = self._cache_file(path)
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                ranges = np.asarray(data["ranges"], dtype=np.float32)
                yaw = np.asarray(data["yaw"], dtype=np.float32)
        else:
            with np.load(path, allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), 2)
                normalized = []
                for channel, key in enumerate(CHANNEL_KEYS):
                    values = heatmap(data[key][indices])
                    values = (values - self.global_mean[channel]) / self.global_std[channel]
                    normalized.append(values.astype(np.float32, copy=False))
                ranges = np.stack(normalized, axis=1)
                from scipy.spatial.transform import Rotation

                pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
                yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0].astype(np.float32)
            if cache_file is not None:
                temporary = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.tmp.npz")
                np.savez_compressed(temporary, ranges=ranges, yaw=yaw)
                try:
                    temporary.replace(cache_file)
                except PermissionError:
                    if cache_file.exists():
                        temporary.unlink(missing_ok=True)
                    else:
                        raise
        self._cache = {"ranges": ranges, "yaw": yaw}
        self._cache_path = path
        return self._cache


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    absolute = squared = count = 0.0
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            _, estimate, target = rotation_loss(model, batch, turn_weight=0.0)
        error = estimate.float() - target.float()
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
        predictions.append(estimate.float().cpu().numpy().reshape(-1))
        targets.append(target.float().cpu().numpy().reshape(-1))
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return {
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
        "prediction_std": float(predictions.std()),
        "target_std": float(targets.std()),
        "correlation": float(np.corrcoef(predictions, targets)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    stats = compute_global_stats(
        splits["TRAIN_SPLIT"], PROJECT / "wfm_radarize_runs" / "global_log_range_stats.json"
    )
    cache = PROJECT / "wfm_radarize_rotation_cache"
    train_data = GlobalNormDataset(splits["TRAIN_SPLIT"], stats, args.train_stride, cache, True)
    val_data = GlobalNormDataset(splits["VAL_SPLIT"], stats, args.val_stride, cache, False)
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        pin_memory=amp_enabled,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        pin_memory=amp_enabled,
    )
    model = TemporalPairWFMRotation()
    saved = load_compatible(model, args.init_checkpoint)
    model.to(device)
    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"global_stats={stats}"
    )
    if args.eval_only:
        print({"validation": evaluate(model, val_loader, device, amp_enabled)})
        return

    trainable = configure_trainable(model, args.mode)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float(saved.get("validation", {}).get("rmse", "inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"global_norm {args.mode} {epoch}/{args.epochs}"):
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
        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(record)
        checkpoint = {
            "model": model.state_dict(),
            "model_type": "temporal",
            "mode": args.mode,
            "epoch": epoch,
            "validation": validation,
            "input": "global train-only log1p range mean/std normalization",
            "global_stats": stats,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        elif epoch >= args.patience:
            print("No validation improvement; stopping global-normalization screen")
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
