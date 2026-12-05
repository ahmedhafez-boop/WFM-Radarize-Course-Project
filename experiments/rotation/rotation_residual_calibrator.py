"""Fit a small train-only residual calibrator around a WFM rotation model.

The WFM checkpoint remains the rotation estimator.  The calibrator only learns
how much to correct that estimate from the WFM output and circular azimuth
correlation statistics computed from the same range heatmaps.  Training uses
Radarize train sequences; validation decides whether the correction is useful.
No Radarize rotation predictions are used.
"""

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
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from rotation_validation_grid import integrate_yaw, wrap
from wfm_radarize_rotation_only import normalize_range
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
SUBSAMPLE_FACTOR = 2
LAG = 4
SHIFTS = np.arange(-20, 21)


def load_names(split):
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"][split]


def feature_matrix(previous, current, prediction):
    """Return WFM prediction + cheap circular correlation features."""
    rows = []
    for prev_frame, curr_frame, estimate in zip(previous, current, prediction):
        values = [float(estimate)]
        for channel in range(3):
            a = prev_frame[channel].mean(axis=0)
            b = curr_frame[channel].mean(axis=0)
            a = (a - a.mean()) / (a.std() + 1e-6)
            b = (b - b.mean()) / (b.std() + 1e-6)
            scores = np.asarray([np.mean(a * np.roll(b, shift)) for shift in SHIFTS])
            order = np.argsort(scores)
            best = int(order[-1])
            second = int(order[-2])
            values.extend(
                [
                    float(SHIFTS[best] / 20.0),
                    float(scores[best]),
                    float(scores[best] - scores[second]),
                ]
            )
        rows.append(values)
    return np.asarray(rows, dtype=np.float64)


@torch.inference_mode()
def collect(model, split, stride, batch_size, device):
    rows = []
    for sequence in load_names(split):
        with np.load(DATA_DIR / f"{sequence}.npz", allow_pickle=False) as data:
            indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
            ranges = np.stack(
                [normalize_range(data[name][indices]) for name in ("radar_r_1", "radar_r_3", "radar_r_5")],
                axis=1,
            ).astype(np.float32, copy=False)
            pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]

        starts = np.arange(LAG, len(ranges), int(stride))
        pairs = np.stack(
            [np.concatenate([ranges[i - LAG], ranges[i][::-1]], axis=0) for i in starts],
            axis=0,
        ).astype(np.float32, copy=False)
        predictions = []
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
            predictions.append(model(batch).reshape(-1).float().cpu().numpy())
        prediction = np.concatenate(predictions)
        previous = ranges[starts - LAG]
        current = ranges[starts]
        features = feature_matrix(previous, current, prediction)
        target = wrap(yaw[starts] - yaw[starts - LAG])
        rows.append({"sequence": sequence, "starts": starts, "features": features, "target": target, "yaw": yaw})
        print(f"Collected {split} {sequence}: {len(starts)} windows")
    return rows


def stack(rows):
    return np.concatenate([row["features"] for row in rows]), np.concatenate([row["target"] for row in rows])


def fit_ridge(x, y, regularization):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1]) * regularization
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist()}


def apply_calibrator(features, calibrator):
    mean = np.asarray(calibrator["mean"])
    scale = np.asarray(calibrator["scale"])
    weights = np.asarray(calibrator["weights"])
    z = (features - mean) / scale
    return z @ weights[1:] + weights[0]


def evaluate(rows, calibrator=None):
    all_error = []
    drift = []
    for row in rows:
        prediction = row["features"][:, 0]
        if calibrator is not None:
            prediction = apply_calibrator(row["features"], calibrator)
        target = row["target"]
        all_error.extend(wrap(prediction - target))
        full = np.zeros(len(row["yaw"]), dtype=np.float64)
        full[row["starts"]] = prediction
        estimate = integrate_yaw(full, row["yaw"], 1.0, 0.0, 1.0)
        drift.append(float(np.abs(wrap(estimate[LAG:] - row["yaw"][LAG:])).mean()))
    error = np.asarray(all_error)
    return {"rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.abs(error).mean()), "mean_yaw_drift": float(np.mean(drift))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPairWFMRotation()
    load_compatible(model, args.checkpoint)
    model.to(device).eval()
    train = collect(model, "TRAIN_SPLIT", args.stride, args.batch_size, device)
    # Use every deployed four-keyframe window on validation so the drift score
    # represents the real exporter recurrence, even when training features are
    # subsampled for speed.
    validation = collect(model, "VAL_SPLIT", 1, args.batch_size, device)
    train_x, train_y = stack(train)
    results = {"baseline": evaluate(validation)}
    best = None
    for regularization in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        calibrator = fit_ridge(train_x, train_y, regularization)
        metrics = evaluate(validation, calibrator)
        results[f"ridge_{regularization:g}"] = metrics
        candidate = (metrics["mean_yaw_drift"], metrics["rmse"], calibrator, regularization)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "stride": args.stride,
        "train_windows": int(len(train_x)),
        "validation_windows": int(sum(len(row["target"]) for row in validation)),
        "validation_results": results,
        "best_regularization": best[3],
        "calibrator": best[2],
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "calibrator"}, indent=2))


if __name__ == "__main__":
    main()
