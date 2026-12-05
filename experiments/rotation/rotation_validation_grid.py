"""Validation-only calibration search for the pure WFM rotation checkpoint.

This script does not use Radarize predictions.  It evaluates a WFM checkpoint
on the official validation sequences and searches only simple deployment
parameters: scale, bias, and circular smoothing.  The selected parameters can
then be passed to ``run_hybrid_odom_wfm_rotation_pair.py`` for the untouched
29-sequence test.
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

from wfm_radarize_rotation_only import normalize_angle, normalize_range
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
SUBSAMPLE_FACTOR = 2
LAG = 4


def load_validation_names():
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    return config["VAL_SPLIT"]


def wrap(value):
    return np.arctan2(np.sin(value), np.cos(value))


def integrate_yaw(prediction, ground_truth, scale, bias, alpha):
    """Mirror Radarize's four-keyframe yaw recurrence without translation."""
    prediction = scale * prediction + bias
    if alpha < 1.0:
        filtered = np.empty_like(prediction)
        filtered[:LAG] = 0.0
        state = None
        for index in range(LAG, len(prediction)):
            value = prediction[index]
            state = value if state is None else wrap(alpha * value + (1.0 - alpha) * state)
            filtered[index] = state
        prediction = filtered

    estimate = np.empty_like(ground_truth)
    estimate[:LAG] = ground_truth[:LAG]
    keyframes = list(ground_truth[:LAG])
    for index in range(LAG, len(ground_truth)):
        estimate[index] = wrap(keyframes[-LAG] + prediction[index])
        keyframes.append(estimate[index])
    return estimate


def score(rows, scale, bias, alpha):
    per_sequence = []
    end_errors = []
    for row in rows:
        estimate = integrate_yaw(row["prediction"], row["yaw"], scale, bias, alpha)
        error = np.abs(wrap(estimate[LAG:] - row["yaw"][LAG:]))
        per_sequence.append(float(error.mean()))
        end_errors.append(float(error[-1]))
    return {
        "mean_yaw_drift": float(np.mean(per_sequence)),
        "mean_end_error": float(np.mean(end_errors)),
        "max_end_error": float(np.max(end_errors)),
    }


@torch.inference_mode()
def collect_predictions(checkpoint, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPairWFMRotation()
    load_compatible(model, checkpoint)
    model.to(device).eval()
    rows = []
    names = load_validation_names()

    for sequence in names:
        with np.load(DATA_DIR / f"{sequence}.npz", allow_pickle=False) as data:
            indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
            ranges = np.stack(
                [normalize_range(data[name][indices]) for name in ("radar_r_1", "radar_r_3", "radar_r_5")],
                axis=1,
            ).astype(np.float32, copy=False)
            pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]

        pairs = []
        for index in range(LAG, len(ranges)):
            pairs.append(np.concatenate([ranges[index - LAG], ranges[index][::-1]], axis=0))
        predictions = []
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(np.asarray(pairs[start : start + batch_size])).to(device)
            predictions.append(model(batch).float().cpu().numpy().reshape(-1))
        full_prediction = np.zeros_like(yaw, dtype=np.float32)
        full_prediction[LAG:] = np.concatenate(predictions)
        rows.append({"sequence": sequence, "prediction": full_prediction, "yaw": yaw})
        print(f"Collected {sequence}: {len(pairs)} windows")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    rows = collect_predictions(args.checkpoint, args.batch_size)
    candidates = []
    scales = np.arange(0.90, 1.151, 0.005)
    biases = np.arange(-0.006, 0.0061, 0.002)
    alphas = (0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
    for scale in scales:
        for bias in biases:
            for alpha in alphas:
                metrics = score(rows, float(scale), float(bias), float(alpha))
                candidates.append({"scale": float(scale), "bias": float(bias), "alpha": float(alpha), **metrics})

    candidates.sort(key=lambda item: (item["mean_yaw_drift"], item["mean_end_error"]))
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "validation_sequences": len(rows),
        "best": candidates[0],
        "top10": candidates[:10],
        "baseline": score(rows, 1.0, 0.0, 1.0),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
