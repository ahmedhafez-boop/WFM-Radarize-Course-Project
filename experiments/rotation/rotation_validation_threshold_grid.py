"""Validation-only deadband search for pure WFM rotation.

Small frame-level yaw estimates can be mostly noise while still accumulating
over a long trajectory.  This searches a scale, a circular low-pass factor,
and a zero deadband using only the official validation sequences.  It does not
inspect the 29 test sequences.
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

from wfm_radarize_rotation_only import normalize_range
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
SUBSAMPLE_FACTOR = 2
LAG = 4


def wrap(value):
    return np.arctan2(np.sin(value), np.cos(value))


def integrate_yaw(prediction, ground_truth, scale, bias, alpha, deadband):
    prediction = scale * prediction + bias
    prediction[np.abs(prediction) < deadband] = 0.0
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


def score(rows, scale, bias, alpha, deadband):
    drifts, ends = [], []
    for row in rows:
        estimate = integrate_yaw(row["prediction"].copy(), row["yaw"], scale, bias, alpha, deadband)
        error = np.abs(wrap(estimate[LAG:] - row["yaw"][LAG:]))
        drifts.append(float(error.mean()))
        ends.append(float(error[-1]))
    return {
        "mean_yaw_drift": float(np.mean(drifts)),
        "mean_end_error": float(np.mean(ends)),
        "max_end_error": float(np.max(ends)),
    }


@torch.inference_mode()
def collect(checkpoint, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPairWFMRotation()
    load_compatible(model, checkpoint)
    model.to(device).eval()
    names = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["VAL_SPLIT"]
    rows = []
    for sequence in names:
        with np.load(DATA_DIR / f"{sequence}.npz", allow_pickle=False) as data:
            indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
            ranges = np.stack(
                [normalize_range(data[name][indices]) for name in ("radar_r_1", "radar_r_3", "radar_r_5")],
                axis=1,
            ).astype(np.float32, copy=False)
            pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
        pairs = np.stack(
            [np.concatenate([ranges[i - LAG], ranges[i][::-1]], axis=0) for i in range(LAG, len(ranges))],
            axis=0,
        ).astype(np.float32, copy=False)
        predictions = []
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
            predictions.append(model(batch).float().cpu().numpy().reshape(-1))
        full = np.zeros_like(yaw, dtype=np.float32)
        full[LAG:] = np.concatenate(predictions)
        rows.append({"sequence": sequence, "prediction": full, "yaw": yaw})
        print(f"Collected {sequence}: {len(pairs)} windows")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    rows = collect(args.checkpoint, args.batch_size)
    candidates = []
    for scale in np.arange(0.95, 1.101, 0.005):
        for bias in (0.0,):
            for alpha in (0.70, 0.80, 0.90, 0.95, 1.00):
                for deadband in np.arange(0.0, 0.021, 0.002):
                    candidates.append({
                        "scale": float(scale),
                        "bias": float(bias),
                        "alpha": float(alpha),
                        "deadband": float(deadband),
                        **score(rows, float(scale), bias, float(alpha), float(deadband)),
                    })
    candidates.sort(key=lambda item: (item["mean_yaw_drift"], item["mean_end_error"]))
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "validation_sequences": len(rows),
        "best": candidates[0],
        "top20": candidates[:20],
        "baseline": score(rows, 1.0, 0.0, 1.0, 0.0),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
