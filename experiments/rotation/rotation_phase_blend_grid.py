"""Validation-only blend of WFM rotation and an input azimuth-phase cue."""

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
LAG = 4
SHIFTS = np.arange(-20, 21)
# Fitted on the training split from the r3 range-channel circular shift.
PHASE_SCALE = 0.02167187
PHASE_BIAS = -0.00073762


def phase_prediction(previous, current):
    predictions = []
    for first, second in zip(previous, current):
        profile_a = first[1].mean(axis=0)  # r3
        profile_b = second[1].mean(axis=0)
        profile_a = (profile_a - profile_a.mean()) / (profile_a.std() + 1e-6)
        profile_b = (profile_b - profile_b.mean()) / (profile_b.std() + 1e-6)
        scores = np.asarray([np.mean(profile_a * np.roll(profile_b, shift)) for shift in SHIFTS])
        predictions.append(PHASE_SCALE * SHIFTS[int(np.argmax(scores))] + PHASE_BIAS)
    return np.asarray(predictions, dtype=np.float32)


def load_names():
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["VAL_SPLIT"]


@torch.inference_mode()
def collect(checkpoint, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPairWFMRotation()
    load_compatible(model, checkpoint)
    model.to(device).eval()
    rows = []
    for sequence in load_names():
        with np.load(DATA_DIR / f"{sequence}.npz", allow_pickle=False) as data:
            indices = np.arange(0, len(data["time"]), 2)
            ranges = np.stack(
                [normalize_range(data[name][indices]) for name in ("radar_r_1", "radar_r_3", "radar_r_5")],
                axis=1,
            ).astype(np.float32, copy=False)
            pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
        starts = np.arange(LAG, len(ranges))
        previous = ranges[starts - LAG]
        current = ranges[starts]
        pairs = np.stack([np.concatenate([a, b[::-1]], axis=0) for a, b in zip(previous, current)], axis=0)
        predictions = []
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
            predictions.append(model(batch).reshape(-1).float().cpu().numpy())
        target = wrap(yaw[starts] - yaw[starts - LAG])
        rows.append({
            "sequence": sequence,
            "wfm": np.concatenate(predictions),
            "phase": phase_prediction(previous, current),
            "target": target,
            "yaw": yaw,
        })
        print(f"Collected {sequence}: {len(starts)} windows")
    return rows


def evaluate(rows, blend, scale):
    errors = []
    drift = []
    for row in rows:
        prediction = scale * ((1.0 - blend) * row["wfm"] + blend * row["phase"])
        errors.extend(wrap(prediction - row["target"]))
        full = np.zeros(len(row["yaw"]), dtype=np.float64)
        full[LAG:] = prediction
        estimate = integrate_yaw(full, row["yaw"], 1.0, 0.0, 1.0)
        drift.append(float(np.abs(wrap(estimate[LAG:] - row["yaw"][LAG:])).mean()))
    errors = np.asarray(errors)
    return {"rmse": float(np.sqrt(np.mean(errors**2))), "mae": float(np.abs(errors).mean()), "mean_yaw_drift": float(np.mean(drift))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    rows = collect(args.checkpoint, args.batch_size)
    candidates = []
    for blend in np.arange(0.0, 0.51, 0.01):
        for scale in np.arange(0.95, 1.101, 0.005):
            candidates.append({"blend": float(blend), "scale": float(scale), **evaluate(rows, float(blend), float(scale))})
    candidates.sort(key=lambda item: (item["mean_yaw_drift"], item["rmse"]))
    result = {
        "phase_scale": PHASE_SCALE,
        "phase_bias": PHASE_BIAS,
        "best": candidates[0],
        "top10": candidates[:10],
        "baseline": evaluate(rows, 0.0, 1.0),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
