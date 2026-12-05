"""Validation-only confidence gate between WFM and a geometric radar expert.

The WFM prediction is the default.  A circular azimuth-correlation estimate is
allowed to contribute only when a logistic gate, trained on the training split,
judges that geometric estimate likely to be more reliable.  Gate thresholds
and a small output scale are selected on validation sequences only.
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
from sklearn.linear_model import LogisticRegression

from rotation_validation_grid import wrap
from wfm_radarize_rotation_temporal import RawCorrelationAdaptedWFMRotation, load_compatible
from wfm_radarize_rotation_only import normalize_range


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
SUBSAMPLE = 2
LAG = 4
SHIFTS = np.arange(-20, 21)


def phase_features(previous: np.ndarray, current: np.ndarray):
    """Return shift, peak sharpness, and peak correlation for one radar pair."""
    a = previous[1].mean(axis=0)
    b = current[1].mean(axis=0)
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    scores = np.asarray([np.mean(a * np.roll(b, shift)) for shift in SHIFTS])
    order = np.argsort(scores)
    best = int(order[-1])
    second = int(order[-2])
    return float(SHIFTS[best]), float(scores[best] - scores[second]), float(scores[best])


def collect(checkpoint: Path, names, batch_size: int, window_stride: int = 1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RawCorrelationAdaptedWFMRotation()
    load_compatible(model, checkpoint)
    model.to(device).eval()
    rows = []
    with torch.inference_mode():
        for sequence in names:
            with np.load(DATA_DIR / f"{sequence}.npz", allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), SUBSAMPLE)
                ranges = np.stack(
                    [normalize_range(data[name][indices]) for name in ("radar_r_1", "radar_r_3", "radar_r_5")],
                    axis=1,
                ).astype(np.float32, copy=False)
                pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
                yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]

            ends = np.arange(LAG, len(ranges), max(1, window_stride), dtype=np.int64)
            pairs = np.stack(
                [np.concatenate([ranges[i - LAG], ranges[i][::-1]], axis=0) for i in ends],
                axis=0,
            ).astype(np.float32, copy=False)
            prediction = []
            for start in range(0, len(pairs), batch_size):
                batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
                prediction.append(model(batch).float().cpu().numpy().reshape(-1))
            prediction = np.concatenate(prediction).astype(np.float64)
            phase = np.asarray([phase_features(ranges[i - LAG], ranges[i]) for i in ends])
            target = wrap(yaw[ends] - yaw[ends - LAG])
            rows.append(
                {
                    "sequence": sequence,
                    "wfm": prediction,
                    "phase_raw": phase[:, 0],
                    "margin": phase[:, 1],
                    "peak": phase[:, 2],
                    "target": target,
                    "yaw": yaw,
                    "window_stride": int(window_stride),
                }
            )
            print(f"Collected {sequence}: {len(prediction)} windows")
    return rows


def flatten(rows):
    return {key: np.concatenate([row[key] for row in rows]) for key in ("wfm", "phase_raw", "margin", "peak", "target")}


def fit_gate(train_rows):
    train = flatten(train_rows)
    design = np.column_stack(
        [train["margin"], train["peak"], np.abs(train["wfm"] - train["phase_raw"]), np.abs(train["wfm"])]
    )
    # Fit the simple phase-to-yaw calibration on training data only.
    X = np.column_stack([train["phase_raw"], np.ones(len(train["phase_raw"]))])
    phase_scale, phase_bias = np.linalg.lstsq(X, train["target"], rcond=None)[0]
    phase = phase_scale * train["phase_raw"] + phase_bias
    label = (np.abs(wrap(phase - train["target"])) < np.abs(wrap(train["wfm"] - train["target"]))).astype(np.int64)
    classifier = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
    classifier.fit(design, label)
    return classifier, float(phase_scale), float(phase_bias)


def integrate_drift(row, prediction, scale=1.0):
    full = np.zeros(len(row["yaw"]), dtype=np.float64)
    full[LAG:] = scale * prediction
    estimate = np.zeros_like(full)
    estimate[:LAG] = row["yaw"][:LAG]
    for index in range(LAG, len(full)):
        estimate[index] = wrap(estimate[index - LAG] + full[index])
    return float(np.abs(wrap(estimate[LAG:] - row["yaw"][LAG:])).mean())


def evaluate(rows, classifier, phase_scale, phase_bias, threshold, scale, gamma):
    errors = []
    drift = []
    for row in rows:
        phase = phase_scale * row["phase_raw"] + phase_bias
        design = np.column_stack(
            [row["margin"], row["peak"], np.abs(row["wfm"] - row["phase_raw"]), np.abs(row["wfm"])]
        )
        probability = classifier.predict_proba(design)[:, 1]
        weight = np.clip(probability, 0.0, 1.0) ** gamma
        weight = np.where(probability >= threshold, weight, 0.0)
        prediction = scale * ((1.0 - weight) * row["wfm"] + weight * phase)
        errors.extend(wrap(prediction - row["target"]).tolist())
        drift.append(integrate_drift(row, prediction))
    errors = np.asarray(errors)
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "mean_yaw_drift": float(np.mean(drift)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-window-stride", type=int, default=1)
    parser.add_argument("--val-window-stride", type=int, default=1)
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    train_rows = collect(args.checkpoint, config["TRAIN_SPLIT"], args.batch_size, args.train_window_stride)
    val_rows = collect(args.checkpoint, config["VAL_SPLIT"], args.batch_size, args.val_window_stride)
    classifier, phase_scale, phase_bias = fit_gate(train_rows)
    candidates = []
    for threshold in np.arange(0.45, 0.96, 0.05):
        for scale in np.arange(0.98, 1.081, 0.005):
            for gamma in (0.5, 1.0, 2.0, 4.0):
                result = evaluate(val_rows, classifier, phase_scale, phase_bias, threshold, float(scale), gamma)
                # threshold is intentionally applied after probability generation
                # by turning the soft gate off below the selected confidence.
                result["threshold"] = float(threshold)
                result["scale"] = float(scale)
                result["gamma"] = float(gamma)
                candidates.append(result)
    candidates.sort(key=lambda item: (item["mean_yaw_drift"], item["rmse"]))
    baseline = evaluate(val_rows, classifier, phase_scale, phase_bias, 1.0, 1.0, 1.0)
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "phase_scale": phase_scale,
        "phase_bias": phase_bias,
        "gate_coef": classifier.coef_.tolist(),
        "gate_intercept": classifier.intercept_.tolist(),
        "gate_classes": classifier.classes_.tolist(),
        "best": candidates[0],
        "top10": candidates[:10],
        "baseline_wfm": baseline,
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
