"""Train and evaluate a validation-only adaptive temporal rotation gate.

The direct four-frame WFM estimate is usually the safest prediction.  A chain
of four one-frame estimates can be better for some radar windows and worse for
others.  This script learns that choice from the Radarize training split using
only radar-derived quality features, selects the gate on validation, and then
exports a frozen test odometry result.
"""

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
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from run_hybrid_odom_wfm_rotation_pair import (
    DATA_DIR,
    KF_DELAY,
    SUBSAMPLE_FACTOR,
    integrate_radarize_odom,
    load_flow,
    load_rotation,
    load_sequence,
    normalize_angle,
    reverse_frame,
    yaw2quat,
)


PROJECT = _REPO_ROOT
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
LAG = KF_DELAY


def wrap(values):
    return np.arctan2(np.sin(values), np.cos(values))


def phase_features(previous, current):
    """Simple circular azimuth correlation quality features."""
    previous = previous[1]
    current = current[1]
    if previous.ndim == 3:
        previous = previous.mean(axis=0)
        current = current.mean(axis=0)
    # Collapse range so the quality cue measures the circular azimuth shift,
    # rather than repeatedly correlating the full 2-D heatmap.
    if previous.ndim == 2:
        previous = previous.mean(axis=0)
        current = current.mean(axis=0)
    previous = (previous - previous.mean()) / (previous.std() + 1e-6)
    current = (current - current.mean()) / (current.std() + 1e-6)
    shifts = np.arange(-20, 21)
    # Vectorized circular shift along azimuth.  The earlier Python loop over
    # full 2-D arrays made calibration CPU-bound and unnecessarily slow.
    columns = (np.arange(current.shape[0])[None, :] - shifts[:, None]) % current.shape[0]
    shifted = current[columns]
    scores = np.mean(previous[None, :] * shifted, axis=1)
    order = np.argsort(scores)
    best = int(order[-1])
    second = int(order[-2])
    return float(shifts[best]), float(scores[best] - scores[second]), float(scores[best])


@torch.inference_mode()
def predict_pairs(model, ranges, ends, lag, device, batch_size):
    pairs = np.stack(
        [
            np.concatenate([ranges[i - lag], reverse_frame(ranges[i])], axis=0)
            for i in ends
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    predictions = []
    for start in range(0, len(pairs), batch_size):
        batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
        predictions.append(model(batch).reshape(-1).float().cpu().numpy())
    return np.concatenate(predictions).astype(np.float64, copy=False)


def collect(model, names, device, batch_size, stride):
    rows = []
    for name in names:
        data = load_sequence(DATA_DIR / f"{name}.npz", "normalized")
        ranges = data["ranges"]
        pose = np.asarray(data["pose_gt"], dtype=np.float64)
        yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
        ends = np.arange(LAG, len(ranges), max(1, int(stride)), dtype=np.int64)
        direct = predict_pairs(model, ranges, ends, LAG, device, batch_size)
        # Compute one-step predictions only for the one-step windows needed by
        # the sampled four-frame chains.  With stride 1 this is every frame;
        # with a larger fitting stride it avoids redundant inference.
        needed = {
            one_end
            for end in ends
            for one_end in range(max(1, int(end) - LAG + 1), int(end) + 1)
        }
        one_ends = np.asarray(sorted(needed), dtype=np.int64)
        one_sparse = predict_pairs(model, ranges, one_ends, 1, device, batch_size)
        one = np.zeros(len(ranges), dtype=np.float64)
        one[one_ends] = one_sparse
        chain = np.zeros(len(ranges), dtype=np.float64)
        for end in ends:
            # This is the same four-step composition used by the exporter.
            chain[end] = one[end - LAG + 1 : end + 1].sum()
        direct_full = np.zeros(len(ranges), dtype=np.float64)
        direct_full[ends] = direct
        phase = np.asarray(
            [phase_features(ranges[i - LAG], ranges[i]) for i in ends],
            dtype=np.float64,
        )
        target = wrap(yaw[ends] - yaw[ends - LAG])
        rows.append(
            {
                "name": name,
                "yaw": yaw,
                "ends": ends,
                "direct": direct_full,
                "chain": chain,
                "phase": phase,
                "target": target,
                "stride": int(stride),
            }
        )
        print(f"Collected {name}: {len(ends)} windows")
    return rows


def features(row):
    ends = row["ends"]
    direct = row["direct"][ends]
    chain = row["chain"][ends]
    phase = row["phase"]
    return np.column_stack(
        [
            phase[:, 1],
            phase[:, 2],
            np.abs(wrap(direct - chain)),
            np.abs(direct),
            np.abs(chain),
        ]
    )


def fit_gate(train_rows):
    x = np.concatenate([features(row) for row in train_rows])
    labels = np.concatenate(
        [
            (
                np.abs(wrap(row["chain"][row["ends"]] - row["target"]))
                < np.abs(wrap(row["direct"][row["ends"]] - row["target"]))
            ).astype(np.int64)
            for row in train_rows
        ]
    )
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(
        max_iter=500, class_weight="balanced", random_state=42
    )
    classifier.fit(scaler.transform(x), labels)
    return scaler, classifier


def integrate_drift(row, prediction):
    estimate = np.zeros_like(row["yaw"], dtype=np.float64)
    estimate[:LAG] = row["yaw"][:LAG]
    for index in range(LAG, len(estimate)):
        estimate[index] = normalize_angle(estimate[index - LAG] + prediction[index])
    error = wrap(estimate[LAG:] - row["yaw"][LAG:])
    return float(np.abs(error).mean())


def apply_gate(row, scaler, classifier, threshold, gamma, scale, alpha):
    x = scaler.transform(features(row))
    probability = classifier.predict_proba(x)[:, 1]
    weight = np.where(
        probability >= threshold, np.clip(probability, 0.0, 1.0) ** gamma, 0.0
    )
    ends = row["ends"]
    prediction = np.zeros_like(row["yaw"], dtype=np.float64)
    prediction[ends] = scale * (
        (1.0 - weight) * row["direct"][ends] + weight * row["chain"][ends]
    )
    if alpha < 1.0:
        state = None
        for index in ends:
            value = prediction[index]
            state = value if state is None else normalize_angle(
                alpha * value + (1.0 - alpha) * state
            )
            prediction[index] = state
    return prediction, probability


def score(rows, scaler, classifier, threshold, gamma, scale, alpha):
    errors = []
    drifts = []
    for row in rows:
        prediction, _ = apply_gate(
            row, scaler, classifier, threshold, gamma, scale, alpha
        )
        ends = row["ends"]
        errors.extend(wrap(prediction[ends] - row["target"]).tolist())
        drifts.append(integrate_drift(row, prediction))
    errors = np.asarray(errors)
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "mean_yaw_drift": float(np.mean(drifts)),
        "threshold": float(threshold),
        "gamma": float(gamma),
        "scale": float(scale),
        "alpha": float(alpha),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--flow-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument(
        "--max-train-sequences",
        type=int,
        default=12,
        help="Use a representative training subset to fit the small gate.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_rotation(args.checkpoint, device, "temporal")
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    train_names = config["TRAIN_SPLIT"]
    if args.max_train_sequences is not None:
        train_names = train_names[: args.max_train_sequences]
    train_rows = collect(model, train_names, device, args.batch_size, args.train_stride)
    val_rows = collect(model, config["VAL_SPLIT"], device, args.batch_size, args.val_stride)
    scaler, classifier = fit_gate(train_rows)

    candidates = []
    for threshold in np.arange(0.40, 0.91, 0.05):
        for gamma in (0.5, 1.0, 2.0):
            for scale in np.arange(0.98, 1.041, 0.01):
                for alpha in (0.5, 0.7, 0.85, 1.0):
                    candidates.append(
                        score(
                            val_rows,
                            scaler,
                            classifier,
                            float(threshold),
                            float(gamma),
                            float(scale),
                            float(alpha),
                        )
                    )
    candidates.sort(key=lambda item: (item["mean_yaw_drift"], item["rmse"]))
    baseline = score(val_rows, scaler, classifier, 1.0, 1.0, 1.0, 1.0)
    best = candidates[0]
    print(json.dumps({"baseline": baseline, "best": best}, indent=2))

    test_rows = collect(model, config["TEST_SPLIT"], device, args.batch_size, 1)
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    diagnostics_dir = args.output_root / f"{args.prefix}_rotation_predictions"
    odom_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    for row in test_rows:
        prediction, probability = apply_gate(
            row,
            scaler,
            classifier,
            best["threshold"],
            best["gamma"],
            best["scale"],
            best["alpha"],
        )
        data = load_sequence(DATA_DIR / f"{row['name']}.npz", "normalized")
        flow = load_flow(args.flow_dir, row["name"])
        timestamps, states, rotation_pred, rotation_gt = integrate_radarize_odom(
            data,
            flow,
            model,
            device,
            rotation_scale=1.0,
            rotation_predictions=prediction,
        )
        trajectory = np.concatenate(
            [
                timestamps[:, None],
                states[:, :2],
                np.zeros((len(states), 1)),
                yaw2quat(states[:, 2]),
            ],
            axis=1,
        )
        np.savetxt(odom_dir / f"{row['name']}.txt", trajectory, delimiter=" ")
        np.savez_compressed(
            diagnostics_dir / f"{row['name']}.npz",
            direct=row["direct"],
            chain=row["chain"],
            gate_probability=probability,
            rotation_pred=rotation_pred,
            rotation_gt=rotation_gt,
        )

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "train_sequences": len(train_rows),
        "validation_sequences": len(val_rows),
        "test_sequences": len(test_rows),
        "selection": best,
        "validation_baseline": baseline,
        "model": "temporal WFM direct/one-step adaptive uncertainty gate",
        "flow_dir": str(args.flow_dir),
        "scan_pipeline": "official Radarize U-Net supplied separately to Cartographer",
    }
    (args.output_root / f"{args.prefix}_gate_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
