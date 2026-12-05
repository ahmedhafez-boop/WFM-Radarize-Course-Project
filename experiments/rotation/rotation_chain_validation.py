"""Validation-only test of composing short WFM rotation estimates.

The deployed Radarize recurrence consumes a four-subsample relative yaw.  This
script checks whether a pure WFM model is more stable when that yaw is built
from four one-subsample predictions (or two two-subsample predictions).  It
uses only the official validation split and never uses test labels.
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

from run_hybrid_odom_wfm_rotation_pair import load_rotation, load_sequence, reverse_frame
from wfm_radarize_rotation_only import normalize_angle

PROJECT = _REPO_ROOT
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
LAG = 4


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


@torch.inference_mode()
def predict_pairs(model, ranges, starts, lag, device, batch_size):
    pairs = np.stack(
        [np.concatenate([ranges[i - lag], reverse_frame(ranges[i])], axis=0) for i in starts],
        axis=0,
    ).astype(np.float32, copy=False)
    values = []
    for begin in range(0, len(pairs), batch_size):
        batch = torch.from_numpy(pairs[begin : begin + batch_size]).to(device)
        values.append(model(batch).reshape(-1).float().cpu().numpy())
    return np.concatenate(values)


def integrate_yaw(prediction, yaw, scale=1.0, alpha=1.0):
    prediction = scale * prediction
    if alpha < 1.0:
        filtered = np.zeros_like(prediction)
        state = None
        for i in range(LAG, len(prediction)):
            state = prediction[i] if state is None else wrap(
                alpha * prediction[i] + (1.0 - alpha) * state
            )
            filtered[i] = state
        prediction = filtered
    estimate = np.empty_like(yaw)
    estimate[:LAG] = yaw[:LAG]
    keyframes = list(yaw[:LAG])
    for i in range(LAG, len(yaw)):
        estimate[i] = wrap(keyframes[-LAG] + prediction[i])
        keyframes.append(estimate[i])
    return estimate


def score(rows, name, scale, alpha):
    drifts, ends, frame_rmses = [], [], []
    for row in rows:
        prediction = row[name]
        estimate = integrate_yaw(prediction, row["yaw"], scale, alpha)
        error = wrap(estimate[LAG:] - row["yaw"][LAG:])
        valid = np.isfinite(prediction[LAG:])
        drifts.append(float(np.abs(error[valid]).mean()))
        ends.append(float(np.abs(error[valid][-1])))
        frame_rmses.append(float(np.sqrt(np.mean(wrap(prediction[LAG:][valid] - row["target"] [LAG:][valid]) ** 2))))
    return {
        "method": name,
        "scale": float(scale),
        "alpha": float(alpha),
        "mean_yaw_drift": float(np.mean(drifts)),
        "mean_end_error": float(np.mean(ends)),
        "frame_rmse": float(np.mean(frame_rmses)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--model-type",
        choices=[
            "temporal",
            "cartesian",
            "correlation_residual",
            "local_input_residual",
            "deep_input_residual",
            "native_three_channel",
            "radar_frontend",
            "raw_correlation_residual",
            "raw_correlation_adapted",
            "raw_correlation_azimuth",
            "raw_correlation_re",
        ],
        default="temporal",
        help="Rotation model architecture stored in the checkpoint.",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_rotation(args.checkpoint, device, args.model_type)
    names = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["VAL_SPLIT"]
    rows = []
    for name in names:
        data = load_sequence(
            DATA_DIR / f"{name}.npz",
            include_re=args.model_type == "raw_correlation_re",
        )
        n = len(data["ranges"])
        yaw = np.unwrap(np.asarray(data["pose_gt"][:, 3:7])) if False else None
        from scipy.spatial.transform import Rotation
        yaw = Rotation.from_quat(data["pose_gt"][:, 3:7]).as_euler("ZYX")[:, 0]
        direct = np.zeros(n, dtype=np.float32)
        direct[LAG:] = predict_pairs(model, data["ranges"], np.arange(LAG, n), LAG, device, args.batch_size)
        one = np.zeros(n, dtype=np.float32)
        one[1:] = predict_pairs(model, data["ranges"], np.arange(1, n), 1, device, args.batch_size)
        chain1 = np.zeros(n, dtype=np.float32)
        for i in range(LAG, n):
            chain1[i] = one[i - LAG + 1 : i + 1].sum()
        two = np.zeros(n, dtype=np.float32)
        two[2:] = predict_pairs(model, data["ranges"], np.arange(2, n), 2, device, args.batch_size)
        chain2 = np.zeros(n, dtype=np.float32)
        for i in range(LAG, n):
            chain2[i] = two[i - 2] + two[i]
        target = np.zeros(n, dtype=np.float32)
        target[LAG:] = np.asarray([wrap(yaw[i] - yaw[i - LAG]) for i in range(LAG, n)], dtype=np.float32)
        rows.append({"sequence": name, "yaw": yaw, "target": target, "direct": direct, "chain1": chain1, "chain2": chain2})
        print(f"Collected {name}")

    candidates = []
    # Search calibration on validation only.  The exporter applies the same
    # scale/smoothing settings later; these values never use test labels.
    alpha_values = tuple(np.arange(0.50, 1.001, 0.05))
    scale_values = tuple(np.arange(0.94, 1.081, 0.01))
    for method in ("direct", "chain1", "chain2"):
        for blend in np.arange(0.0, 1.001, 0.1):
            if method == "direct":
                for scale in scale_values:
                    for alpha in alpha_values:
                        candidates.append(score(rows, method, float(scale), float(alpha)))
            else:
                for scale in scale_values:
                    for alpha in alpha_values:
                        for row in rows:
                            row["candidate"] = (1.0 - blend) * row["direct"] + blend * row[method]
                        result = score(rows, "candidate", float(scale), float(alpha))
                        result["method"] = f"blend_direct_{method}_{blend:.1f}"
                        result["blend"] = float(blend)
                        candidates.append(result)
    candidates.sort(key=lambda x: (x["mean_yaw_drift"], x["mean_end_error"]))
    baseline = score(rows, "direct", 1.0, 1.0)
    result = {"checkpoint": str(args.checkpoint.resolve()), "baseline": baseline, "best": candidates[0], "top20": candidates[:20]}
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
