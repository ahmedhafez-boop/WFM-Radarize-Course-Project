"""Select pure-WFM rotation deployment calibration on validation odometry only."""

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

from run_hybrid_odom_wfm_rotation_pair import (
    DATA_DIR,
    DEFAULT_FLOW,
    CONFIG_PATH,
    integrate_radarize_odom,
    load_flow,
    load_rotation,
    load_sequence,
    predict_rotation_sequence,
)
from wfm_radarize_rotation_only import normalize_angle


def validation_names():
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["VAL_SPLIT"]


def metrics(data, estimate):
    xy = np.asarray(data["pose_gt"])[:, :2]
    gt_yaw = np.asarray(data["pose_gt"])[:, 3:7]
    from scipy.spatial.transform import Rotation

    gt_yaw = Rotation.from_quat(gt_yaw).as_euler("ZYX")[:, 0]
    translation = np.linalg.norm(estimate[:, :2] - xy, axis=1)
    rotation = np.abs(normalize_angle(estimate[:, 2] - gt_yaw))
    return float(translation.mean()), float(rotation.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-type", default="temporal")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_rotation(args.checkpoint, device, args.model_type)
    rows = []
    with torch.inference_mode():
        for name in validation_names():
            data = load_sequence(DATA_DIR / f"{name}.npz")
            flow = load_flow(DEFAULT_FLOW, name)
            prediction = predict_rotation_sequence(model, data["ranges"], device, args.batch_size)
            rows.append((name, data, flow, prediction))
            print(f"Collected {name}: {len(prediction)} frames")

    candidates = []
    for scale in np.arange(0.96, 1.101, 0.005):
        for bias in np.arange(-0.004, 0.0041, 0.001):
            for alpha in (0.60, 0.70, 0.80, 0.90, 0.95, 1.00):
                translation, rotation = [], []
                for _, data, flow, prediction in rows:
                    _, estimate, _, _ = integrate_radarize_odom(
                        data,
                        flow,
                        model,
                        device,
                        rotation_scale=float(scale),
                        rotation_bias=float(bias),
                        rotation_smooth_alpha=float(alpha),
                        rotation_predictions=prediction,
                    )
                    t, r = metrics(data, estimate)
                    translation.append(t)
                    rotation.append(r)
                candidates.append(
                    {
                        "scale": float(scale),
                        "bias": float(bias),
                        "alpha": float(alpha),
                        "ape_translation": float(np.mean(translation)),
                        "ape_rotation": float(np.mean(rotation)),
                    }
                )

    # Select by validation trajectory quality, with rotation as the tie-breaker.
    candidates.sort(key=lambda x: (x["ape_translation"], x["ape_rotation"]))
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "validation_sequences": len(rows),
        "best": candidates[0],
        "top10": candidates[:10],
        "baseline": next(
            x for x in candidates
            if x["scale"] == 1.0 and x["bias"] == 0.0 and x["alpha"] == 1.0
        ),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
