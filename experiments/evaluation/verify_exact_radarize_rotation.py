"""Verify Radarize's original rotation block with its exact test protocol."""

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


import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation


PROJECT = _REPO_ROOT
RADARIZE = PROJECT / "radarize_ae"
DATA = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG = RADARIZE / "configs" / "main_0.yaml"
CHECKPOINT = RADARIZE / "output_main_0" / "eca_rotnet18_135" / "eca_rotnet18_135.pth"
sys.path.insert(0, str(RADARIZE))
from radarize.rotnet.model import ECAResNet18  # noqa: E402


def normalize_angle(value):
    return np.arctan2(np.sin(value), np.cos(value))


def main():
    config = yaml.safe_load(CONFIG.read_text())
    sequences = config["DATASET"]["TEST_SPLIT"]
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = ECAResNet18(**saved["model_kwargs"])
    model.load_state_dict(saved["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    metrics = {}
    with torch.inference_mode():
        for sequence in sequences:
            with np.load(DATA / f"{sequence}.npz", allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), 2)
                ranges = np.concatenate(
                    [
                        data["radar_r_1"][indices],
                        data["radar_r_3"][indices],
                        data["radar_r_5"][indices],
                    ],
                    axis=1,
                ).astype(np.float32)
                pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
                yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]

            predictions = []
            targets = []
            for index in range(4, len(ranges)):
                keyframe = index - 4
                pair = np.concatenate(
                    [ranges[keyframe], ranges[index][::-1]], axis=0
                )
                reverse = pair[::-1].copy()
                x = torch.from_numpy(np.stack([pair, reverse])).to(device)
                forward, backward = model(x).reshape(2)
                prediction = float((forward - backward).cpu()) / 2.0
                target = float(normalize_angle(yaw[index] - yaw[keyframe]))
                predictions.append(prediction)
                targets.append(target)
            predictions = np.asarray(predictions)
            targets = np.asarray(targets)
            error = normalize_angle(predictions - targets)
            metrics[sequence] = {
                "frames": int(error.size),
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "prediction_std": float(predictions.std()),
                "target_std": float(targets.std()),
                "correlation": float(np.corrcoef(predictions, targets)[0, 1]),
            }

    result = {
        "method": "official Radarize ECAResNet18 rotation",
        "checkpoint": str(CHECKPOINT),
        "device": str(device),
        "subsample_factor": 2,
        "keyframe_lag": 4,
        "forward_reverse_average": True,
        "sequences": len(metrics),
        "mean_over_sequences": {
            key: float(np.mean([value[key] for value in metrics.values()]))
            for key in ("mae", "rmse", "prediction_std", "target_std", "correlation")
        },
        "per_sequence": metrics,
    }
    output = PROJECT / "wfm_radarize_runs" / "rotation_controlled"
    output.mkdir(parents=True, exist_ok=True)
    (output / "exact_radarize_rotation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "per_sequence"}, indent=2))


if __name__ == "__main__":
    main()
