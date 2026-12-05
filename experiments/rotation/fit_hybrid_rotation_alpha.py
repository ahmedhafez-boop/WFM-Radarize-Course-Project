"""Fit an official-Radarize/WFM rotation blend using validation sequences only."""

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
DATA = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
OFFICIAL_CHECKPOINT = (
    PROJECT / "radarize_ae" / "output_main_0" / "eca_rotnet18_135" / "eca_rotnet18_135.pth"
)
WFM_CHECKPOINT = PROJECT / "wfm_radarize_runs" / "rotation_temporal_continued_50" / "best.pth"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "radarize_ae"))

from radarize.rotnet.model import ECAResNet18  # noqa: E402
from wfm_radarize_rotation_only import normalize_range  # noqa: E402
from wfm_radarize_rotation_temporal import (  # noqa: E402
    TemporalPairWFMRotation,
    load_compatible,
    load_base,
)


def normalize_angle(value):
    return np.arctan2(np.sin(value), np.cos(value))


def main():
    config = yaml.safe_load(CONFIG.read_text())
    sequences = config["DATASET"]["VAL_SPLIT"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    official_saved = torch.load(OFFICIAL_CHECKPOINT, map_location="cpu", weights_only=False)
    official = ECAResNet18(**official_saved["model_kwargs"])
    official.load_state_dict(official_saved["model_state_dict"])
    official.to(device).eval()

    wfm = TemporalPairWFMRotation()
    load_base(wfm)
    load_compatible(wfm, WFM_CHECKPOINT)
    wfm.to(device).eval()

    official_predictions, wfm_predictions, targets = [], [], []
    with torch.inference_mode():
        for sequence in sequences:
            with np.load(DATA / f"{sequence}.npz", allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), 2)
                raw = np.concatenate(
                    [
                        data["radar_r_1"][indices],
                        data["radar_r_3"][indices],
                        data["radar_r_5"][indices],
                    ],
                    axis=1,
                )[:, :3].astype(np.float32)
                normalized = np.stack(
                    [normalize_range(raw[:, i]) for i in range(3)], axis=1
                )
                pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
                yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]

            pairs_raw, pairs_wfm, pair_targets = [], [], []
            for index in range(4, len(raw)):
                keyframe = index - 4
                raw_pair = np.concatenate([raw[keyframe], raw[index][::-1]], axis=0)
                wfm_pair = np.concatenate(
                    [normalized[keyframe], normalized[index][::-1]], axis=0
                )
                pairs_raw.append(raw_pair)
                pairs_wfm.append(wfm_pair)
                pair_targets.append(normalize_angle(yaw[index] - yaw[keyframe]))

            for start in range(0, len(pairs_raw), 64):
                raw_batch = np.asarray(pairs_raw[start : start + 64])
                wfm_batch = np.asarray(pairs_wfm[start : start + 64])
                x_official = torch.from_numpy(
                    np.concatenate([raw_batch, raw_batch[:, ::-1]], axis=0)
                ).to(device)
                x_wfm = torch.from_numpy(wfm_batch).to(device)
                official_scores = official(x_official).reshape(2, -1)
                official_pred = ((official_scores[0] - official_scores[1]) / 2).cpu().numpy()
                wfm_pred = wfm(x_wfm).reshape(-1).cpu().numpy()
                official_predictions.extend(official_pred.tolist())
                wfm_predictions.extend(wfm_pred.tolist())
                targets.extend(pair_targets[start : start + 64])

    official_predictions = np.asarray(official_predictions)
    wfm_predictions = np.asarray(wfm_predictions)
    targets = np.asarray(targets)
    difference = wfm_predictions - official_predictions
    alpha = float(
        np.dot(difference, targets - official_predictions)
        / max(np.dot(difference, difference), 1e-12)
    )
    alpha = float(np.clip(alpha, 0.0, 1.0))

    def metrics(prediction):
        error = normalize_angle(prediction - targets)
        return {
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "correlation": float(np.corrcoef(prediction, targets)[0, 1]),
        }

    result = {
        "device": str(device),
        "sequences": len(sequences),
        "keyframe_lag": 4,
        "alpha_wfm": alpha,
        "alpha_official": 1.0 - alpha,
        "official": metrics(official_predictions),
        "wfm": metrics(wfm_predictions),
        "blend": metrics((1.0 - alpha) * official_predictions + alpha * wfm_predictions),
        "official_checkpoint": str(OFFICIAL_CHECKPOINT),
        "wfm_checkpoint": str(WFM_CHECKPOINT),
    }
    output = PROJECT / "wfm_radarize_runs" / "rotation_controlled"
    output.mkdir(parents=True, exist_ok=True)
    (output / "hybrid_alpha.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
