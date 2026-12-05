"""Validation-only circular azimuth test-time augmentation for WFM rotation.

Radar azimuth is circular, while a ViT sees a finite image boundary.  The same
pair is therefore evaluated after small *common* horizontal circular shifts of
both frames; averaging preserves the relative rotation target and can reduce
boundary/position-embedding sensitivity.  No test data or labels are loaded.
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

from rotation_validation_grid import score
from wfm_radarize_rotation_only import normalize_range
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
SUBSAMPLE_FACTOR = 2
LAG = 4


def validation_names():
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["VAL_SPLIT"]


@torch.inference_mode()
def collect(checkpoint, shifts, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPairWFMRotation()
    load_compatible(model, checkpoint)
    model.to(device).eval()
    rows = []
    for sequence in validation_names():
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
        outputs = {shift: [] for shift in shifts}
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(pairs[start:start + batch_size]).to(device)
            for shift in shifts:
                shifted = torch.roll(batch, shifts=int(shift), dims=3)
                outputs[shift].append(model(shifted).float().cpu().numpy().reshape(-1))
        predictions = np.stack([np.concatenate(outputs[shift]) for shift in shifts], axis=1)
        full = np.zeros((len(yaw), len(shifts)), dtype=np.float32)
        full[LAG:] = predictions
        rows.append({"sequence": sequence, "predictions": full, "yaw": yaw})
        print(f"Collected {sequence}: {len(pairs)} windows")
    return rows


def make_rows(rows, indices):
    result = []
    for row in rows:
        result.append({
            "sequence": row["sequence"],
            "prediction": row["predictions"][:, indices].mean(axis=1),
            "yaw": row["yaw"],
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    shifts = (-4, -2, 0, 2, 4)
    rows = collect(args.checkpoint, shifts, args.batch_size)
    candidates = []
    sets = {
        "center": (2,),
        "minus4_center": (0, 2),
        "center_plus4": (2, 4),
        "symmetric2": (1, 2, 3),
        "symmetric4": (0, 2, 4),
        "all5": tuple(range(5)),
    }
    for name, indices in sets.items():
        candidate_rows = make_rows(rows, indices)
        for scale in np.arange(0.98, 1.041, 0.005):
            candidates.append({"name": name, "indices": indices, "scale": float(scale), **score(candidate_rows, float(scale), 0.0, 1.0)})
    candidates.sort(key=lambda item: (item["mean_yaw_drift"], item["mean_end_error"]))
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "shifts": shifts,
        "validation_sequences": len(rows),
        "best": candidates[0],
        "top20": candidates[:20],
        "baseline": score(make_rows(rows, (2,)), 1.0, 0.0, 1.0),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
