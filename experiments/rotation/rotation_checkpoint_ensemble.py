"""Validation-only ensemble search for compatible temporal WFM checkpoints.

All candidates use the same pure-WFM temporal rotation architecture and the
same Radarize four-keyframe recurrence.  The test split is never loaded.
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

from rotation_validation_grid import integrate_yaw, score, wrap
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
def collect(checkpoints, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for path in checkpoints:
        model = TemporalPairWFMRotation()
        load_compatible(model, path)
        model.to(device).eval()
        models.append(model)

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
            [np.concatenate([ranges[i - LAG], ranges[i][::-1]], axis=0)
             for i in range(LAG, len(ranges))],
            axis=0,
        ).astype(np.float32, copy=False)
        all_predictions = [[] for _ in models]
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(pairs[start:start + batch_size]).to(device)
            for index, model in enumerate(models):
                all_predictions[index].append(model(batch).float().cpu().numpy().reshape(-1))
        predictions = np.stack([np.concatenate(values) for values in all_predictions], axis=1)
        full = np.zeros((len(yaw), len(models)), dtype=np.float32)
        full[LAG:] = predictions
        rows.append({"sequence": sequence, "predictions": full, "yaw": yaw})
        print(f"Collected {sequence}: {len(pairs)} windows")
    return rows


def rows_for(rows, weights, scale=1.0, bias=0.0):
    result = []
    for row in rows:
        prediction = row["predictions"] @ np.asarray(weights, dtype=np.float64)
        result.append({
            "sequence": row["sequence"],
            "prediction": prediction,
            "yaw": row["yaw"],
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    rows = collect(args.checkpoints, args.batch_size)
    count = len(args.checkpoints)
    candidates = []
    # Simple convex mixtures are low-variance and easy to reproduce.
    for first in np.linspace(0.0, 1.0, 21):
        if count == 2:
            weights = [first, 1.0 - first]
            candidates.append((weights, rows_for(rows, weights)))
        elif count == 3:
            for second in np.linspace(0.0, 1.0 - first, 21):
                weights = [first, second, 1.0 - first - second]
                candidates.append((weights, rows_for(rows, weights)))
    scored = []
    for weights, candidate_rows in candidates:
        metrics = score(candidate_rows, 1.0, 0.0, 1.0)
        scored.append({"weights": weights, **metrics})
    scored.sort(key=lambda item: (item["mean_yaw_drift"], item["mean_end_error"]))
    baseline_rows = []
    for index, path in enumerate(args.checkpoints):
        metrics = score(rows_for(rows, [1.0 if i == index else 0.0 for i in range(count)]), 1.0, 0.0, 1.0)
        baseline_rows.append({"checkpoint": str(path), **metrics})
    result = {
        "checkpoints": [str(path.resolve()) for path in args.checkpoints],
        "validation_sequences": len(rows),
        "best": scored[0],
        "top10": scored[:10],
        "individual": baseline_rows,
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
