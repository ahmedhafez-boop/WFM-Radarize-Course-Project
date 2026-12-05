"""Choose a WFM/Radarize rotation blend using validation sequences only."""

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
from torch.utils.data import DataLoader

from wfm_radarize_rotation_geometric import (
    BASE_LAG,
    CONFIG_PATH,
    HORIZONS,
    PhaseRotationWFM,
    RotationSequenceDataset,
    SequenceBatchSampler,
    evaluate,
    load_splits,
    load_teacher,
    move_batch,
    teacher_prediction,
    wrap_angle,
)


def load_calibration(path):
    if path is None:
        return {"scale": 1.0, "bias": 0.0}
    return json.loads(Path(path).read_text())


@torch.inference_mode()
def collect(model, teacher, loader, device, calibration):
    rows = []
    for batch in loader:
        batch = move_batch(batch, device)
        previous = batch["previous"]
        current = batch["current"][:, 0]
        forward, reverse = model(previous, current)
        student = ((forward - reverse) / 2.0)[:, 0]
        student = torch.atan2(
            torch.sin(calibration["scale"] * student + calibration["bias"]),
            torch.cos(calibration["scale"] * student + calibration["bias"]),
        )
        teacher_value = teacher_prediction(
            teacher, batch["teacher_previous"], batch["teacher_current"][:, 0]
        ).reshape(-1)
        for name, start, yaw, target, wfm, radarize in zip(
            batch["sequence"],
            batch["start"].cpu().numpy(),
            batch["yaw_start"].cpu().numpy(),
            batch["target"][:, 0, 0].cpu().numpy(),
            student.cpu().numpy(),
            teacher_value.cpu().numpy(),
        ):
            rows.append((str(name), int(start), float(yaw), float(target), float(wfm), float(radarize)))
    return rows


def drift(rows, alpha):
    grouped = {}
    for name, start, yaw, target, wfm, radarize in rows:
        estimate = alpha * wfm + (1.0 - alpha) * radarize
        grouped.setdefault(name, []).append((start, yaw, target, estimate))
    values = []
    for sequence_rows in grouped.values():
        sequence_rows.sort(key=lambda row: row[0])
        estimated = sequence_rows[0][1]
        reference = sequence_rows[0][1]
        errors = []
        for _, _, target, prediction in sequence_rows:
            estimated = float(wrap_angle(estimated + prediction))
            reference = float(wrap_angle(reference + target))
            errors.append(abs(float(wrap_angle(estimated - reference))))
        values.append(float(np.mean(errors)))
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    dataset = RotationSequenceDataset(splits["VAL_SPLIT"], stride=8)
    loader = DataLoader(
        dataset,
        batch_sampler=SequenceBatchSampler(dataset, args.batch_size, False),
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = PhaseRotationWFM()
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    teacher = load_teacher(device)
    rows = collect(model, teacher, loader, device, load_calibration(args.calibration))

    scores = {str(alpha): drift(rows, alpha) for alpha in np.linspace(0.0, 1.0, 101)}
    best_alpha = min(scores, key=scores.get)
    result = {
        "alpha_wfm": float(best_alpha),
        "alpha_radarize": float(1.0 - float(best_alpha)),
        "validation_drift": float(scores[best_alpha]),
        "wfm_only_drift": float(scores["1.0"]),
        "radarize_only_drift": float(scores["0.0"]),
        "rows": len(rows),
        "checkpoint": str(args.checkpoint.resolve()),
        "calibration": str(args.calibration.resolve()),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
