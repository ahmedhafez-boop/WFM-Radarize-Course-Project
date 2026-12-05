"""Export gated WFM rotation odometry for the official 29-sequence split."""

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
from tqdm.auto import tqdm

import run_hybrid_odom_wfm_rotation_pair as hybrid


def gate_rotation(rotation, ranges, gate):
    starts = np.arange(hybrid.KF_DELAY * hybrid.DELAY, len(ranges), dtype=np.int64)
    previous = ranges[starts - hybrid.KF_DELAY * hybrid.DELAY]
    current = ranges[starts]
    phase_raw = []
    margin = []
    peak = []
    shifts = np.arange(-20, 21)
    for first, second in zip(previous, current):
        a = first[1].mean(axis=0)
        b = second[1].mean(axis=0)
        a = (a - a.mean()) / (a.std() + 1e-6)
        b = (b - b.mean()) / (b.std() + 1e-6)
        scores = np.asarray([np.mean(a * np.roll(b, shift)) for shift in shifts])
        order = np.argsort(scores)
        phase_raw.append(shifts[order[-1]])
        margin.append(scores[order[-1]] - scores[order[-2]])
        peak.append(scores[order[-1]])
    phase_raw = np.asarray(phase_raw, dtype=np.float64)
    margin = np.asarray(margin, dtype=np.float64)
    peak = np.asarray(peak, dtype=np.float64)
    wfm = np.asarray(rotation[starts], dtype=np.float64)
    phase = float(gate["phase_scale"]) * phase_raw + float(gate["phase_bias"])
    design = np.column_stack([margin, peak, np.abs(wfm - phase_raw), np.abs(wfm)])
    coef = np.asarray(gate["gate_coef"], dtype=np.float64)
    intercept = float(np.asarray(gate["gate_intercept"], dtype=np.float64).reshape(-1)[0])
    logits = design @ coef.reshape(-1) + intercept
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    best = gate["best"]
    weight = probability ** float(best["gamma"])
    weight[probability < float(best["threshold"])] = 0.0
    rotation[starts] = float(best["scale"]) * ((1.0 - weight) * wfm + weight * phase)
    return rotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation-checkpoint", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--flow-dir", type=Path, default=hybrid.DEFAULT_FLOW)
    parser.add_argument("--output-root", type=Path, default=hybrid.RADARIZE_DIR / "output_main_0")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = hybrid.load_rotation(args.rotation_checkpoint, device, "raw_correlation_adapted")
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    diagnostics_dir = args.output_root / f"{args.prefix}_rotation_predictions"
    odom_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for sequence in tqdm(hybrid.load_test_names(), desc=args.prefix):
        data = hybrid.load_sequence(hybrid.DATA_DIR / f"{sequence}.npz", "normalized")
        flow = hybrid.load_flow(args.flow_dir, sequence)
        rotation = hybrid.predict_rotation_sequence(model, data["ranges"], device, args.batch_size)
        rotation = gate_rotation(rotation, data["ranges"], gate)
        timestamps, states, rotation_pred, rotation_gt = hybrid.integrate_radarize_odom(
            data, flow, model, device, rotation_predictions=rotation
        )
        trajectory = np.concatenate(
            [timestamps[:, None], states[:, :2], np.zeros((len(states), 1)), hybrid.yaw2quat(states[:, 2])],
            axis=1,
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")
        np.savez_compressed(
            diagnostics_dir / f"{sequence}.npz", rotation_pred=rotation_pred, rotation_gt=rotation_gt
        )
        metrics[sequence] = hybrid.rotation_metrics(rotation_pred, rotation_gt)
    valid = [item for item in metrics.values() if item.get("frames", 0)]
    summary = {
        "sequences": len(metrics),
        "rotation_rmse_mean": float(np.mean([item["rmse"] for item in valid])),
        "rotation_mae_mean": float(np.mean([item["mae"] for item in valid])),
        "rotation_correlation_mean": float(np.mean([item["correlation"] for item in valid])),
        "gate": str(args.gate.resolve()),
        "rotation_checkpoint": str(args.rotation_checkpoint.resolve()),
        "per_sequence": metrics,
    }
    (args.output_root / f"{args.prefix}_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != "per_sequence"}, indent=2))


if __name__ == "__main__":
    main()
