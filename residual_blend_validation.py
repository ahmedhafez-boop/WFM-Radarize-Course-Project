"""Validation-only blend search for a train-fitted residual calibrator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rotation_residual_calibrator import apply_calibrator, collect, evaluate
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, load_compatible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibrator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPairWFMRotation()
    load_compatible(model, args.checkpoint)
    model.to(device).eval()
    saved = json.loads(args.calibrator.read_text())
    calibrator = saved["calibrator"]
    rows = collect(model, "VAL_SPLIT", 1, args.batch_size, device)

    results = {"baseline": evaluate(rows)}
    for blend in np.linspace(0.0, 1.0, 21):
        candidate_rows = []
        for row in rows:
            base = row["features"][:, 0]
            corrected = apply_calibrator(row["features"], calibrator)
            prediction = base + float(blend) * (corrected - base)
            candidate_rows.append({
                "sequence": row["sequence"],
                "starts": row["starts"],
                "features": np.column_stack([prediction, row["features"][:, 1:]]),
                "target": row["target"],
                "yaw": row["yaw"],
            })
        results[f"blend_{blend:.2f}"] = evaluate(candidate_rows)

    best_name = min(
        (name for name in results if name != "baseline"),
        key=lambda name: (results[name]["mean_yaw_drift"], results[name]["rmse"]),
    )
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "calibrator": str(args.calibrator.resolve()),
        "best": {"name": best_name, **results[best_name]},
        "baseline": results["baseline"],
        "all": results,
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
