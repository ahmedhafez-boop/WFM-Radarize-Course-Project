"""Export the geometric WFM rotation model into Radarize's odometry format.

Only the rotation estimator is replaced here.  Velocity comes from the selected
Radarize/WFM export and the scan remains Radarize's official scan output, which
makes this a controlled comparison.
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
from tqdm.auto import tqdm

from wfm_radarize_rotation_geometric import (
    CONFIG_PATH,
    DATA_DIR,
    RANGE_NAMES,
    SUBSAMPLE_FACTOR,
    BASE_LAG,
    GeometricRotationWFM,
    PhaseRotationWFM,
    normalize_range,
    wrap_angle,
)
from wfm_radarize_rotation_positional import TemporalPositionalRotationWFM
from wfm_radarize_rotation_gru import GRURotationWFM


PROJECT = _REPO_ROOT
RADARIZE_DIR = PROJECT / "radarize_ae"
DEFAULT_FLOW = RADARIZE_DIR / "output_main_0" / "transnet18"


def yaw_from_quaternions(quaternions):
    return Rotation.from_quat(quaternions).as_euler("ZYX")[:, 0]


def yaw_quaternions(yaws):
    return Rotation.from_euler(
        "ZYX", np.column_stack([yaws, np.zeros_like(yaws), np.zeros_like(yaws)])
    ).as_quat()


def load_model(checkpoint_path, device, architecture=None):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) else saved
    selected = architecture or (saved.get("architecture", "pair") if isinstance(saved, dict) else "pair")
    if selected == "phase_native":
        model = PhaseRotationWFM(native_patch_channels=True)
    elif selected == "phase":
        model = PhaseRotationWFM()
    elif selected == "temporal_positional":
        model = TemporalPositionalRotationWFM()
    elif selected == "gru":
        model = GRURotationWFM()
    else:
        model = GeometricRotationWFM()
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, saved


def load_calibration(path):
    if path is None or not path.exists():
        return {"scale": 1.0, "bias": 0.0}
    saved = json.loads(path.read_text())
    return {"scale": float(saved.get("scale", 1.0)), "bias": float(saved.get("bias", 0.0))}


@torch.inference_mode()
def predict_rotation(model, ranges, device, batch_size, calibration):
    predictions = []
    for start in tqdm(
        range(0, len(ranges), batch_size), desc="Geometric WFM rotation", leave=False
    ):
        end = min(len(ranges), start + batch_size)
        current = torch.from_numpy(ranges[start:end]).to(device, non_blocking=True)
        previous_ids = np.maximum(
            np.arange(start, end) - BASE_LAG, 0
        )
        previous = torch.from_numpy(ranges[previous_ids]).to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            forward, reverse = model(previous, current)
        prediction = ((forward - reverse) / 2.0).float().cpu().numpy()[:, 0]
        prediction = wrap_angle(
            calibration["scale"] * prediction + calibration["bias"]
        )
        predictions.append(prediction.astype(np.float64))
    return np.concatenate(predictions)


@torch.inference_mode()
def predict_rotation_gru(model, ranges, device, batch_size, calibration):
    """Predict Radarize's four-subsampled-frame keyframe rotation with a GRU."""
    predictions = np.zeros(len(ranges), dtype=np.float64)
    starts = range(BASE_LAG, len(ranges), batch_size)
    for start in tqdm(starts, desc="GRU rotation", leave=False):
        end = min(len(ranges), start + batch_size)
        windows = np.stack(
            [ranges[index - BASE_LAG : index + 1] for index in range(start, end)],
            axis=0,
        )
        previous = torch.from_numpy(windows[:, :-1]).to(device, non_blocking=True)
        current = torch.from_numpy(windows[:, 1:]).to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            forward = model(previous, current)
            reverse = model(
                torch.flip(current, dims=[1]), torch.flip(previous, dims=[1])
            )
            reverse_as_forward = -torch.flip(reverse, dims=[1])
            prediction = 0.5 * (
                forward.sum(dim=1) + reverse_as_forward.sum(dim=1)
            )
        prediction = prediction.float().cpu().numpy()
        prediction = wrap_angle(
            calibration["scale"] * prediction + calibration["bias"]
        )
        predictions[start:end] = prediction.astype(np.float64)
    return predictions


def load_flow(path):
    with np.load(path, allow_pickle=False) as saved:
        if "flow_pred" in saved.files:
            # WFM velocity exports already use Radarize's sampled stream.
            return np.asarray(saved["flow_pred"], dtype=np.float32)
        if {"flow_pred_xs", "flow_pred_ys"}.issubset(saved.files):
            # Official transnet18 exports are raw-rate; Radarize subsamples by 2.
            flow = np.column_stack(
                [saved["flow_pred_xs"], saved["flow_pred_ys"]]
            ).astype(np.float32)
            return flow[::SUBSAMPLE_FACTOR]
    raise KeyError(f"No recognized velocity fields in {path}")


def integrate(data, flow, rotation):
    times = np.asarray(data["time"], dtype=np.float64)
    pose_gt = np.asarray(data["pose_gt"], dtype=np.float64)
    pose = np.zeros((len(times), 3), dtype=np.float64)
    gt_yaw = yaw_from_quaternions(pose_gt[:, 3:7])
    warmup = min(len(times), BASE_LAG)
    pose[:warmup, :2] = pose_gt[:warmup, :2]
    pose[:warmup, 2] = gt_yaw[:warmup]
    for i in range(warmup, len(times)):
        dt = float(times[i] - times[i - 1])
        if not np.isfinite(dt) or dt <= 0 or dt > 1.0:
            dt = 1.0 / 30.0
        anchor = i - BASE_LAG
        pose[i, 2] = wrap_angle(pose[anchor, 2] + float(rotation[i]))
        c, s = np.cos(pose[i - 1, 2]), np.sin(pose[i - 1, 2])
        vx, vy = flow[i, :2]
        pose[i, :2] = pose[i - 1, :2] + np.array(
            [c * vx - s * vy, s * vx + c * vy]
        ) * dt
    return pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        choices=("phase", "phase_native", "temporal_positional", "gru", "pair"),
        default=None,
    )
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--flow-dir", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--output-root", type=Path, default=RADARIZE_DIR / "output_main_0")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    model, checkpoint = load_model(args.rotation_checkpoint, device, args.architecture)
    calibration = load_calibration(args.calibration)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", args.rotation_checkpoint)
    print("Calibration:", calibration)
    print("Validation:", checkpoint.get("validation", {}) if isinstance(checkpoint, dict) else {})

    names = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["TEST_SPLIT"]
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    diagnostics_dir = args.output_root / f"{args.prefix}_rotation_predictions"
    odom_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    for sequence in tqdm(names, desc=f"Export {args.prefix}"):
        path = DATA_DIR / f"{sequence}.npz"
        with np.load(path, allow_pickle=False) as raw:
            frame_ids = np.arange(0, len(raw["time"]), SUBSAMPLE_FACTOR, dtype=np.int64)
            data = {
                "time": np.asarray(raw["time"][frame_ids], dtype=np.float64),
                "pose_gt": np.asarray(raw["pose_gt"][frame_ids], dtype=np.float64),
            }
            ranges = np.stack(
                [normalize_range(raw[name][frame_ids]) for name in RANGE_NAMES], axis=1
            ).astype(np.float32)

        flow = load_flow(args.flow_dir / f"{sequence}.npz")
        if len(flow) != len(data["time"]):
            raise ValueError(f"Flow/sequence length mismatch for {sequence}: {len(flow)} vs {len(data['time'])}")

        if checkpoint.get("architecture") == "gru":
            rotation = predict_rotation_gru(
                model, ranges, device, args.batch_size, calibration
            )
        else:
            rotation = predict_rotation(model, ranges, device, args.batch_size, calibration)
        pose = integrate(data, flow, rotation)
        trajectory = np.column_stack(
            [data["time"], pose[:, 0], pose[:, 1], np.zeros(len(pose)), yaw_quaternions(pose[:, 2])]
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")
        gt_yaw = yaw_from_quaternions(data["pose_gt"][:, 3:7])
        previous_ids = np.maximum(np.arange(len(gt_yaw)) - BASE_LAG, 0)
        np.savez_compressed(
            diagnostics_dir / f"{sequence}.npz",
            time=data["time"],
            rotation=rotation,
            rotation_gt=wrap_angle(gt_yaw - gt_yaw[previous_ids]),
        )

    manifest = {
        "checkpoint": str(args.rotation_checkpoint.resolve()),
        "calibration": str(args.calibration.resolve()) if args.calibration else None,
        "flow_dir": str(args.flow_dir.resolve()),
        "prefix": args.prefix,
        "test_sequence_count": len(names),
        "subsample": SUBSAMPLE_FACTOR,
        "rotation_lag_raw_frames": SUBSAMPLE_FACTOR * BASE_LAG,
        "scan_pipeline": "official Radarize U-Net; unchanged",
        "velocity_pipeline": "selected flow export",
    }
    (args.output_root / f"{args.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("Export complete:", odom_dir)


if __name__ == "__main__":
    main()
