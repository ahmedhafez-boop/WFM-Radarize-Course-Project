"""Export supervised WFM rotation with the already-tested WFM velocity.

The scan is intentionally left as the official Radarize U-Net scan.  This is
the controlled rotation experiment: only the rotation estimator changes, while
the velocity and mapping blocks remain fixed.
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

from wfm_radarize_complete import RadarAwareWFM
from wfm_radarize_multitask import DATA_DIR, preprocess_raw_channels, wrap_angle


PROJECT = _REPO_ROOT
RADARIZE_DIR = PROJECT / "radarize_ae"
CONFIG_PATH = RADARIZE_DIR / "configs" / "main_0.yaml"
DEFAULT_FLOW = RADARIZE_DIR / "output_main_0" / "wfm_velocity_full_flow_predictions"
SUBSAMPLE = 2
ROTATION_LAG_SAMPLES = 4  # 8 raw frames, matching supervised WFM training


def yaw_from_quaternions(quaternions):
    return Rotation.from_quat(quaternions).as_euler("ZYX")[:, 0]


def yaw_quaternions(yaws):
    return Rotation.from_euler(
        "ZYX", np.column_stack([yaws, np.zeros_like(yaws), np.zeros_like(yaws)])
    ).as_quat()


def load_model(checkpoint_path: Path, device: torch.device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = RadarAwareWFM()
    state = saved["model"] if isinstance(saved, dict) else saved
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, saved


@torch.inference_mode()
def predict_rotation(model, frames, device, batch_size):
    predictions = []
    for start in tqdm(
        range(0, len(frames), batch_size), desc="WFM rotation inference", leave=False
    ):
        end = min(len(frames), start + batch_size)
        current = torch.from_numpy(frames[start:end]).to(device, non_blocking=True)
        previous_ids = np.maximum(
            np.arange(start, end) - ROTATION_LAG_SAMPLES, 0
        )
        previous = torch.from_numpy(frames[previous_ids]).to(
            device, non_blocking=True
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            output = model(current[:, :2], current[:, 2:], previous[:, 2:])
        forward = output["rotation"][:, 0]
        reverse = output["rotation_reverse"][:, 0]
        predictions.append(((forward - reverse) / 2.0).float().cpu().numpy())
    return np.concatenate(predictions).astype(np.float64)


def integrate(data, flow, rotation):
    """Use the same sampled timeline and warm-up convention as Radarize."""
    times = np.asarray(data["time"], dtype=np.float64)
    pose_gt = np.asarray(data["pose_gt"], dtype=np.float64)
    pose = np.zeros((len(times), 3), dtype=np.float64)
    gt_yaw = yaw_from_quaternions(pose_gt[:, 3:7])
    warmup = min(len(times), ROTATION_LAG_SAMPLES)
    pose[:warmup, :2] = pose_gt[:warmup, :2]
    pose[:warmup, 2] = gt_yaw[:warmup]
    for i in range(warmup, len(times)):
        dt = float(times[i] - times[i - 1])
        if not np.isfinite(dt) or dt <= 0 or dt > 1.0:
            dt = 1.0 / 30.0
        anchor = i - ROTATION_LAG_SAMPLES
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
    parser.add_argument("--flow-dir", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--output-root", type=Path, default=RADARIZE_DIR / "output_main_0")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    model, checkpoint = load_model(args.rotation_checkpoint, device)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", args.rotation_checkpoint)
    print("Validation:", checkpoint.get("validation", {}))

    names = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["TEST_SPLIT"]
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    diagnostics_dir = args.output_root / f"{args.prefix}_rotation_predictions"
    odom_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    for sequence in tqdm(names, desc=f"Export {args.prefix}"):
        path = DATA_DIR / f"{sequence}.npz"
        with np.load(path, allow_pickle=False) as raw:
            frame_ids = np.arange(0, len(raw["time"]), SUBSAMPLE, dtype=np.int64)
            data = {
                "time": np.asarray(raw["time"][frame_ids], dtype=np.float64),
                "pose_gt": np.asarray(raw["pose_gt"][frame_ids], dtype=np.float64),
            }
            frames = preprocess_raw_channels(raw, frame_ids)

        with np.load(args.flow_dir / f"{sequence}.npz", allow_pickle=False) as saved:
            if "flow_pred" in saved.files:
                # WFM velocity exports are already on Radarize's sampled stream.
                flow = np.asarray(saved["flow_pred"], dtype=np.float32)
            elif {"flow_pred_xs", "flow_pred_ys"}.issubset(saved.files):
                # Official transnet18 exports are raw-rate.  Radarize's odometry
                # dataloader applies SUBSAMPLE_FACTOR=2 before integration.
                flow = np.column_stack(
                    [saved["flow_pred_xs"], saved["flow_pred_ys"]]
                ).astype(np.float32)
                flow = flow[::SUBSAMPLE]
            else:
                raise KeyError(
                    f"No recognized velocity fields in {args.flow_dir / f'{sequence}.npz'}"
                )
        if len(flow) != len(data["time"]):
            raise ValueError(f"Flow/sequence length mismatch for {sequence}")

        rotation = predict_rotation(model, frames, device, args.batch_size)
        pose = integrate(data, flow, rotation)
        trajectory = np.column_stack(
            [data["time"], pose[:, 0], pose[:, 1], np.zeros(len(pose)), yaw_quaternions(pose[:, 2])]
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")
        np.savez_compressed(
            diagnostics_dir / f"{sequence}.npz",
            time=data["time"],
            rotation=rotation,
            rotation_gt=wrap_angle(
                yaw_from_quaternions(data["pose_gt"][:, 3:7])[0:]
                - yaw_from_quaternions(data["pose_gt"][:, 3:7])[np.maximum(np.arange(len(data["time"])) - ROTATION_LAG_SAMPLES, 0)]
            ),
        )

    manifest = {
        "checkpoint": str(args.rotation_checkpoint.resolve()),
        "flow_dir": str(args.flow_dir.resolve()),
        "prefix": args.prefix,
        "test_sequence_count": len(names),
        "subsample": SUBSAMPLE,
        "rotation_lag_raw_frames": SUBSAMPLE * ROTATION_LAG_SAMPLES,
        "scan_pipeline": "official Radarize U-Net; unchanged",
    }
    (args.output_root / f"{args.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("Export complete:", odom_dir)


if __name__ == "__main__":
    main()
