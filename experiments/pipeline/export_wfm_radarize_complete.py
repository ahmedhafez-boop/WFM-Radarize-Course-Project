"""Export the complete WFM model to Radarize files."""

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
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

from wfm_radarize_complete import RadarAwareWFM
from wfm_radarize_multitask import (
    DATA_DIR,
    CONFIG_PATH,
    load_raw_sequence,
    make_splits,
    preprocess_raw_channels,
    wrap_angle,
)


PROJECT = _REPO_ROOT
DEFAULT_CHECKPOINT = PROJECT / "wfm_radarize_runs" / "complete_ft2_dense" / "best.pth"
DEFAULT_OUTPUT_ROOT = PROJECT / "radarize_ae" / "output_main_0"


def yaw_from_quaternions(quaternions):
    return Rotation.from_quat(quaternions).as_euler("ZYX")[:, 0]


def yaw_quaternions(yaws):
    return Rotation.from_euler(
        "ZYX", np.column_stack([yaws, np.zeros_like(yaws), np.zeros_like(yaws)])
    ).as_quat()


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = RadarAwareWFM()
    state = checkpoint["model"] if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, checkpoint


def predict_sequence(model, frames, device, batch_size):
    flows, rotations, mappings = [], [], []
    # Match the training lag.
    lag = 8
    with torch.inference_mode():
        for start in tqdm(
            range(0, len(frames), batch_size),
            desc="WFM complete inference",
            leave=False,
        ):
            end = min(len(frames), start + batch_size)
            current = torch.from_numpy(frames[start:end]).to(device, non_blocking=True)
            previous_ids = np.maximum(np.arange(start, end) - lag, 0)
            previous = torch.from_numpy(frames[previous_ids]).to(
                device, non_blocking=True
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(
                    current[:, :2], current[:, 2:], previous[:, 2:]
                )
            flows.append(output["flow"].float().cpu().numpy())
            # Match the training direction average.
            forward = output["rotation"][:, 0]
            reverse = output["rotation_reverse"][:, 0]
            rotations.append(((forward - reverse) / 2.0).float().cpu().numpy())
            mappings.append(output["mapping"].argmax(dim=1).cpu().numpy()[:, None])

    return {
        "flow": np.concatenate(flows),
        "rotation": np.concatenate(rotations),
        "mapping": np.concatenate(mappings).astype(np.float64),
    }


def build_odometry(data, prediction, odom_stride=2, warmup_frames=8):
    """Integrate predictions on Radarize's timeline."""
    times = np.asarray(data["time"], dtype=np.float64)
    pose_gt = np.asarray(data["pose_gt"])
    sample_indices = np.arange(0, len(times), odom_stride, dtype=np.int64)
    sampled_times = times[sample_indices]
    pose = np.zeros((len(sample_indices), 3), dtype=np.float64)
    gt_yaw = yaw_from_quaternions(pose_gt[:, 3:7])

    warmup = min(len(sample_indices), max(1, int(np.ceil(warmup_frames / odom_stride))))
    pose[:warmup, :2] = pose_gt[sample_indices[:warmup], :2]
    pose[:warmup, 2] = gt_yaw[sample_indices[:warmup]]

    # Rotation uses an eight-frame raw lag.
    lag_samples = max(1, int(round(8 / odom_stride)))
    for index in range(max(1, warmup), len(sample_indices)):
        raw_index = int(sample_indices[index])
        dt = float(sampled_times[index] - sampled_times[index - 1])
        if not np.isfinite(dt) or dt <= 0 or dt > 1:
            dt = 1.0 / 30.0

        anchor = max(0, index - lag_samples)
        pose[index, 2] = wrap_angle(
            pose[anchor, 2] + float(prediction["rotation"][raw_index])
        )
        c, s = np.cos(pose[index - 1, 2]), np.sin(pose[index - 1, 2])
        vx, vy = prediction["flow"][raw_index, :2]
        world_velocity = np.array([c * vx - s * vy, s * vx + c * vy])
        pose[index, :2] = pose[index - 1, :2] + world_velocity * dt

    return sampled_times, pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prefix", default="wfm_complete")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--odom-stride", type=int, default=2)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    model, checkpoint = load_model(args.checkpoint, device)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", args.checkpoint)
    print("Validation:", checkpoint.get("validation", {}))

    splits = make_splits()
    sequences = [path.stem for path in splits["TEST_SPLIT"]]
    output_root = args.output_root
    odom_dir = output_root / f"{args.prefix}_odometry"
    scan_dir = output_root / f"{args.prefix}_scan"
    prediction_dir = output_root / f"{args.prefix}_predictions"
    for directory in (odom_dir, scan_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for sequence in sequences:
        print("Processing", sequence)
        data = load_raw_sequence(DATA_DIR / f"{sequence}.npz")
        frames = preprocess_raw_channels(data)
        prediction = predict_sequence(model, frames, device, args.batch_size)
        odom_times, odom_pose = build_odometry(
            data, prediction, odom_stride=args.odom_stride
        )

        np.savez_compressed(
            prediction_dir / f"{sequence}.npz",
            time=data["time"],
            flow=prediction["flow"],
            rotation=prediction["rotation"],
            mapping=prediction["mapping"],
        )
        np.savez_compressed(
            scan_dir / f"{sequence}.npz",
            time=data["time"],
            depth_map=prediction["mapping"],
        )
        trajectory = np.column_stack(
            [
                odom_times,
                odom_pose[:, 0],
                odom_pose[:, 1],
                np.zeros(len(odom_pose)),
                yaw_quaternions(odom_pose[:, 2]),
            ]
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(CONFIG_PATH.resolve()),
        "prefix": args.prefix,
        "test_sequence_count": len(sequences),
        "test_sequences": sequences,
        "rotation_lag_raw_frames": 8,
        "odom_stride": args.odom_stride,
        "preprocessing": "preprocess_raw_channels + model-native resize_for_wfm",
        "heads": ["velocity", "rotation", "mapping"],
    }
    (output_root / f"{args.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("Export complete:", output_root)


if __name__ == "__main__":
    main()
