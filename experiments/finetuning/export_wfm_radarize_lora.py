"""Export the task-adapter LoRA WFM model for Radarize Cartographer."""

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

from export_wfm_radarize_multitask import (
    DATA_DIR,
    DEFAULT_OUTPUT_ROOT,
    build_odometry,
    make_splits,
    load_raw_sequence,
    preprocess_raw_channels,
    resize_for_wfm,
)
from wfm_radarize_lora import WFMRadarizeLoRA, load_official_wfm


PROJECT = _REPO_ROOT
DEFAULT_CHECKPOINT = PROJECT / "wfm_radarize_runs" / "lora_task_full" / "best.pth"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prefix", default="wfm_lora_task")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--odom-stride", type=int, default=2)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = WFMRadarizeLoRA(
        lora_rank=int(checkpoint.get("lora_rank", 8)),
        lora_alpha=float(checkpoint.get("lora_alpha", 16.0)),
        task_rank=int(checkpoint.get("task_rank", 32)),
    )
    load_official_wfm(model)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    rotation_lag = int(checkpoint.get("rotation_lag", 8)) if isinstance(checkpoint, dict) else 8
    return model, rotation_lag


def predict_sequence(model, frames, device, batch_size, rotation_lag):
    count = frames.shape[0]
    flows, rotations, mappings = [], [], []
    with torch.inference_mode():
        for start in tqdm(
            range(0, count, batch_size), desc="WFM LoRA inference", leave=False
        ):
            end = min(count, start + batch_size)
            current = torch.from_numpy(frames[start:end]).to(device, non_blocking=True)
            previous_ids = np.maximum(np.arange(start, end) - rotation_lag, 0)
            previous = torch.from_numpy(frames[previous_ids]).to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(
                    resize_for_wfm(current[:, :2]),
                    resize_for_wfm(current[:, 2:]),
                    resize_for_wfm(previous[:, 2:]),
                )
            flows.append(output["flow"].float().cpu().numpy())
            forward_rotation = output["rotation"][:, 0]
            reverse_rotation = output["rotation_reverse"][:, 0]
            rotations.append(
                ((forward_rotation - reverse_rotation) / 2).float().cpu().numpy()
            )
            mappings.append(output["mapping"].argmax(dim=1).cpu().numpy()[:, None])
    return {
        "frame": np.arange(count, dtype=np.int64),
        "flow": np.concatenate(flows),
        "rotation": np.concatenate(rotations),
        "mapping": np.concatenate(mappings).astype(np.float64),
    }


def yaw_quaternions(yaws):
    return Rotation.from_euler(
        "ZYX", np.column_stack([yaws, np.zeros_like(yaws), np.zeros_like(yaws)])
    ).as_quat()


def main():
    args = parse_args()
    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    model, rotation_lag = load_model(args.checkpoint, device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", args.checkpoint)
    print("Rotation lag:", rotation_lag)

    splits = make_splits()
    test_sequences = [path.stem for path in splits["TEST_SPLIT"]]
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    scan_dir = args.output_root / f"{args.prefix}_scan"
    prediction_dir = args.output_root / f"{args.prefix}_predictions"
    for directory in (odom_dir, scan_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for sequence in test_sequences:
        print("Processing", sequence)
        raw_path = DATA_DIR / f"{sequence}.npz"
        data = load_raw_sequence(raw_path)
        frames = preprocess_raw_channels(data)
        prediction = predict_sequence(model, frames, device, args.batch_size, rotation_lag)
        odom_times, odom_pose = build_odometry(
            data, prediction, rotation_lag, args.odom_stride, args.warmup_frames
        )

        np.savez_compressed(
            prediction_dir / f"{sequence}.npz",
            frame=prediction["frame"],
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
        print(
            "  frames:", len(frames),
            "scan:", prediction["mapping"].shape,
            "odom:", odom_pose.shape,
        )

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "prefix": args.prefix,
        "rotation_lag": rotation_lag,
        "odom_stride": args.odom_stride,
        "warmup_frames": args.warmup_frames,
        "radarize_subsample_factor": args.odom_stride,
        "radarize_keyframe_delay_samples": rotation_lag // args.odom_stride,
        "test_sequences": test_sequences,
        "preprocessing": "wfm_radarize_multitask.normalize_and_resize_sequence",
    }
    (args.output_root / f"{args.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("Export complete:", args.output_root)


if __name__ == "__main__":
    main()
