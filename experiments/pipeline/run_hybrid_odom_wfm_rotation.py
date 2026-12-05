"""Run Radarize odometry with WFM velocity and WFM rotation.

The official Radarize scan/U-Net stage is intentionally unchanged.  This
script replaces only the rotation estimator while reusing the already tested
full-finetuned WFM velocity predictions.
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
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


PROJECT = _REPO_ROOT
RADARIZE_DIR = PROJECT / "radarize_ae"
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = Path(
    os.environ.get(
        "RADARIZE_CONFIG",
        str(RADARIZE_DIR / "configs" / "main_0.yaml"),
    )
)
DEFAULT_FLOW = (
    RADARIZE_DIR / "output_main_0" / "wfm_velocity_full_flow_predictions"
)
DEFAULT_ROTATION = PROJECT / "wfm_radarize_runs" / "rotation_only_full" / "best.pth"
SUBSAMPLE_FACTOR = 2
DELAY = 1
KF_DELAY = 4
POS_THRESH = 999.0
YAW_THRESH = 999.0

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(RADARIZE_DIR))

from wfm_radarize_rotation_only import WFMRotation, normalize_range  # noqa: E402


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def quat2yaw(quaternion):
    return Rotation.from_quat(quaternion).as_euler("ZYX", degrees=False)[0]


def yaw2quat(yaw):
    euler = np.column_stack([yaw, np.zeros_like(yaw), np.zeros_like(yaw)])
    return Rotation.from_euler("ZYX", euler, degrees=False).as_quat()


def load_test_names():
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["TEST_SPLIT"]


def load_rotation(checkpoint_path, device):
    model = WFMRotation()
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def load_sequence(path):
    with np.load(path, allow_pickle=False) as data:
        indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR, dtype=np.int64)
        ranges = np.stack(
            [
                normalize_range(data["radar_r_1"][indices]),
                normalize_range(data["radar_r_3"][indices]),
                normalize_range(data["radar_r_5"][indices]),
            ],
            axis=1,
        )
        return {
            "frame_indices": indices,
            "time": np.asarray(data["time"][indices], dtype=np.float64),
            "pose_gt": np.asarray(data["pose_gt"][indices], dtype=np.float64),
            "ranges": ranges.astype(np.float32),
            "flow_gt": np.asarray(data["velo_gt"][indices, :2], dtype=np.float32),
        }


def load_flow(flow_dir, sequence):
    with np.load(flow_dir / f"{sequence}.npz", allow_pickle=False) as data:
        return np.asarray(data["flow_pred"], dtype=np.float32)


@torch.inference_mode()
def predict_rotation(model, pair, device):
    x = torch.from_numpy(pair).unsqueeze(0).to(device).float()
    both = torch.cat([x, torch.flip(x, dims=[1])], dim=0)
    forward, reverse = model(both).chunk(2, dim=0)
    return float(((forward - reverse) / 2.0).squeeze().cpu())


def integrate_radarize_odom(data, flow_pred, rot_net, device):
    timestamps = []
    xs, ys, thetas = [], [], []
    last_kf = 0
    keyframes = []
    keyframe_poses = []

    for i in range(len(data["time"])):
        curr_time = float(data["time"][i])
        pose_gt = data["pose_gt"][i]
        current_range = data["ranges"][i]

        if i < KF_DELAY * DELAY:
            timestamps.append(curr_time)
            xs.append(float(pose_gt[0]))
            ys.append(float(pose_gt[1]))
            thetas.append(float(quat2yaw(pose_gt[3:7])))
            if i % DELAY == 0:
                last_kf = i
                keyframes.append(data["ranges"][i])
                keyframe_poses.append(
                    [float(pose_gt[0]), float(pose_gt[1]), float(quat2yaw(pose_gt[3:7]))]
                )
            continue

        vel_pred = flow_pred[i]
        dt = curr_time - timestamps[-1]
        x_pred = (
            xs[-1]
            + dt * vel_pred[0] * np.cos(thetas[-1])
            - dt * vel_pred[1] * np.sin(thetas[-1])
        )
        y_pred = (
            ys[-1]
            + dt * vel_pred[0] * np.sin(thetas[-1])
            + dt * vel_pred[1] * np.cos(thetas[-1])
        )

        pair = np.concatenate([keyframes[-KF_DELAY], current_range[::-1]], axis=0)
        rot_pred = predict_rotation(rot_net, pair, device)
        yaw_pred = normalize_angle(keyframe_poses[-KF_DELAY][2] + rot_pred)

        time_constraint = (i - last_kf) % DELAY == 0
        pos_constraint = (
            np.linalg.norm(
                [
                    x_pred - keyframe_poses[-KF_DELAY][0],
                    y_pred - keyframe_poses[-KF_DELAY][1],
                ]
            )
            > POS_THRESH
        )
        yaw_constraint = abs(yaw_pred - keyframe_poses[-1][2]) > YAW_THRESH
        if time_constraint or yaw_constraint or pos_constraint:
            last_kf = i
            keyframes.append(current_range)
            keyframe_poses.append([x_pred, y_pred, yaw_pred])

        timestamps.append(curr_time)
        xs.append(x_pred)
        ys.append(y_pred)
        thetas.append(yaw_pred)

    return np.asarray(timestamps), np.stack([xs, ys, thetas], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation-checkpoint", type=Path, default=DEFAULT_ROTATION)
    parser.add_argument("--flow-dir", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--output-root", type=Path, default=RADARIZE_DIR / "output_main_0")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    rot_net = load_rotation(args.rotation_checkpoint, device)
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    odom_dir.mkdir(parents=True, exist_ok=True)
    per_sequence = {}

    for sequence in tqdm(load_test_names(), desc=f"Hybrid {args.prefix}"):
        data = load_sequence(DATA_DIR / f"{sequence}.npz")
        flow_pred = load_flow(args.flow_dir, sequence)
        if len(flow_pred) != len(data["time"]):
            raise ValueError(f"Flow/range length mismatch for {sequence}")
        timestamps, states = integrate_radarize_odom(data, flow_pred, rot_net, device)
        trajectory = np.concatenate(
            [timestamps[:, None], states[:, :2], np.zeros((len(states), 1)), yaw2quat(states[:, 2])],
            axis=1,
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")
        per_sequence[sequence] = {"frames": int(len(states))}

    metrics = {
        "device": str(device),
        "sequences": len(per_sequence),
        "subsample_factor": SUBSAMPLE_FACTOR,
        "rotation_raw_frame_interval": SUBSAMPLE_FACTOR * KF_DELAY,
        "rotation_checkpoint": str(args.rotation_checkpoint),
        "flow_dir": str(args.flow_dir),
        "scan_pipeline": "official Radarize U-Net; not replaced in this experiment",
        "per_sequence": per_sequence,
    }
    metrics_path = args.output_root / f"{args.prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_sequence"}, indent=2))
    print(f"Wrote odometry: {odom_dir}")


if __name__ == "__main__":
    main()
