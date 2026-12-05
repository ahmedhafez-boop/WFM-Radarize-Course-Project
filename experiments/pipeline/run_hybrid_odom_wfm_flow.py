"""Run Radarize odometry with WFM velocity and official rotation.

Only the translation estimator is replaced.  The official Radarize rotation
checkpoint, keyframe policy, pose integration, and later U-Net scan pipeline
are left unchanged.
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
from torch.utils.data import DataLoader, TensorDataset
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
DEFAULT_ROTATION = (
    RADARIZE_DIR / "output_main_0" / "eca_rotnet18_135" / "eca_rotnet18_135.pth"
)
IMAGE_SIZE = 224
SUBSAMPLE_FACTOR = 2
DELAY = 1
KF_DELAY = 4
POS_THRESH = 999.0
YAW_THRESH = 999.0

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(RADARIZE_DIR))

from wfm_radarize_velocity_only import (  # noqa: E402
    WFMVelocity,
    normalize_doppler,
)
from radarize.rotnet import model as rotation_model  # noqa: E402


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def quat2yaw(quaternion):
    return Rotation.from_quat(quaternion).as_euler("ZYX", degrees=False)[0]


def yaw2quat(yaw):
    euler = np.column_stack([yaw, np.zeros_like(yaw), np.zeros_like(yaw)])
    return Rotation.from_euler("ZYX", euler, degrees=False).as_quat()


def load_test_names():
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["TEST_SPLIT"]


def load_wfm(checkpoint_path, device):
    model = WFMVelocity()
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def load_rotation(checkpoint_path, device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_type = saved["model_type"]
    model_kwargs = saved["model_kwargs"]
    model = getattr(rotation_model, model_type)(**model_kwargs)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def load_sequence(path):
    with np.load(path, allow_pickle=False) as data:
        indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR, dtype=np.int64)
        doppler = np.stack(
            [
                normalize_doppler(data["radar_d"][indices]),
                normalize_doppler(data["radar_de"][indices]),
            ],
            axis=1,
        )
        ranges = np.concatenate(
            [data["radar_r_1"][indices], data["radar_r_3"][indices], data["radar_r_5"][indices]],
            axis=1,
        ).astype(np.float32)
        return {
            "frame_indices": indices,
            "time": np.asarray(data["time"][indices], dtype=np.float64),
            "pose_gt": np.asarray(data["pose_gt"][indices], dtype=np.float64),
            "doppler": doppler,
            "ranges": ranges,
            "flow_gt": np.asarray(data["velo_gt"][indices, :2], dtype=np.float32),
        }


@torch.inference_mode()
def predict_flow(model, doppler, device, batch_size):
    loader = DataLoader(torch.from_numpy(doppler), batch_size=batch_size, shuffle=False)
    predictions = []
    for batch in loader:
        predictions.append(model(batch.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(predictions, axis=0)


def integrate_radarize_odom(data, flow_pred, rot_net, device):
    timestamps = []
    xs, ys, thetas = [], [], []
    last_kf = 0
    keyframes = []
    keyframe_poses = []

    for i in range(len(data["time"])):
        curr_time = float(data["time"][i])
        pose_gt = data["pose_gt"][i]
        ra_heatmap = torch.from_numpy(data["ranges"][i][None]).to(device).float()

        if i < KF_DELAY * DELAY:
            timestamps.append(curr_time)
            xs.append(float(pose_gt[0]))
            ys.append(float(pose_gt[1]))
            thetas.append(float(quat2yaw(pose_gt[3:7])))
            if i % DELAY == 0:
                last_kf = i
                keyframes.append(ra_heatmap)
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

        stacked_ra = torch.cat(
            [keyframes[-KF_DELAY], torch.flip(ra_heatmap, [1])], axis=1
        ).float()
        stacked_ra_rev = torch.flip(stacked_ra, [1])
        with torch.inference_mode():
            rot_forward = float(rot_net(stacked_ra).item())
            rot_reverse = float(rot_net(stacked_ra_rev).item())
        rot_pred = (rot_forward - rot_reverse) / 2.0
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
            keyframes.append(ra_heatmap)
            keyframe_poses.append([x_pred, y_pred, yaw_pred])

        timestamps.append(curr_time)
        xs.append(x_pred)
        ys.append(y_pred)
        thetas.append(yaw_pred)

    states = np.stack([xs, ys, thetas], axis=1)
    return np.asarray(timestamps), states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rotation-checkpoint", type=Path, default=DEFAULT_ROTATION)
    parser.add_argument("--output-root", type=Path, default=RADARIZE_DIR / "output_main_0")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    amp_enabled = device.type == "cuda"
    flow_net = load_wfm(args.checkpoint, device)
    rot_net = load_rotation(args.rotation_checkpoint, device)
    flow_dir = args.output_root / f"{args.prefix}_flow_predictions"
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    flow_dir.mkdir(parents=True, exist_ok=True)
    odom_dir.mkdir(parents=True, exist_ok=True)

    total_abs = total_sq = total_count = 0
    per_sequence = {}
    for sequence in tqdm(load_test_names(), desc=f"Hybrid {args.prefix}"):
        path = DATA_DIR / f"{sequence}.npz"
        data = load_sequence(path)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            flow_pred = predict_flow(flow_net, data["doppler"], device, args.batch_size)
        error = flow_pred - data["flow_gt"]
        total_abs += float(np.abs(error).sum())
        total_sq += float((error * error).sum())
        total_count += error.size
        timestamps, states = integrate_radarize_odom(data, flow_pred, rot_net, device)
        trajectory = np.concatenate(
            [timestamps[:, None], states[:, :2], np.zeros((len(states), 1)), yaw2quat(states[:, 2])],
            axis=1,
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")
        np.savez_compressed(
            flow_dir / f"{sequence}.npz",
            time=data["time"],
            frame=data["frame_indices"],
            flow_pred=flow_pred,
            flow_gt=data["flow_gt"],
        )
        per_sequence[sequence] = {
            "frames": int(len(flow_pred)),
            "flow_mae": float(np.abs(error).mean()),
            "flow_rmse": float(np.sqrt((error * error).mean())),
        }

    metrics = {
        "device": str(device),
        "sequences": len(per_sequence),
        "subsample_factor": SUBSAMPLE_FACTOR,
        "rotation_raw_frame_interval": SUBSAMPLE_FACTOR * KF_DELAY,
        "flow_mae": total_abs / total_count,
        "flow_rmse": float(np.sqrt(total_sq / total_count)),
        "per_sequence": per_sequence,
        "checkpoint": str(args.checkpoint),
        "rotation_checkpoint": str(args.rotation_checkpoint),
        "scan_pipeline": "official Radarize U-Net; not replaced in this experiment",
    }
    metrics_path = args.output_root / f"{args.prefix}_flow_test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({key: value for key, value in metrics.items() if key != "per_sequence"}, indent=2))
    print(f"Wrote odometry: {odom_dir}")
    print(f"Wrote flow predictions: {flow_dir}")


if __name__ == "__main__":
    main()
