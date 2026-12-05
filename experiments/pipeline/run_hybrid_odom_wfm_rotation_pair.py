"""Export hybrid odometry with WFM velocity and rotation."""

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
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


PROJECT = _REPO_ROOT
RADARIZE_DIR = PROJECT / "radarize_ae"
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = RADARIZE_DIR / "configs" / "main_0.yaml"
DEFAULT_FLOW = RADARIZE_DIR / "output_main_0" / "wfm_velocity_full_flow_predictions"
SUBSAMPLE_FACTOR = 2
DELAY = 1
KF_DELAY = 4
POS_THRESH = 999.0
YAW_THRESH = 999.0

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(RADARIZE_DIR))

from wfm_radarize_rotation_only import normalize_range, normalize_range_global  # noqa: E402
from wfm_radarize_rotation_pair import PairDifferenceWFMRotation  # noqa: E402
from wfm_radarize_rotation_temporal import (  # noqa: E402
    TemporalPairWFMRotation,
    TemporalFusionWFMRotation,
    CorrelationWFMRotation,
    CorrelationResidualWFMRotation,
    LocalInputResidualWFMRotation,
    DeepInputResidualWFMRotation,
    NativeThreeChannelWFMRotation,
    RadarFrontEndWFMRotation,
    RawCorrelationResidualWFMRotation,
    RawCorrelationAdaptedWFMRotation,
    RawCorrelationAzimuthWFMRotation,
    RadarAwareCorrelationWFMRotation,
    RawCorrelationReWFMRotation,
)
from wfm_radarize_rotation_three_frame import ThreeFrameWFMRotation  # noqa: E402
from wfm_radarize_rotation_temporal_lora import (  # noqa: E402
    TemporalPairWFMRotationLoRA,
)
from wfm_radarize_rotation_native import RadarNativeTemporalWFM  # noqa: E402
from wfm_radarize_rotation_cartesian import CartesianResidualWFMRotation  # noqa: E402
from rotation_doppler_cached_screen import DopplerResidual  # noqa: E402
from wfm_radarize_multitask import normalize_and_resize_sequence  # noqa: E402
from radarize.rotnet.model import ECAResNet18  # noqa: E402
from rotation_residual_calibrator import apply_calibrator, feature_matrix  # noqa: E402


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def quat2yaw(quaternion):
    return Rotation.from_quat(quaternion).as_euler("ZYX", degrees=False)[0]


def yaw2quat(yaw):
    euler = np.column_stack([yaw, np.zeros_like(yaw), np.zeros_like(yaw)])
    return Rotation.from_euler("ZYX", euler, degrees=False).as_quat()


def load_test_names():
    return yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]["TEST_SPLIT"]


def load_rotation(checkpoint_path, device, model_type):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if model_type == "temporal_lora":
        model = TemporalPairWFMRotationLoRA(
            lora_rank=int(saved.get("lora_rank", 16)),
            lora_alpha=float(saved.get("lora_alpha", 32.0)),
        )
    else:
        model_class = {
            "pair": PairDifferenceWFMRotation,
            "temporal": TemporalPairWFMRotation,
            "fusion": TemporalFusionWFMRotation,
            "correlation": CorrelationWFMRotation,
            "correlation_residual": CorrelationResidualWFMRotation,
            "local_input_residual": LocalInputResidualWFMRotation,
            "deep_input_residual": DeepInputResidualWFMRotation,
            "native_three_channel": NativeThreeChannelWFMRotation,
            "radar_frontend": RadarFrontEndWFMRotation,
            "raw_correlation_residual": RawCorrelationResidualWFMRotation,
            "raw_correlation_adapted": RawCorrelationAdaptedWFMRotation,
            "raw_correlation_azimuth": RawCorrelationAzimuthWFMRotation,
            "radar_adapter": RadarAwareCorrelationWFMRotation,
            "raw_correlation_re": RawCorrelationReWFMRotation,
            "three_frame": ThreeFrameWFMRotation,
            "radar_native": RadarNativeTemporalWFM,
            "cartesian": CartesianResidualWFMRotation,
        }[model_type]
        model = model_class()
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def load_doppler_residual(checkpoint_path, device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DopplerResidual()
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def load_official_rotation(checkpoint_path, device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ECAResNet18(**saved["model_kwargs"])
    model.load_state_dict(saved["model_state_dict"])
    model.to(device).eval()
    return model


def load_sequence(path, range_mode="normalized", include_re=False):
    with np.load(path, allow_pickle=False) as data:
        indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR, dtype=np.int64)
        raw_ranges = np.concatenate(
            [
                data["radar_r_1"][indices],
                data["radar_r_3"][indices],
                data["radar_r_5"][indices],
            ],
            axis=1,
        )[:, :3]
        if range_mode == "raw":
            ranges = np.stack(
                [
                    data["radar_r_1"][indices, 0],
                    data["radar_r_3"][indices, 0],
                    data["radar_r_5"][indices, 0],
                ],
                axis=1,
            )
        elif range_mode == "global":
            ranges = np.stack(
                [
                    normalize_range_global(data["radar_r_1"][indices]),
                    normalize_range_global(data["radar_r_3"][indices]),
                    normalize_range_global(data["radar_r_5"][indices]),
                ],
                axis=1,
            )
        else:
            ranges = np.stack(
                [
                    normalize_range(data["radar_r_1"][indices]),
                    normalize_range(data["radar_r_3"][indices]),
                    normalize_range(data["radar_r_5"][indices]),
                ],
                axis=1,
            )
        if include_re:
            if range_mode == "raw":
                re_ranges = np.stack(
                    [
                        data["radar_re_1"][indices, 0],
                        data["radar_re_3"][indices, 0],
                        data["radar_re_5"][indices, 0],
                    ],
                    axis=1,
                )
            elif range_mode == "global":
                re_ranges = np.stack(
                    [
                        normalize_range_global(data["radar_re_1"][indices]),
                        normalize_range_global(data["radar_re_3"][indices]),
                        normalize_range_global(data["radar_re_5"][indices]),
                    ],
                    axis=1,
                )
            else:
                re_ranges = np.stack(
                    [
                        normalize_range(data["radar_re_1"][indices]),
                        normalize_range(data["radar_re_3"][indices]),
                        normalize_range(data["radar_re_5"][indices]),
                    ],
                    axis=1,
                )
            ranges = np.concatenate([ranges, re_ranges], axis=1)
        doppler = np.stack(
            [
                normalize_and_resize_sequence(data["radar_d"][indices]),
                normalize_and_resize_sequence(data["radar_de"][indices]),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        return {
            "time": np.asarray(data["time"][indices], dtype=np.float64),
            "pose_gt": np.asarray(data["pose_gt"][indices], dtype=np.float64),
            "ranges": ranges.astype(np.float32),
            "raw_ranges": raw_ranges.astype(np.float32),
            "doppler": doppler,
        }


def load_flow(flow_dir, sequence):
    with np.load(flow_dir / f"{sequence}.npz", allow_pickle=False) as data:
        return np.asarray(data["flow_pred"], dtype=np.float32)


def reverse_frame(frame):
    """Create Radarize's reversed-channel representation for one frame."""
    if frame.shape[0] == 3:
        return frame[::-1]
    if frame.shape[0] == 6:
        return frame[[2, 1, 0, 5, 4, 3]]
    raise ValueError(f"Unsupported range-channel count: {frame.shape[0]}")


@torch.inference_mode()
def predict_rotation(model, pair, device):
    x = torch.from_numpy(pair).unsqueeze(0).to(device).float()
    # PairDifferenceWFMRotation is antisymmetric by construction, so one
    # forward pass is exactly equivalent to (forward - reverse) / 2.
    return float(model(x).squeeze().cpu())


@torch.inference_mode()
def predict_rotation_sequence(
    model, ranges, device, batch_size=512, doppler_residual=None, doppler=None
):
    """Predict all fixed four-keyframe pairs in batches.

    Radarize's current configuration creates a keyframe every frame
    (``DELAY=1``), so the deployed pair at frame ``i`` is always frame
    ``i-4`` versus frame ``i``.  Batching these independent predictions makes
    the exporter much faster without changing the odometry recurrence.
    """
    if len(ranges) <= KF_DELAY * DELAY:
        return np.full(len(ranges), np.nan, dtype=np.float64)
    pairs = np.stack(
        [
            np.concatenate([ranges[i - KF_DELAY], reverse_frame(ranges[i])], axis=0)
            for i in range(KF_DELAY * DELAY, len(ranges))
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    doppler_pairs = None
    if doppler_residual is not None:
        if doppler is None:
            raise ValueError("Doppler data is required when using a Doppler residual")
        doppler_pairs = np.stack(
            [
                np.concatenate([doppler[i - KF_DELAY], doppler[i]], axis=0)
                for i in range(KF_DELAY * DELAY, len(doppler))
            ],
            axis=0,
        ).astype(np.float32, copy=False)
    predictions = []
    for start in range(0, len(pairs), batch_size):
        batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
        prediction = model(batch).reshape(-1)
        if doppler_residual is not None:
            doppler_batch = torch.from_numpy(
                doppler_pairs[start : start + batch_size]
            ).to(device)
            prediction = prediction + doppler_residual(doppler_batch).reshape(-1)
        predictions.append(prediction.float().cpu().numpy())
    output = np.full(len(ranges), np.nan, dtype=np.float64)
    output[KF_DELAY * DELAY :] = np.concatenate(predictions)
    return output


@torch.inference_mode()
def predict_composed_rotation_sequence(model, ranges, device, batch_size=512, blend=0.3):
    """Blend the direct four-frame estimate with four composed one-frame estimates."""
    n = len(ranges)
    if n <= KF_DELAY * DELAY:
        return np.full(n, np.nan, dtype=np.float64)

    def batched(pairs):
        values = []
        for start in range(0, len(pairs), batch_size):
            batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
            values.append(model(batch).reshape(-1).float().cpu().numpy())
        return np.concatenate(values)

    direct_pairs = np.stack(
        [
            np.concatenate([ranges[i - KF_DELAY], reverse_frame(ranges[i])], axis=0)
            for i in range(KF_DELAY, n)
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    one_pairs = np.stack(
        [np.concatenate([ranges[i - 1], reverse_frame(ranges[i])], axis=0) for i in range(1, n)],
        axis=0,
    ).astype(np.float32, copy=False)
    direct = np.zeros(n, dtype=np.float32)
    direct[KF_DELAY:] = batched(direct_pairs)
    one = np.zeros(n, dtype=np.float32)
    one[1:] = batched(one_pairs)
    composed = np.zeros(n, dtype=np.float32)
    for i in range(KF_DELAY, n):
        composed[i] = one[i - KF_DELAY + 1 : i + 1].sum()
    output = np.full(n, np.nan, dtype=np.float64)
    output[KF_DELAY:] = (1.0 - blend) * direct[KF_DELAY:] + blend * composed[KF_DELAY:]
    return output


@torch.inference_mode()
def predict_three_frame_rotation_sequence(model, ranges, device, batch_size=256):
    """Predict start-to-end yaw from start, midpoint, and end frames."""
    if len(ranges) <= KF_DELAY * DELAY:
        return np.full(len(ranges), np.nan, dtype=np.float64)
    sequences = np.stack(
        [
            np.stack(
                [ranges[i - KF_DELAY], ranges[i - KF_DELAY // 2], ranges[i]],
                axis=0,
            )
            for i in range(KF_DELAY * DELAY, len(ranges))
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    predictions = []
    for start in range(0, len(sequences), batch_size):
        batch = torch.from_numpy(sequences[start : start + batch_size]).to(device)
        predictions.append(model(batch).reshape(-1).float().cpu().numpy())
    output = np.full(len(ranges), np.nan, dtype=np.float64)
    output[KF_DELAY * DELAY :] = np.concatenate(predictions)
    return output


@torch.inference_mode()
def predict_official_rotation(model, pair, device):
    x = torch.from_numpy(np.stack([pair, pair[::-1].copy()])).to(device).float()
    forward, backward = model(x).reshape(2)
    return float(((forward - backward) / 2.0).cpu())


@torch.inference_mode()
def predict_official_rotation_sequence(model, raw_ranges, device, batch_size=512):
    if len(raw_ranges) <= KF_DELAY * DELAY:
        return np.full(len(raw_ranges), np.nan, dtype=np.float64)
    pairs = np.stack(
        [
            np.concatenate([raw_ranges[i - KF_DELAY], raw_ranges[i][::-1]], axis=0)
            for i in range(KF_DELAY * DELAY, len(raw_ranges))
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    predictions = []
    for start in range(0, len(pairs), batch_size):
        batch = torch.from_numpy(pairs[start : start + batch_size]).to(device)
        scores = model(torch.cat([batch, batch[:, ::-1]], dim=0)).reshape(2, -1)
        predictions.append(((scores[0] - scores[1]) / 2.0).float().cpu().numpy())
    output = np.full(len(raw_ranges), np.nan, dtype=np.float64)
    output[KF_DELAY * DELAY :] = np.concatenate(predictions)
    return output


def integrate_radarize_odom(
    data,
    flow_pred,
    rot_net,
    device,
    rotation_scale=1.0,
    rotation_bias=0.0,
    rotation_smooth_alpha=1.0,
    rotation_smooth_threshold=0.0,
    official_rot_net=None,
    hybrid_alpha=1.0,
    rotation_predictions=None,
    official_rotation_predictions=None,
):
    timestamps = []
    xs, ys, thetas = [], [], []
    rotation_pred = np.full(len(data["time"]), np.nan, dtype=np.float64)
    rotation_gt = np.full(len(data["time"]), np.nan, dtype=np.float64)
    last_kf = 0
    keyframes = []
    keyframe_poses = []
    keyframe_gt_yaws = []
    smoothed_rotation = None

    for i in range(len(data["time"])):
        curr_time = float(data["time"][i])
        pose_gt = data["pose_gt"][i]
        current_range = data["ranges"][i]
        current_yaw_gt = float(quat2yaw(pose_gt[3:7]))

        if i < KF_DELAY * DELAY:
            timestamps.append(curr_time)
            xs.append(float(pose_gt[0]))
            ys.append(float(pose_gt[1]))
            thetas.append(current_yaw_gt)
            if i % DELAY == 0:
                last_kf = i
                keyframes.append(current_range)
                keyframe_poses.append([float(pose_gt[0]), float(pose_gt[1]), current_yaw_gt])
                keyframe_gt_yaws.append(current_yaw_gt)
            continue

        vel_pred = flow_pred[i]
        dt = curr_time - timestamps[-1]
        x_pred = xs[-1] + dt * (
            vel_pred[0] * np.cos(thetas[-1]) - vel_pred[1] * np.sin(thetas[-1])
        )
        y_pred = ys[-1] + dt * (
            vel_pred[0] * np.sin(thetas[-1]) + vel_pred[1] * np.cos(thetas[-1])
        )

        pair = np.concatenate([keyframes[-KF_DELAY], reverse_frame(current_range)], axis=0)
        raw_prediction = (
            float(rotation_predictions[i])
            if rotation_predictions is not None
            else predict_rotation(rot_net, pair, device)
        )
        raw_rot_pred = rotation_scale * raw_prediction + rotation_bias
        if rotation_smooth_alpha < 1.0:
            if smoothed_rotation is None:
                smoothed_rotation = raw_rot_pred
            elif (
                rotation_smooth_threshold > 0.0
                and abs(normalize_angle(raw_rot_pred - smoothed_rotation))
                > rotation_smooth_threshold
            ):
                # Smooth only small residual noise.
                smoothed_rotation = raw_rot_pred
            else:
                smoothed_rotation = normalize_angle(
                    rotation_smooth_alpha * raw_rot_pred
                    + (1.0 - rotation_smooth_alpha) * smoothed_rotation
                )
            rot_pred = smoothed_rotation
        else:
            rot_pred = raw_rot_pred
        if official_rot_net is not None:
            official_pair = np.concatenate(
                [
                    data["raw_ranges"][i - KF_DELAY],
                    data["raw_ranges"][i][::-1],
                ],
                axis=0,
            )
            official_prediction = (
                float(official_rotation_predictions[i])
                if official_rotation_predictions is not None
                else predict_official_rotation(official_rot_net, official_pair, device)
            )
            rot_pred = (1.0 - hybrid_alpha) * official_prediction + hybrid_alpha * rot_pred
        rotation_pred[i] = rot_pred
        # Use ground truth only for diagnostics.
        rotation_gt[i] = normalize_angle(current_yaw_gt - keyframe_gt_yaws[-KF_DELAY])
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
            keyframe_gt_yaws.append(current_yaw_gt)

        timestamps.append(curr_time)
        xs.append(x_pred)
        ys.append(y_pred)
        thetas.append(yaw_pred)

    return (
        np.asarray(timestamps),
        np.stack([xs, ys, thetas], axis=1),
        rotation_pred,
        rotation_gt,
    )


def rotation_metrics(prediction, target):
    valid = np.isfinite(prediction) & np.isfinite(target)
    error = normalize_angle(prediction[valid] - target[valid])
    if error.size == 0:
        return {"frames": 0}
    pred = prediction[valid]
    gt = target[valid]
    return {
        "frames": int(error.size),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_std": float(pred.std()),
        "target_std": float(gt.std()),
        "correlation": float(np.corrcoef(pred, gt)[0, 1]) if pred.std() > 1e-9 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation-checkpoint", type=Path, required=True)
    parser.add_argument("--flow-dir", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--output-root", type=Path, default=RADARIZE_DIR / "output_main_0")
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--model-type",
        choices=["pair", "temporal", "fusion", "correlation", "correlation_residual", "local_input_residual", "deep_input_residual", "native_three_channel", "radar_frontend", "raw_correlation_residual", "raw_correlation_adapted", "raw_correlation_azimuth", "radar_adapter", "raw_correlation_re", "three_frame", "temporal_lora", "radar_native", "cartesian"],
        default="pair",
    )
    parser.add_argument(
        "--rotation-scale",
        type=float,
        default=1.0,
        help="Optional scalar learned on validation data; default keeps raw predictions.",
    )
    parser.add_argument(
        "--rotation-bias",
        type=float,
        default=0.0,
        help="Optional validation-fitted additive yaw bias in radians.",
    )
    parser.add_argument(
        "--rotation-smooth-alpha",
        type=float,
        default=1.0,
        help="Circular exponential smoothing for sequential relative-yaw predictions; 1 disables it.",
    )
    parser.add_argument(
        "--rotation-smooth-threshold",
        type=float,
        default=0.0,
        help="If positive, do not smooth a relative-yaw jump larger than this radian threshold.",
    )
    parser.add_argument("--official-rotation-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--doppler-residual-checkpoint",
        type=Path,
        default=None,
        help="Optional Doppler residual trained on the selected range-rotation base.",
    )
    parser.add_argument(
        "--residual-calibrator",
        type=Path,
        default=None,
        help="Optional train-fitted WFM residual calibrator JSON.",
    )
    parser.add_argument(
        "--hybrid-alpha",
        type=float,
        default=1.0,
        help="Weight of WFM rotation in an optional official/WFM blend.",
    )
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--prediction-batch-size", type=int, default=512)
    parser.add_argument(
        "--range-mode", choices=["normalized", "global", "raw"], default="normalized"
    )
    parser.add_argument("--rotation-strategy", choices=["direct", "composed"], default="direct")
    parser.add_argument("--composed-blend", type=float, default=0.3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    rot_net = load_rotation(args.rotation_checkpoint, device, args.model_type)
    doppler_residual = (
        load_doppler_residual(args.doppler_residual_checkpoint, device)
        if args.doppler_residual_checkpoint is not None
        else None
    )
    residual_calibrator = None
    if args.residual_calibrator is not None:
        residual_saved = json.loads(args.residual_calibrator.read_text())
        residual_calibrator = residual_saved["calibrator"]
        print(f"Loaded train-fitted residual calibrator: {args.residual_calibrator}")
    official_rot_net = (
        load_official_rotation(args.official_rotation_checkpoint, device)
        if args.official_rotation_checkpoint is not None
        else None
    )
    odom_dir = args.output_root / f"{args.prefix}_odometry"
    diagnostics_dir = args.output_root / f"{args.prefix}_rotation_predictions"
    odom_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    per_sequence = {}

    for sequence in tqdm(load_test_names(), desc=f"Hybrid {args.prefix}"):
        data = load_sequence(
            DATA_DIR / f"{sequence}.npz",
            args.range_mode,
            include_re=args.model_type == "raw_correlation_re",
        )
        flow_pred = load_flow(args.flow_dir, sequence)
        if len(flow_pred) != len(data["time"]):
            raise ValueError(f"Flow/range length mismatch for {sequence}")
        if args.rotation_strategy == "composed":
            if args.model_type not in ("temporal", "raw_correlation_residual", "raw_correlation_adapted", "raw_correlation_azimuth", "radar_adapter", "raw_correlation_re"):
                raise ValueError(
                    "composed rotation strategy requires a temporal-compatible model"
                )
            rotation_predictions = predict_composed_rotation_sequence(
                rot_net, data["ranges"], device, args.prediction_batch_size, args.composed_blend
            )
        elif args.model_type == "three_frame":
            rotation_predictions = predict_three_frame_rotation_sequence(
                rot_net, data["ranges"], device, args.prediction_batch_size
            )
        else:
            rotation_predictions = predict_rotation_sequence(
                rot_net,
                data["ranges"],
                device,
                args.prediction_batch_size,
                doppler_residual=doppler_residual,
                doppler=data["doppler"],
            )
        if residual_calibrator is not None:
            starts = np.arange(KF_DELAY * DELAY, len(data["ranges"]), dtype=np.int64)
            features = feature_matrix(
                data["ranges"][starts - KF_DELAY * DELAY],
                data["ranges"][starts],
                rotation_predictions[starts],
            )
            rotation_predictions[starts] = apply_calibrator(features, residual_calibrator)
        official_rotation_predictions = None
        if official_rot_net is not None:
            official_rotation_predictions = predict_official_rotation_sequence(
                official_rot_net, data["raw_ranges"], device, args.prediction_batch_size
            )
        timestamps, states, rotation_pred, rotation_gt = integrate_radarize_odom(
            data,
            flow_pred,
            rot_net,
            device,
            rotation_scale=args.rotation_scale,
            rotation_bias=args.rotation_bias,
            rotation_smooth_alpha=args.rotation_smooth_alpha,
            rotation_smooth_threshold=args.rotation_smooth_threshold,
            official_rot_net=official_rot_net,
            hybrid_alpha=args.hybrid_alpha,
            rotation_predictions=rotation_predictions,
            official_rotation_predictions=official_rotation_predictions,
        )
        trajectory = np.concatenate(
            [
                timestamps[:, None],
                states[:, :2],
                np.zeros((len(states), 1)),
                yaw2quat(states[:, 2]),
            ],
            axis=1,
        )
        np.savetxt(odom_dir / f"{sequence}.txt", trajectory, delimiter=" ")
        np.savez_compressed(
            diagnostics_dir / f"{sequence}.npz",
            rotation_pred=rotation_pred,
            rotation_gt=rotation_gt,
        )
        per_sequence[sequence] = rotation_metrics(rotation_pred, rotation_gt)

    valid_metrics = [m for m in per_sequence.values() if m.get("frames", 0) > 0]
    summary = {
        "mae": float(np.mean([m["mae"] for m in valid_metrics])),
        "rmse": float(np.mean([m["rmse"] for m in valid_metrics])),
        "prediction_std": float(np.mean([m["prediction_std"] for m in valid_metrics])),
        "target_std": float(np.mean([m["target_std"] for m in valid_metrics])),
        "correlation": float(np.mean([m["correlation"] for m in valid_metrics])),
    }
    metrics = {
        "device": str(device),
        "sequences": len(per_sequence),
        "subsample_factor": SUBSAMPLE_FACTOR,
        "rotation_raw_frame_interval": SUBSAMPLE_FACTOR * KF_DELAY,
        "rotation_scale": args.rotation_scale,
        "rotation_bias": args.rotation_bias,
        "rotation_smooth_alpha": args.rotation_smooth_alpha,
        "rotation_smooth_threshold": args.rotation_smooth_threshold,
        "hybrid_alpha": args.hybrid_alpha,
        "official_rotation_checkpoint": str(args.official_rotation_checkpoint)
        if args.official_rotation_checkpoint is not None
        else None,
        "rotation_checkpoint": str(args.rotation_checkpoint),
        "residual_calibrator": str(args.residual_calibrator)
        if args.residual_calibrator is not None
        else None,
        "flow_dir": str(args.flow_dir),
        "scan_pipeline": "official Radarize U-Net; not replaced in this experiment",
        "range_mode": args.range_mode,
        "rotation_strategy": args.rotation_strategy,
        "composed_blend": args.composed_blend,
        "rotation_summary_mean_over_sequences": summary,
        "per_sequence": per_sequence,
    }
    metrics_path = args.output_root / f"{args.prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_sequence"}, indent=2))
    print(f"Wrote odometry: {odom_dir}")


if __name__ == "__main__":
    main()
