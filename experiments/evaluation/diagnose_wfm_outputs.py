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

from pathlib import Path
import argparse
import json

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


ROOT = _REPO_ROOT
RAW_ROOT = ROOT / "Radarize dataset" / "data" / "all"
parser = argparse.ArgumentParser()
parser.add_argument("--prediction-dir", default="lora_full_predictions")
parser.add_argument("--rotation-lag", type=int, default=3)
parser.add_argument("--output", default=None)
args = parser.parse_args()
PRED_ROOT = ROOT / "radarize_ae" / "output_main_0" / args.prediction_dir
OFFICIAL_SCAN_ROOT = ROOT / "radarize_ae" / "output_main_0" / "unet"
SEQUENCES = yaml.safe_load(
    (ROOT / "radarize_ae" / "configs" / "main_0.yaml").read_text()
)["DATASET"]["TEST_SPLIT"]


def yaw(quaternion):
    return Rotation.from_quat(quaternion).as_euler("ZYX")[:, 0]


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


flow_mae = []
flow_rmse = []
rotation_mae = []
mapping_dice = []
mapping_iou = []
mapping_pred_fraction = []
mapping_gt_fraction = []
scan_range_mae = []
scan_no_hit_pred = []
scan_no_hit_gt = []
official_scan_range_mae = []
official_scan_no_hit = []

for sequence in SEQUENCES:
    with np.load(RAW_ROOT / f"{sequence}.npz", allow_pickle=False) as data:
        flow_gt = np.asarray(data["velo_gt"])[:, :2].astype(np.float64)
        depth_gt = np.asarray(data["depth_map"])[:, 0] > 0
        pose = np.asarray(data["pose_gt"])

    with np.load(PRED_ROOT / f"{sequence}.npz", allow_pickle=False) as prediction:
        flow = np.asarray(prediction["flow"]).astype(np.float64)
        rotation = np.asarray(prediction["rotation"]).astype(np.float64)
        mapping = np.asarray(prediction["mapping"])[:, 0].astype(bool)
    with np.load(OFFICIAL_SCAN_ROOT / f"{sequence}.npz", allow_pickle=False) as official:
        official_mapping = np.asarray(official["depth_map"])[:, 0].astype(bool)

    count = min(
        len(flow), len(flow_gt), len(mapping), len(depth_gt), len(official_mapping)
    )
    flow_error = flow[:count] - flow_gt[:count]
    flow_mae.append(np.mean(np.abs(flow_error), axis=0))
    flow_rmse.append(np.sqrt(np.mean(flow_error**2, axis=0)))

    gt_yaw = yaw(pose[:count, 3:7])
    rotation_target = np.array(
        [wrap(gt_yaw[i] - gt_yaw[max(0, i - args.rotation_lag)]) for i in range(count)]
    )
    rotation_mae.append(
        np.mean(np.abs(wrap(rotation[:count] - rotation_target)))
    )

    predicted_map = mapping[:count]
    true_map = depth_gt[:count]
    intersection = np.logical_and(predicted_map, true_map).sum(axis=(1, 2))
    denominator = predicted_map.sum(axis=(1, 2)) + true_map.sum(axis=(1, 2))
    union = np.logical_or(predicted_map, true_map).sum(axis=(1, 2))
    mapping_dice.append(np.mean(np.where(denominator > 0, 2 * intersection / denominator, 1.0)))
    mapping_iou.append(np.mean(np.where(union > 0, intersection / union, 1.0)))
    mapping_pred_fraction.append(predicted_map.mean())
    mapping_gt_fraction.append(true_map.mean())

    predicted_occupied = ~predicted_map
    true_occupied = ~true_map
    predicted_has_hit = predicted_occupied.any(axis=1)
    true_has_hit = true_occupied.any(axis=1)
    predicted_first = np.argmax(predicted_occupied, axis=1)
    true_first = np.argmax(true_occupied, axis=1)
    predicted_range = np.where(predicted_has_hit, predicted_first, 96) * (4.284 / 96.0)
    true_range = np.where(true_has_hit, true_first, 96) * (4.284 / 96.0)
    scan_range_mae.append(np.mean(np.abs(predicted_range - true_range)))
    scan_no_hit_pred.append(1.0 - predicted_has_hit.mean())
    scan_no_hit_gt.append(1.0 - true_has_hit.mean())

    official = official_mapping[:count]
    official_occupied = ~official
    official_has_hit = official_occupied.any(axis=1)
    official_first = np.argmax(official_occupied, axis=1)
    official_range = np.where(official_has_hit, official_first, 96) * (4.284 / 96.0)
    official_scan_range_mae.append(np.mean(np.abs(official_range - true_range)))
    official_scan_no_hit.append(1.0 - official_has_hit.mean())


summary = {
    "sequences": len(SEQUENCES),
    "flow_mae_xy": np.mean(flow_mae, axis=0).tolist(),
    "flow_rmse_xy": np.mean(flow_rmse, axis=0).tolist(),
    "rotation_mae_rad": float(np.mean(rotation_mae)),
    "mapping_dice": float(np.mean(mapping_dice)),
    "mapping_iou": float(np.mean(mapping_iou)),
    "mapping_foreground_fraction_pred": float(np.mean(mapping_pred_fraction)),
    "mapping_foreground_fraction_gt": float(np.mean(mapping_gt_fraction)),
    "scan_range_mae_m": float(np.mean(scan_range_mae)),
    "scan_no_hit_fraction_pred": float(np.mean(scan_no_hit_pred)),
    "scan_no_hit_fraction_gt": float(np.mean(scan_no_hit_gt)),
    "official_scan_range_mae_m": float(np.mean(official_scan_range_mae)),
    "official_scan_no_hit_fraction": float(np.mean(official_scan_no_hit)),
}
print(json.dumps(summary, indent=2))
if args.output:
    Path(args.output).write_text(json.dumps(summary, indent=2))
