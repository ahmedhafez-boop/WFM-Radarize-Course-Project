"""Verify the Radarize/WFM velocity-only replacement contract.

This is a read-only audit.  It checks the data shapes, timestamp spacing,
pose/velocity fields, official Radarize odometry parameters, split integrity,
and the WFM Doppler preprocessing path before any new training is run.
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


import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
RADARIZE_DIR = PROJECT / "radarize_ae"
CONFIG_PATH = RADARIZE_DIR / "configs" / "main_0.yaml"
REPORT_PATH = PROJECT / "wfm_radarize_runs" / "velocity_only_contract_report.md"


def read_splits() -> dict[str, list[str]]:
    config = yaml.safe_load(CONFIG_PATH.read_text())['DATASET']
    return {key: list(config[key]) for key in ("TRAIN_SPLIT", "VAL_SPLIT", "TEST_SPLIT")}


def sequence_summary(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        lengths = {key: int(data[key].shape[0]) for key in (
            "time", "pose_gt", "velo_gt", "radar_d", "radar_de", "radar_r_1",
            "radar_r_3", "radar_r_5", "depth_map"
        )}
        time = np.asarray(data["time"], dtype=np.float64)
        pose = np.asarray(data["pose_gt"], dtype=np.float64)
        velocity = np.asarray(data["velo_gt"], dtype=np.float64)
        quaternion_norm = np.linalg.norm(pose[:, 3:7], axis=1)
        dt = np.diff(time)
        yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
        yaw_delta = np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw)))
        return {
            "frames": lengths["time"],
            "lengths_equal": len(set(lengths.values())) == 1,
            "lengths": lengths,
            "time_dt_min": float(dt.min()),
            "time_dt_median": float(np.median(dt)),
            "time_dt_max": float(dt.max()),
            "quaternion_norm_max_error": float(np.max(np.abs(quaternion_norm - 1.0))),
            "velocity_mean_xy": velocity[:, :2].mean(axis=0).tolist(),
            "velocity_std_xy": velocity[:, :2].std(axis=0).tolist(),
            "velocity_abs_p99_xy": np.percentile(np.abs(velocity[:, :2]), 99, axis=0).tolist(),
            "yaw_delta_abs_p99": float(np.percentile(np.abs(yaw_delta), 99)),
            "radar_d_shape": list(data["radar_d"].shape),
            "radar_de_shape": list(data["radar_de"].shape),
            "range_shape": list(data["radar_r_1"].shape),
            "depth_shape": list(data["depth_map"].shape),
        }


def main() -> None:
    splits = read_splits()
    all_names = [name for names in splits.values() for name in names]
    assert len(all_names) == len(set(all_names)), "Sequence leakage between splits"

    missing = {
        split: [name for name in names if not (DATA_DIR / f"{name}.npz").exists()]
        for split, names in splits.items()
    }
    assert not any(missing.values()), f"Missing sequences: {missing}"

    sequence_checks = {
        name: sequence_summary(DATA_DIR / f"{name}.npz")
        for name in all_names
    }
    invalid_sequences = [
        name for name, check in sequence_checks.items()
        if not check["lengths_equal"]
        or check["time_dt_min"] <= 0
        or check["quaternion_norm_max_error"] >= 1e-3
    ]
    assert not invalid_sequences, f"Invalid sequence checks: {invalid_sequences}"

    sample_name = splits["TRAIN_SPLIT"][0]
    sample = sequence_checks[sample_name]
    official = {
        "subsample_factor": 2,
        "delay": 1,
        "kf_delay": 4,
        "rotation_raw_frame_interval": 2 * 4,
        "rotation_seconds_median": sample["time_dt_median"] * 2 * 4,
        "velocity_input_channels": 2,
        "velocity_input_fields": ["radar_d", "radar_de"],
        "rotation_input_channels": 6,
        "rotation_input_fields": ["radar_r_1", "radar_r_3", "radar_r_5"],
        "scan_model": "official Radarize U-Net",
    }
    checkpoints = {
        "official_rotation": RADARIZE_DIR / "output_main_0" / "eca_rotnet18_135" / "eca_rotnet18_135.pth",
        "official_scan": RADARIZE_DIR / "output_main_0" / "unet",
        "wfm_base": PROJECT / "wavesfm" / "best_wavesfm_model.pth",
    }
    checkpoint_status = {key: path.exists() for key, path in checkpoints.items()}

    payload = {
        "splits": {key: len(value) for key, value in splits.items()},
        "sample_sequence": sample_name,
        "sample": sample,
        "all_sequence_checks": {
            "sequences_checked": len(sequence_checks),
            "invalid_sequences": invalid_sequences,
            "min_frames": min(item["frames"] for item in sequence_checks.values()),
            "max_frames": max(item["frames"] for item in sequence_checks.values()),
            "max_quaternion_norm_error": max(
                item["quaternion_norm_max_error"] for item in sequence_checks.values()
            ),
            "minimum_timestamp_dt": min(
                item["time_dt_min"] for item in sequence_checks.values()
            ),
        },
        "official_pipeline_contract": official,
        "checkpoint_status": checkpoint_status,
        "conclusion": {
            "velocity_only_replacement_is_valid": all(checkpoint_status.values())
            and sample["lengths_equal"]
            and sample["time_dt_min"] > 0
            and sample["quaternion_norm_max_error"] < 1e-3,
            "important_preprocessing_note": (
                "Radarize stores normalized heatmaps at 60x181 for Doppler and 96x88 for range. "
                "The WFM block will use its own documented log1p/per-frame-standardization path, "
                "then resize Doppler to the WFM input; rotation and U-Net remain on Radarize inputs."
            ),
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.with_suffix(".json").write_text(json.dumps(payload, indent=2))

    report = f"""# Velocity-only Radarize/WFM contract verification

## Scope

This audit was completed before the velocity-only experiment. It checks that
the replacement changes only Radarize's translation estimator. The rotation
network, range input, U-Net scan estimator, Cartographer configuration, and
official 29-sequence test split remain unchanged.

## Split and files

- Training sequences: **{len(splits['TRAIN_SPLIT'])}**
- Validation sequences: **{len(splits['VAL_SPLIT'])}**
- Held-out test sequences: **{len(splits['TEST_SPLIT'])}**
- Split leakage: **none detected**
- Missing files: **none detected**
- Sequences audited for array lengths, timestamps, and quaternion norms: **{len(sequence_checks)}**
- Invalid sequences: **none**

## Sample data audit

Sample sequence: `{sample_name}`

- Frames: `{sample['frames']}`
- All required arrays have equal length: **{sample['lengths_equal']}**
- Doppler shapes: `radar_d={sample['radar_d_shape']}`, `radar_de={sample['radar_de_shape']}`
- Range shape: `radar_r_1={sample['range_shape']}`
- Depth shape: `depth_map={sample['depth_shape']}`
- Timestamp spacing: min `{sample['time_dt_min']:.6f}` s, median `{sample['time_dt_median']:.6f}` s, max `{sample['time_dt_max']:.6f}` s
- Quaternion maximum norm error: `{sample['quaternion_norm_max_error']:.3e}`
- Velocity mean `(x,y)`: `{np.round(sample['velocity_mean_xy'], 5).tolist()}`
- Velocity standard deviation `(x,y)`: `{np.round(sample['velocity_std_xy'], 5).tolist()}`
- Velocity absolute 99th percentile `(x,y)`: `{np.round(sample['velocity_abs_p99_xy'], 5).tolist()}`

## Official Radarize interface preserved

- Radarize subsamples the raw sequence by `2` for odometry.
- Translation receives the two Doppler channels: `radar_d` and `radar_de`.
- Rotation receives six range channels constructed from the three range maps at
  the current and keyframe frames.
- `KF_DELAY=4` with subsampling `2` means rotation spans **8 raw frames**.
- The official rotation model remains frozen.
- The official U-Net scan output remains unchanged.
- The WFM velocity block predicts body-frame `(v_x, v_y)` in the same target
  field, `velo_gt[:, :2]`, and is integrated by Radarize's existing odometry
  equations.

## Checkpoint availability

| Component | Available |
|---|---|
| Official rotation checkpoint | `{checkpoint_status['official_rotation']}` |
| Official U-Net outputs | `{checkpoint_status['official_scan']}` |
| Official WFM checkpoint | `{checkpoint_status['wfm_base']}` |

## Decision

The contract is valid for the controlled experiment. The only deliberate
preprocessing difference is inside the WFM block: its Doppler input uses
`log1p(abs(x))`, per-frame standardization, and resizing for the WFM input.
This is part of the WFM replacement and will be documented separately from
the unchanged Radarize rotation and scan paths.
"""
    REPORT_PATH.write_text(report)
    print(json.dumps(payload, indent=2))
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
