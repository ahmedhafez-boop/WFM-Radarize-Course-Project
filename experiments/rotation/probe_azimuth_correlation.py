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

"""Quick train/validation probe for a classical circular azimuth cue."""

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from sklearn.linear_model import Ridge


PROJECT = _REPO_ROOT
DATA = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
SHIFTS = np.arange(-30, 31)


def normalize(x):
    x = np.log1p(np.abs(x.astype(np.float32)))
    mean = x.mean(axis=(1, 2), keepdims=True)
    std = x.std(axis=(1, 2), keepdims=True)
    return (x - mean) / (std + 1e-6)


def collect(names):
    features, targets = [], []
    for name in names:
        with np.load(DATA / f"{name}.npz") as data:
            indices = np.arange(0, len(data["time"]), 2)
            ranges = np.stack(
                [data["radar_r_1"][indices, 0], data["radar_r_3"][indices, 0], data["radar_r_5"][indices, 0]],
                axis=1,
            )
            ranges = normalize(ranges)
            yaw = Rotation.from_quat(data["pose_gt"][indices, 3:7]).as_euler("ZYX")[:, 0]
        previous = ranges[:-4].mean(axis=1)
        current = ranges[4:, ::-1].mean(axis=1)
        previous -= previous.mean(axis=1, keepdims=True)
        current -= current.mean(axis=1, keepdims=True)
        # FFT computes all circular azimuth correlations at once.
        correlation_all = np.fft.irfft(
            np.fft.rfft(previous, axis=2) * np.conj(np.fft.rfft(current, axis=2)),
            n=previous.shape[2],
            axis=2,
        ).sum(axis=1)
        correlation_all /= previous.shape[1] * previous.shape[2]
        correlation_matrix = np.stack(
            [correlation_all[:, int(shift) % previous.shape[2]] for shift in SHIFTS],
            axis=1,
        )
        targets_all = np.arctan2(
            np.sin(yaw[4:] - yaw[:-4]), np.cos(yaw[4:] - yaw[:-4])
        )
        for correlation, target in zip(correlation_matrix, targets_all):
            weights = np.exp(12.0 * (correlation - correlation.max()))
            weights /= weights.sum()
            soft_shift = float((weights * SHIFTS).sum())
            confidence = float(correlation.max() - np.partition(correlation, -2)[-2])
            spread = float(np.sqrt((weights * (SHIFTS - soft_shift) ** 2).sum()))
            features.append(
                [soft_shift, soft_shift**2, confidence, spread, float(correlation.max()), 1.0]
            )
            targets.append(float(target))
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def main():
    config = yaml.safe_load(CONFIG.read_text())["DATASET"]
    train_x, train_y = collect(config["TRAIN_SPLIT"])
    val_x, val_y = collect(config["VAL_SPLIT"])
    for alpha in (1e-4, 1e-2, 1.0, 100.0):
        model = Ridge(alpha=alpha).fit(train_x, train_y)
        prediction = model.predict(val_x)
        error = np.arctan2(np.sin(prediction - val_y), np.cos(prediction - val_y))
        print({
            "alpha": alpha,
            "train_windows": len(train_y),
            "val_rmse": float(np.sqrt(np.mean(error**2))),
            "val_mae": float(np.mean(np.abs(error))),
            "correlation": float(np.corrcoef(prediction, val_y)[0, 1]),
            "target_std": float(val_y.std()),
        })


if __name__ == "__main__":
    main()
