"""Geometric supervised WFM rotation adaptation.

This is a focused replacement for Radarize's rotation block.  It deliberately
uses Radarize's exact rotation input contract:

    previous [r1, r3, r5] + current [r5, r3, r1]

The model adds three radar-specific ideas:

* cyclic azimuth position features;
* circular cross-correlation between the two range frames;
* multi-horizon accumulated-yaw supervision.

The official Radarize rotation network is also used as an optional teacher.
Checkpoint selection uses validation yaw-trajectory drift, not only frame loss.
Calibration is fitted on validation sequences after training and never on the
29-sequence test split.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
WAVESFM_ROOT = PROJECT / "wavesfm"
WFM_CHECKPOINT = PROJECT / "wfm_radarize_runs" / "supervised_rotation_full" / "best.pth"
OFFICIAL_ROTATION = (
    PROJECT / "radarize_ae" / "output_main_0" / "eca_rotnet18_135" / "eca_rotnet18_135.pth"
)
IMAGE_SIZE = 224
SUBSAMPLE_FACTOR = 2
BASE_LAG = 4
# Two horizons are enough to expose accumulated drift while keeping this
# focused experiment practical on a single GPU.  The base horizon is the exact
# Radarize four-keyframe interval; the second horizon is twice as long.
HORIZONS = (4, 8)
RANGE_NAMES = ("radar_r_1", "radar_r_3", "radar_r_5")

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(WAVESFM_ROOT))
sys.path.insert(0, str(PROJECT / "radarize_ae"))

from wfm_radarize_complete import load_wfm_backbone  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wrap_angle(value):
    return np.arctan2(np.sin(value), np.cos(value))


def normalize_range(array):
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.log1p(np.abs(array)).astype(np.float32)
    mean = array.mean(axis=(1, 2), keepdims=True)
    std = array.std(axis=(1, 2), keepdims=True)
    return np.where(std > 1e-6, (array - mean) / std, array).astype(np.float32)


def load_splits():
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    return {
        key: [DATA_DIR / f"{name}.npz" for name in config[key]]
        for key in ("TRAIN_SPLIT", "VAL_SPLIT", "TEST_SPLIT")
    }


class RotationSequenceDataset(Dataset):
    """Sample exact Radarize pairs and longer accumulated-yaw pairs."""

    def __init__(self, files, stride=4, max_horizon=16):
        self.files = [Path(path) for path in files]
        self.stride = int(stride)
        self.max_horizon = int(max_horizon)
        self.samples = []
        self._cache_path = None
        self._cache = None
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = len(data["time"]) // SUBSAMPLE_FACTOR
            for start in range(0, max(0, count - self.max_horizon), self.stride):
                self.samples.append((file_index, start))

    def __len__(self):
        return len(self.samples)

    def _load_sequence(self, path):
        if self._cache_path == path:
            return self._cache
        with np.load(path, allow_pickle=False) as data:
            indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
            ranges = np.stack(
                [normalize_range(data[name][indices]) for name in RANGE_NAMES], axis=1
            )
            raw_ranges = np.concatenate(
                [data[name][indices] for name in RANGE_NAMES], axis=1
            ).astype(np.float32)
            pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
        self._cache = {"ranges": ranges, "raw_ranges": raw_ranges, "yaw": yaw}
        self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        sequence = self._load_sequence(self.files[file_index])
        current_ids = np.asarray([start + horizon for horizon in HORIZONS])
        target = wrap_angle(sequence["yaw"][current_ids] - sequence["yaw"][start])
        return {
            "sequence": self.files[file_index].stem,
            "start": torch.tensor(start, dtype=torch.long),
            "previous": torch.from_numpy(sequence["ranges"][start]).float(),
            "current": torch.from_numpy(sequence["ranges"][current_ids]).float(),
            "teacher_previous": torch.from_numpy(sequence["raw_ranges"][start]).float(),
            "teacher_current": torch.from_numpy(
                sequence["raw_ranges"][current_ids]
            ).float(),
            "target": torch.from_numpy(target[:, None].astype(np.float32)),
            "yaw_start": torch.tensor(sequence["yaw"][start], dtype=torch.float32),
        }


class SequenceBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle):
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.groups = {}
        for index, (file_index, _) in enumerate(dataset.samples):
            self.groups.setdefault(file_index, []).append(index)

    def __iter__(self):
        order = list(self.groups)
        rng = np.random.default_rng(42)
        if self.shuffle:
            rng.shuffle(order)
        for file_index in order:
            indices = list(self.groups[file_index])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start : start + self.batch_size]

    def __len__(self):
        return sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.groups.values()
        )


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


class GeometricRotationWFM(nn.Module):
    """WFM encoder with Radarize-exact pair input and geometric features."""

    def __init__(self, max_shift=8):
        super().__init__()
        import models_vit

        self.backbone = models_vit.vit_multi_small(
            modality="vision",
            num_outputs=1,
            global_pool="token",
            vis_img_size=IMAGE_SIZE,
            vis_patch=16,
            vis_in_chans_actual=1,
            iq_segment_len=256,
            iq_downsample=None,
            iq_target_len=1024,
            use_conditional_ln=False,
        )
        self.embed_size = self.backbone.embed_dim
        self.grid = IMAGE_SIZE // 16
        self.max_shift = int(max_shift)
        self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        self.azimuth_projection = nn.Linear(2, self.embed_size)
        correlation_size = 2 * self.max_shift + 1
        # The rotation head must receive features from the real six-channel
        # Radarize pair.  The previous version encoded each frame as a
        # self-pair, which removed the temporal relationship before the head.
        # Here the WFM CLS token and spatial summary both come from
        # [previous, reverse(current)].
        input_size = 3 * self.embed_size + correlation_size
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, self.embed_size // 2),
            nn.GELU(),
            nn.Linear(self.embed_size // 2, 1),
        )

        with torch.no_grad():
            self.range_adapter.weight.fill_(1.0 / 6.0)

        azimuth = torch.linspace(-np.pi, np.pi, self.grid)
        azimuth_grid = azimuth[None, :].repeat(self.grid, 1)
        self.register_buffer(
            "azimuth_position",
            torch.stack([torch.sin(azimuth_grid), torch.cos(azimuth_grid)], dim=-1),
        )

    def _encode_pair(self, previous, current):
        # This is exactly Radarize's six-channel contract:
        # previous [r1,r3,r5] + current [r5,r3,r1].
        pair = torch.cat([previous, torch.flip(current, dims=[1])], dim=1)
        pair = F.interpolate(
            pair, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        tokens, token_mask = self.backbone._tokens_from_vision(
            self.range_adapter(pair)
        )
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        cls = encoded[:, 0]
        patches = encoded[:, 1:].transpose(1, 2)
        patches = patches.reshape(-1, self.embed_size, self.grid, self.grid)
        position = self.azimuth_projection(self.azimuth_position)
        position = position.permute(2, 0, 1).unsqueeze(0)
        patches = patches + position
        return cls, patches

    def _correlation(self, first, second):
        first = F.normalize(first, dim=1)
        second = F.normalize(second, dim=1)
        values = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(second, shifts=shift, dims=3)
            values.append((first * shifted).sum(dim=1).mean(dim=(1, 2)))
        return torch.stack(values, dim=1)

    def _input_correlation(self, previous, current):
        previous = F.normalize(previous, dim=1)
        current = F.normalize(current, dim=1)
        values = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(current, shifts=shift, dims=3)
            values.append((previous * shifted).mean(dim=(1, 2, 3)))
        return torch.stack(values, dim=1)

    def _score(self, previous, current):
        # This is the actual Radarize temporal input, not two independent
        # frame encodings: [prev_r1, prev_r3, prev_r5, curr_r5, curr_r3, curr_r1].
        pair_cls, pair_patches = self._encode_pair(previous, current)
        patch_mean = pair_patches.mean(dim=(2, 3))
        patch_std = pair_patches.std(dim=(2, 3), unbiased=False)
        input_corr = self._input_correlation(previous, current)
        features = torch.cat(
            [pair_cls, patch_mean, patch_std, input_corr],
            dim=1,
        )
        return self.rotation_head(features)

    def forward(self, previous, current):
        forward = self._score(previous, current)
        reverse = self._score(current, previous)
        return forward, reverse


class PhaseRotationWFM(nn.Module):
    """Frame-wise WFM features plus an explicit radar phase/correlation cue.

    This keeps the frame-wise representation that was strongest in the first
    geometric experiment, but exposes the physical azimuth displacement as
    differentiable features.  The model still predicts both directions and
    averages them, so it remains a WFM rotation replacement rather than a
    Radarize teacher at inference time.
    """

    def __init__(self, max_shift=8, native_patch_channels=False):
        super().__init__()
        import models_vit

        self.native_patch_channels = bool(native_patch_channels)
        self.backbone = models_vit.vit_multi_small(
            modality="vision",
            num_outputs=1,
            global_pool="token",
            vis_img_size=IMAGE_SIZE,
            vis_patch=16,
            vis_in_chans_actual=6 if self.native_patch_channels else 1,
            native_patch_channels=self.native_patch_channels,
            iq_segment_len=256,
            iq_downsample=None,
            iq_target_len=1024,
            use_conditional_ln=False,
        )
        self.embed_size = self.backbone.embed_dim
        self.grid = IMAGE_SIZE // 16
        self.max_shift = int(max_shift)
        if not self.native_patch_channels:
            self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        self.azimuth_projection = nn.Linear(2, self.embed_size)
        correlation_size = 2 * self.max_shift + 1
        input_size = 3 * self.embed_size + 2 * correlation_size + 2
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, self.embed_size // 2),
            nn.GELU(),
            nn.Linear(self.embed_size // 2, 1),
        )
        with torch.no_grad():
            if not self.native_patch_channels:
                self.range_adapter.weight.fill_(1.0 / 6.0)

        azimuth = torch.linspace(-np.pi, np.pi, self.grid)
        azimuth_grid = azimuth[None, :].repeat(self.grid, 1)
        self.register_buffer(
            "azimuth_position",
            torch.stack([torch.sin(azimuth_grid), torch.cos(azimuth_grid)], dim=-1),
        )
        shifts = torch.arange(-self.max_shift, self.max_shift + 1).float()
        self.register_buffer("correlation_shifts", shifts)

    def _encode_pair(self, previous, current):
        pair = torch.cat([previous, torch.flip(current, dims=[1])], dim=1)
        pair = F.interpolate(
            pair, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        vision_input = pair if self.native_patch_channels else self.range_adapter(pair)
        tokens, token_mask = self.backbone._tokens_from_vision(vision_input)
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        cls = encoded[:, 0]
        patches = encoded[:, 1:].transpose(1, 2)
        patches = patches.reshape(-1, self.embed_size, self.grid, self.grid)
        position = self.azimuth_projection(self.azimuth_position)
        position = position.permute(2, 0, 1).unsqueeze(0)
        return cls, patches + position

    def _correlation(self, first, second):
        first = F.normalize(first, dim=1)
        second = F.normalize(second, dim=1)
        values = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(second, shifts=shift, dims=3)
            values.append((first * shifted).sum(dim=1).mean(dim=(1, 2)))
        return torch.stack(values, dim=1)

    def _input_correlation(self, previous, current):
        previous = F.normalize(previous, dim=1)
        current = F.normalize(current, dim=1)
        values = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(current, shifts=shift, dims=3)
            values.append((previous * shifted).mean(dim=(1, 2, 3)))
        return torch.stack(values, dim=1)

    def _phase_features(self, correlation):
        # Soft argmax gives a differentiable sub-pixel azimuth displacement.
        weights = torch.softmax(8.0 * correlation, dim=1)
        shift = (weights * self.correlation_shifts).sum(dim=1, keepdim=True)
        centered = correlation - correlation.mean(dim=1, keepdim=True)
        confidence = centered.max(dim=1, keepdim=True).values
        return torch.cat([shift / self.max_shift, confidence], dim=1)

    def _score(self, previous, current):
        previous_cls, previous_patches = self._encode_pair(previous, previous)
        current_cls, current_patches = self._encode_pair(current, current)
        patch_corr = self._correlation(previous_patches, current_patches)
        input_corr = self._input_correlation(previous, current)
        phase = self._phase_features(input_corr)
        features = torch.cat(
            [previous_cls, current_cls, current_cls - previous_cls,
             patch_corr, input_corr, phase],
            dim=1,
        )
        return self.rotation_head(features)

    def forward(self, previous, current):
        forward = self._score(previous, current)
        reverse = self._score(current, previous)
        return forward, reverse


def load_initialization(model, checkpoint):
    if checkpoint is None:
        load_wfm_backbone(model)
        return
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    # Preserve the pretrained one-channel patch filter when a native six-
    # channel embedding is requested.  Dividing by six makes the initial
    # native embedding exactly reproduce the old channel-average response.
    patch_key = "backbone.vis_patch_embed.proj.weight"
    if (
        patch_key in state
        and patch_key in current
        and state[patch_key].ndim == 4
        and state[patch_key].shape[1] == 1
        and current[patch_key].shape[1] == 6
        and state[patch_key].shape[0] == current[patch_key].shape[0]
    ):
        compatible[patch_key] = state[patch_key].repeat(1, 6, 1, 1) / 6.0
        print("Initialized native six-channel patch embedding from one-channel WFM weights")
    model.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} compatible tensors from {checkpoint}")


def load_teacher(device):
    # Import lazily so the WFM model can still be inspected without loading
    # Radarize's torchvision-dependent teacher module.
    from radarize.rotnet.model import ECAResNet18

    saved = torch.load(OFFICIAL_ROTATION, map_location="cpu", weights_only=False)
    teacher = ECAResNet18(**saved["model_kwargs"])
    teacher.load_state_dict(saved["model_state_dict"])
    teacher.to(device).eval()
    return teacher


@torch.inference_mode()
def teacher_prediction(teacher, previous, current):
    pair = torch.cat([previous, torch.flip(current, dims=[1])], dim=1)
    reverse = torch.flip(pair, dims=[1])
    output = teacher(torch.cat([pair, reverse], dim=0)).reshape(2, -1)
    return (output[0] - output[1]) / 2.0


def circular_smooth_l1(prediction, target, reduction="mean"):
    error = torch.atan2(
        torch.sin(prediction - target), torch.cos(prediction - target)
    )
    return F.smooth_l1_loss(error, torch.zeros_like(error), reduction=reduction)


def rotation_loss(model, teacher, batch, device, teacher_weight):
    previous = batch["previous"]
    batch_size, horizon_count = batch["current"].shape[:2]
    previous_flat = (
        previous[:, None]
        .expand(-1, horizon_count, -1, -1, -1)
        .reshape(batch_size * horizon_count, *previous.shape[1:])
    )
    current_flat = batch["current"].reshape(
        batch_size * horizon_count, *batch["current"].shape[2:]
    )
    target_flat = batch["target"].reshape(batch_size * horizon_count, 1)
    forward, reverse = model(previous_flat, current_flat)
    prediction_flat = (forward - reverse) / 2.0
    direction_error = 0.5 * (
        circular_smooth_l1(forward, target_flat, reduction="none")
        + circular_smooth_l1(reverse, -target_flat, reduction="none")
    )
    accumulated_error = circular_smooth_l1(
        prediction_flat, target_flat, reduction="none"
    )
    horizon_weights = (1.0, 0.7)
    horizon_weight_tensor = torch.tensor(
        horizon_weights, dtype=prediction_flat.dtype, device=device
    ).repeat(batch_size)
    weighted = (0.5 * direction_error + 0.5 * accumulated_error).reshape(-1)
    weighted = weighted * horizon_weight_tensor
    total = weighted.mean() / (sum(horizon_weights) / len(horizon_weights))
    predictions = prediction_flat.reshape(batch_size, horizon_count, 1)
    parts = {
        f"h{HORIZONS[index]}": float(
            circular_smooth_l1(
                prediction_flat.reshape(batch_size, horizon_count, 1)[:, index],
                batch["target"][:, index],
            ).detach()
        )
        for index in range(horizon_count)
    }
    if teacher is not None:
        with torch.no_grad():
            teacher_value = teacher_prediction(
                teacher,
                batch["teacher_previous"],
                batch["teacher_current"][:, 0],
            )
        distillation = circular_smooth_l1(predictions[:, 0], teacher_value)
        total = total + teacher_weight * distillation
        parts["teacher"] = float(distillation.detach())
    return total, predictions, parts


@torch.inference_mode()
def evaluate(model, teacher, loader, device, teacher_weight, use_teacher):
    model.eval()
    absolute = squared = count = 0.0
    predictions = []
    targets = []
    trajectory_data = {}
    total_loss = 0.0
    for batch in loader:
        batch = move_batch(batch, device)
        loss, estimate, _ = rotation_loss(
            model, teacher if use_teacher else None, batch, device, teacher_weight
        )
        total_loss += float(loss)
        error = torch.atan2(
            torch.sin(estimate[:, 0] - batch["target"][:, 0]),
            torch.cos(estimate[:, 0] - batch["target"][:, 0]),
        )
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
        predictions.append(estimate[:, 0].cpu().numpy())
        targets.append(batch["target"][:, 0].cpu().numpy())
        for name, start, pred, target, yaw_start in zip(
            batch["sequence"],
            batch["start"].cpu().numpy(),
            estimate[:, 0].cpu().numpy().reshape(-1),
            batch["target"][:, 0].cpu().numpy().reshape(-1),
            batch["yaw_start"].cpu().numpy().reshape(-1),
        ):
            trajectory_data.setdefault(str(name), []).append(
                (int(start), float(pred), float(target), float(yaw_start))
            )

    drift_values = []
    for values in trajectory_data.values():
        values.sort(key=lambda item: item[0])
        estimated = values[0][3]
        reference = values[0][3]
        errors = []
        for _, pred, target, _ in values:
            estimated = float(wrap_angle(estimated + pred))
            reference = float(wrap_angle(reference + target))
            errors.append(abs(float(wrap_angle(estimated - reference))))
        drift_values.append(float(np.mean(errors)))

    predictions = np.concatenate(predictions).reshape(-1)
    targets = np.concatenate(targets).reshape(-1)
    return {
        "loss": total_loss / max(1, len(loader)),
        "rotation_mae": absolute / max(1, count),
        "rotation_rmse": float(np.sqrt(squared / max(1, count))),
        "rotation_correlation": float(np.corrcoef(predictions, targets)[0, 1]),
        "validation_yaw_trajectory_drift": float(np.mean(drift_values)),
        "sequences": len(drift_values),
        "predictions": predictions,
        "targets": targets,
    }


def fit_calibration(predictions, targets):
    best = None
    for scale in np.linspace(0.5, 1.5, 101):
        for bias in np.linspace(-0.08, 0.08, 81):
            estimate = wrap_angle(scale * predictions + bias)
            rmse = float(np.sqrt(np.mean(wrap_angle(estimate - targets) ** 2)))
            if best is None or rmse < best["rmse"]:
                best = {"scale": float(scale), "bias": float(bias), "rmse": rmse}
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=("phase", "phase_native", "pair"), default="phase")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--teacher-weight", type=float, default=0.25)
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=WFM_CHECKPOINT)
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Do not load WFM weights; train the complete rotation model from random weights.",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train_data = RotationSequenceDataset(splits["TRAIN_SPLIT"], args.train_stride)
    val_data = RotationSequenceDataset(splits["VAL_SPLIT"], args.val_stride)
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    if args.architecture == "phase_native":
        model = PhaseRotationWFM(native_patch_channels=True)
    elif args.architecture == "phase":
        model = PhaseRotationWFM()
    else:
        model = GeometricRotationWFM()
    if args.random_init:
        print("Using random initialization: no WFM checkpoint tensors are loaded")
    else:
        load_initialization(model, args.init_checkpoint)
    teacher = None if args.no_teacher else load_teacher(device)
    model.to(device)
    trainable = list(model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_drift = float("inf")
    no_improvement = 0
    history = []

    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"trainable={sum(p.numel() for p in trainable)} teacher={teacher is not None}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"geometric rotation {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss, _, _ = rotation_loss(
                    model,
                    teacher,
                    batch,
                    device,
                    0.0 if args.no_teacher else args.teacher_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        validation = evaluate(
            model,
            teacher,
            val_loader,
            device,
            0.0 if args.no_teacher else args.teacher_weight,
            not args.no_teacher,
        )
        scheduler.step(validation["validation_yaw_trajectory_drift"])
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "validation": {
                key: value
                for key, value in validation.items()
                if key not in ("predictions", "targets")
            },
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "architecture": args.architecture,
            "initialization": "random_scratch" if args.random_init else "wfm_checkpoint",
            "validation": record["validation"],
            "input": "Radarize exact RA pair: previous [r1,r3,r5] + current [r5,r3,r1]",
            "horizons": HORIZONS,
            "teacher": str(OFFICIAL_ROTATION) if teacher is not None else None,
            "teacher_weight": 0.0 if args.no_teacher else args.teacher_weight,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        drift = validation["validation_yaw_trajectory_drift"]
        if drift < best_drift:
            best_drift = drift
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best trajectory checkpoint: drift={best_drift:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping on validation yaw trajectory drift")
                break

    best = torch.load(args.output_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    calibrated_validation = evaluate(
        model, None, val_loader, device, 0.0, False
    )
    calibration = fit_calibration(
        calibrated_validation["predictions"], calibrated_validation["targets"]
    )
    (args.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    print("Validation calibration:", json.dumps(calibration))
    print("Best validation drift:", best_drift)


if __name__ == "__main__":
    main()
