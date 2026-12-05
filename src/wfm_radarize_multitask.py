"""Data loading and preprocessing for WFM + Radarize."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.ndimage import zoom
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
WAVESFM_ROOT = PROJECT / "wavesfm"
BASE_CHECKPOINT = WAVESFM_ROOT / "best_wavesfm_model.pth"

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(WAVESFM_ROOT))


RADAR_CHANNELS = (
    "radar_d",
    "radar_de",
    "radar_r_1",
    "radar_r_3",
    "radar_r_5",
    "radar_re_1",
    "radar_re_3",
    "radar_re_5",
)
DOPPLER_CHANNELS = RADAR_CHANNELS[:2]
RANGE_CHANNELS = RADAR_CHANNELS[2:]
IMAGE_SIZE = 224
TARGET_SIZE = (96, 88)


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw_from_quaternion(quaternion):
    return Rotation.from_quat(np.asarray(quaternion)).as_euler("ZYX")[:, 0]


def normalize_and_resize_sequence(array, output_size=TARGET_SIZE):
    """Clean, normalize, and resize radar frames."""

    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.log1p(np.abs(array)).astype(np.float32)
    mean = array.mean(axis=(1, 2), keepdims=True)
    std = array.std(axis=(1, 2), keepdims=True)
    array = np.where(std > 1e-6, (array - mean) / std, array)
    scale = (
        1.0,
        output_size[0] / array.shape[1],
        output_size[1] / array.shape[2],
    )
    return zoom(array, scale, order=1).astype(np.float32, copy=False)


def preprocess_raw_channels(data, frame_ids=None):
    """Return the eight processed radar channels."""

    if frame_ids is None:
        frame_ids = np.arange(len(data["time"]), dtype=np.int64)
    return np.stack(
        [normalize_and_resize_sequence(data[name][frame_ids]) for name in RADAR_CHANNELS],
        axis=1,
    )


def resize_for_wfm(tensor):
    """Resize a radar tensor to the WFM image size."""

    if tuple(tensor.shape[-2:]) == (IMAGE_SIZE, IMAGE_SIZE):
        return tensor
    return F.interpolate(
        tensor, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )


def load_raw_sequence(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in (*RADAR_CHANNELS, "pose_gt", "velo_gt", "depth_map", "time")}


def make_splits():
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    splits = {}
    for name in ("TRAIN_SPLIT", "VAL_SPLIT", "TEST_SPLIT"):
        paths = [DATA_DIR / f"{sequence}.npz" for sequence in config[name]]
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(missing[0])
        splits[name] = paths
    return splits


class MultiTaskRadarizeDataset(Dataset):
    """Sequence windows for velocity, rotation, and mapping."""

    def __init__(self, files, rotation_lag=8, stride=2, cache_dir=None):
        self.files = [Path(path) for path in files]
        self.rotation_lag = int(rotation_lag)
        self.stride = int(stride)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.samples = []
        self._needed_frames = []
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                frame_count = int(data["time"].shape[0])
            ends = list(range(self.rotation_lag, frame_count, self.stride))
            self.samples.extend((file_index, end) for end in ends)
            self._needed_frames.append(sorted({frame for end in ends for frame in (end - self.rotation_lag, end)}))

        self._cache_path = None
        self._cache = None

    def __len__(self):
        return len(self.samples)

    def _cache_file(self, path):
        if self.cache_dir is None:
            return None
        return self.cache_dir / (
            f"multitask_v3_native96_{path.stem}_lag{self.rotation_lag}_stride{self.stride}.npz"
        )

    def _load_sequence(self, path, needed_frames):
        if self._cache_path == path:
            return self._cache

        cache_file = self._cache_file(path)
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as cached:
                frames = np.asarray(cached["frames"])
                frame_ids = np.asarray(cached["frame_ids"])
                pose = np.asarray(cached["pose"])
                velocity = np.asarray(cached["velocity"])
                depth = np.asarray(cached["depth"])
                time = np.asarray(cached["time"])
        else:
            with np.load(path, allow_pickle=False) as data:
                frame_ids = np.asarray(needed_frames, dtype=np.int64)
                frames = preprocess_raw_channels(data, frame_ids)
                pose = np.asarray(data["pose_gt"][frame_ids], dtype=np.float32)
                velocity = np.asarray(data["velo_gt"][frame_ids], dtype=np.float32)
                depth = (np.asarray(data["depth_map"][frame_ids, 0]) > 0).astype(np.int64)
                time = np.asarray(data["time"][frame_ids], dtype=np.float64)

            if cache_file is not None:
                # Use a temporary file so workers do not collide.
                temporary = cache_file.with_name(
                    f"{cache_file.stem}.{os.getpid()}.tmp.npz"
                )
                np.savez_compressed(
                    temporary,
                    frames=frames,
                    frame_ids=frame_ids,
                    pose=pose,
                    velocity=velocity,
                    depth=depth,
                    time=time,
                )
                try:
                    temporary.replace(cache_file)
                except PermissionError:
                    # Another worker finished the cache first.
                    if cache_file.exists():
                        temporary.unlink(missing_ok=True)
                    else:
                        raise

        self._cache = {
            "frames": frames,
            "frame_ids": frame_ids,
            "positions": {int(frame): index for index, frame in enumerate(frame_ids)},
            "pose": pose,
            "velocity": velocity,
            "depth": depth,
            "time": time,
        }
        self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, end = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path, self._needed_frames[file_index])
        current = data["positions"][end]
        previous = data["positions"][end - self.rotation_lag]
        pose_current = data["pose"][current]
        pose_previous = data["pose"][previous]
        yaw_current = yaw_from_quaternion(pose_current[3:7][None])[0]
        yaw_previous = yaw_from_quaternion(pose_previous[3:7][None])[0]
        rotation = wrap_angle(yaw_current - yaw_previous)
        frames = data["frames"]
        return {
            "doppler": torch.from_numpy(frames[current, :2]),
            "range_current": torch.from_numpy(frames[current, 2:]),
            "range_previous": torch.from_numpy(frames[previous, 2:]),
            "flow": torch.from_numpy(data["velocity"][current, :2]),
            "rotation": torch.tensor([rotation], dtype=torch.float32),
            "depth": torch.from_numpy(data["depth"][current]),
            "time": torch.tensor(float(data["time"][current]), dtype=torch.float64),
            "position": torch.from_numpy(pose_current[:3]),
            "sequence": path.stem,
            "frame": torch.tensor(end),
        }


class SequenceBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True):
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.groups = {}
        for index, (file_index, _) in enumerate(dataset.samples):
            self.groups.setdefault(file_index, []).append(index)

    def __iter__(self):
        file_order = list(self.groups)
        rng = np.random.default_rng(42)
        if self.shuffle:
            rng.shuffle(file_order)
        for file_index in file_order:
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


def make_loader(dataset, batch_size, shuffle, pin_memory, num_workers=0):
    loader_args = {
        "dataset": dataset,
        "batch_sampler": SequenceBatchSampler(dataset, batch_size, shuffle),
        "num_workers": int(num_workers),
        "pin_memory": pin_memory,
    }
    if num_workers:
        loader_args.update({"persistent_workers": True, "prefetch_factor": 2})
    return DataLoader(**loader_args)


def initialize_adapter(adapter):
    with torch.no_grad():
        adapter.weight.fill_(1.0 / adapter.in_channels)


class WFMRadarizeMultiTask(nn.Module):
    """Shared WFM backbone with three Radarize task heads."""

    def __init__(self):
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
        self.grid_size = IMAGE_SIZE // 16

        self.doppler_adapter = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        initialize_adapter(self.doppler_adapter)
        initialize_adapter(self.range_adapter)

        self.velocity_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, 2),
        )
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size * 3),
            nn.Linear(self.embed_size * 3, self.embed_size),
            nn.GELU(),
            nn.Linear(self.embed_size, 1),
        )
        self.range_skip = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.mapping_head = nn.Sequential(
            nn.Conv2d(self.embed_size + 32, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 2, kernel_size=1),
        )

    def _encode(self, images):
        tokens, token_mask = self.backbone._tokens_from_vision(images)
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        cls = encoded[:, 0]
        patches = encoded[:, 1:].transpose(1, 2)
        patches = patches.reshape(
            -1, self.embed_size, self.grid_size, self.grid_size
        )
        return cls, patches

    def forward(self, doppler, range_current, range_previous):
        doppler = resize_for_wfm(doppler)
        range_current = resize_for_wfm(range_current)
        range_previous = resize_for_wfm(range_previous)
        batch_size = doppler.shape[0]
        # Use both rotation directions.
        current_reversed = torch.flip(range_current, dims=[1])
        previous_reversed = torch.flip(range_previous, dims=[1])
        images = torch.cat(
            [
                self.doppler_adapter(doppler),
                self.range_adapter(range_current),
                self.range_adapter(range_previous),
                self.range_adapter(current_reversed),
                self.range_adapter(previous_reversed),
            ],
            dim=0,
        )
        cls, patches = self._encode(images)
        doppler_cls = cls[:batch_size]
        current_cls = cls[batch_size : 2 * batch_size]
        previous_cls = cls[2 * batch_size : 3 * batch_size]
        current_reversed_cls = cls[3 * batch_size : 4 * batch_size]
        previous_reversed_cls = cls[4 * batch_size :]
        current_patches = patches[batch_size : 2 * batch_size]

        rotation_features = torch.cat(
            [previous_cls, current_reversed_cls, current_reversed_cls - previous_cls], dim=1
        )
        reverse_rotation_features = torch.cat(
            [current_cls, previous_reversed_cls, previous_reversed_cls - current_cls], dim=1
        )
        mapping_features = F.interpolate(
            current_patches,
            size=TARGET_SIZE,
            mode="bilinear",
            align_corners=False,
        )
        range_skip = F.interpolate(
            range_current,
            size=TARGET_SIZE,
            mode="bilinear",
            align_corners=False,
        )
        mapping_features = torch.cat(
            [mapping_features, self.range_skip(range_skip)], dim=1
        )
        return {
            "flow": self.velocity_head(doppler_cls),
            "rotation": self.rotation_head(rotation_features),
            "rotation_reverse": self.rotation_head(reverse_rotation_features),
            "mapping": self.mapping_head(mapping_features),
        }


def load_pretrained_backbone(model):
    state = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else state
    current = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    model.backbone.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} compatible WFM backbone tensors")


def dice_loss(logits, target):
    probability = logits.softmax(dim=1)
    target_one_hot = F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
    intersection = (probability * target_one_hot).sum(dim=(0, 2, 3))
    denominator = probability.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
    return 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()


def multitask_loss(output, batch, class_weights, flow_weight, rotation_weight, segmentation_weight):
    flow = F.smooth_l1_loss(output["flow"], batch["flow"])
    rotation_forward = F.smooth_l1_loss(output["rotation"], batch["rotation"])
    rotation_reverse = F.smooth_l1_loss(
        output["rotation_reverse"], -batch["rotation"]
    )
    rotation = 0.5 * (rotation_forward + rotation_reverse)
    cross_entropy = F.cross_entropy(
        output["mapping"], batch["depth"], weight=class_weights
    )
    segmentation = 0.5 * cross_entropy + dice_loss(output["mapping"], batch["depth"])
    total = (
        flow_weight * flow
        + rotation_weight * rotation
        + segmentation_weight * segmentation
    )
    return total, {
        "flow": float(flow.detach()),
        "rotation": float(rotation.detach()),
        "segmentation": float(segmentation.detach()),
        "dice": float(dice_loss(output["mapping"], batch["depth"]).detach()),
        "total": float(total.detach()),
    }


def move_batch(batch, device):
    for key, value in list(batch.items()):
        if torch.is_tensor(value):
            batch[key] = value.to(device, non_blocking=True)
    for key in ("doppler", "range_current", "range_previous"):
        batch[key] = resize_for_wfm(batch[key])
    return batch


def evaluate(model, loader, device, class_weights, weights, amp_enabled):
    model.eval()
    totals = {"total": 0.0, "flow": 0.0, "rotation": 0.0, "segmentation": 0.0, "dice": 0.0}
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                output = model(batch["doppler"], batch["range_current"], batch["range_previous"])
                _, parts = multitask_loss(output, batch, class_weights, *weights)
            for key in totals:
                totals[key] += parts[key]
    return {key: value / max(1, len(loader)) for key, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--rotation-lag", type=int, default=8)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--flow-weight", type=float, default=5.0)
    parser.add_argument("--rotation-weight", type=float, default=5.0)
    parser.add_argument("--segmentation-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "wfm_radarize_runs" / "multitask_full")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_multitask_cache")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits = make_splits()
    train_data = MultiTaskRadarizeDataset(
        splits["TRAIN_SPLIT"], args.rotation_lag, args.train_stride, args.cache_dir
    )
    val_data = MultiTaskRadarizeDataset(
        splits["VAL_SPLIT"], args.rotation_lag, args.val_stride, args.cache_dir
    )
    train_loader = make_loader(train_data, args.batch_size, True, amp_enabled)
    val_loader = make_loader(val_data, args.batch_size, False, amp_enabled)

    model = WFMRadarizeMultiTask()
    load_pretrained_backbone(model)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
        print("Resumed", args.resume)
    model.to(device)

    if args.freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False

    backbone_parameters = list(model.backbone.parameters())
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    head_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in backbone_ids
    ]
    trainable_backbone = [parameter for parameter in backbone_parameters if parameter.requires_grad]
    parameter_groups = [{"params": head_parameters, "lr": args.head_lr}]
    if trainable_backbone:
        parameter_groups.append({"params": trainable_backbone, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    class_weights = torch.tensor([5.0, 0.5], dtype=torch.float32, device=device)
    loss_weights = (args.flow_weight, args.rotation_weight, args.segmentation_weight)
    best_validation = float("inf")
    history = []

    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"train_sequences={len(splits['TRAIN_SPLIT'])} val_sequences={len(splits['VAL_SPLIT'])} "
        f"test_sequences={len(splits['TEST_SPLIT'])} total_params={sum(p.numel() for p in model.parameters())} "
        f"trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )

    for epoch in range(args.epochs):
        model.train()
        running = {"total": 0.0, "flow": 0.0, "rotation": 0.0, "segmentation": 0.0, "dice": 0.0}
        progress = tqdm(train_loader, desc=f"multitask epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                output = model(batch["doppler"], batch["range_current"], batch["range_previous"])
                loss, parts = multitask_loss(output, batch, class_weights, *loss_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            for key in running:
                running[key] += parts[key]
            progress.set_postfix(loss=f"{parts['total']:.4f}", dice=f"{parts['dice']:.3f}")

        train_metrics = {key: value / max(1, len(train_loader)) for key, value in running.items()}
        validation = evaluate(model, val_loader, device, class_weights, loss_weights, amp_enabled)
        record = {"epoch": epoch + 1, "train": train_metrics, "validation": validation}
        history.append(record)
        print(json.dumps(record))

        checkpoint = {
            "model": model.state_dict(),
            "history": history,
            "rotation_lag": args.rotation_lag,
            "input_size": (IMAGE_SIZE, IMAGE_SIZE),
            "target_size": TARGET_SIZE,
            "source_checkpoint": str(BASE_CHECKPOINT.resolve()),
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["total"] < best_validation:
            best_validation = validation["total"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "train_stride": args.train_stride,
                "val_stride": args.val_stride,
                "rotation_lag": args.rotation_lag,
                "head_lr": args.head_lr,
                "backbone_lr": args.backbone_lr,
                "loss_weights": loss_weights,
                "train_windows": len(train_data),
                "validation_windows": len(val_data),
                "train_sequences": len(splits["TRAIN_SPLIT"]),
                "validation_sequences": len(splits["VAL_SPLIT"]),
                "test_sequences": len(splits["TEST_SPLIT"]),
            },
            indent=2,
        )
    )
    print("saved", args.output_dir / "best.pth")


if __name__ == "__main__":
    main()
