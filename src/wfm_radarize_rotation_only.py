"""Rotation dataset and fixed-lag pairs for Radarize."""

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
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
CONFIG_PATH = Path(
    os.environ.get(
        "RADARIZE_CONFIG",
        str(PROJECT / "radarize_ae" / "configs" / "main_0.yaml"),
    )
)
WAVESFM_ROOT = PROJECT / "wavesfm"
BASE_CHECKPOINT = WAVESFM_ROOT / "best_wavesfm_model.pth"
IMAGE_SIZE = 224
SUBSAMPLE_FACTOR = 2
MAX_LAG = 4
NATIVE_SIZE = (96, 88)
# Fixed statistics from the training split.
GLOBAL_LOG_MEAN = 0.3901221704216119
GLOBAL_LOG_STD = 0.08124576795499061

sys.path.insert(0, str(WAVESFM_ROOT))


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def normalize_range(array):
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.log1p(np.abs(array)).astype(np.float32)
    mean = array.mean(axis=(1, 2), keepdims=True)
    std = array.std(axis=(1, 2), keepdims=True)
    return np.where(std > 1e-6, (array - mean) / std, array).astype(np.float32)


def normalize_range_global(array):
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.log1p(np.abs(array)).astype(np.float32)
    return ((array - GLOBAL_LOG_MEAN) / GLOBAL_LOG_STD).astype(np.float32)


def load_splits():
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    splits = {}
    for name in ("TRAIN_SPLIT", "VAL_SPLIT", "TEST_SPLIT"):
        paths = [DATA_DIR / f"{sequence}.npz" for sequence in config[name]]
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(missing[0])
        splits[name] = paths
    return splits


class RadarizeRotationDataset(Dataset):
    def __init__(self, files, stride=1, cache_dir=None, random_lag=False,
                 range_mode="normalized", include_re=False, fixed_lag=None,
                 horizon_steps=1):
        self.files = [Path(path) for path in files]
        self.stride = int(stride)
        self.random_lag = bool(random_lag)
        self.fixed_lag = None if fixed_lag is None else int(fixed_lag)
        if self.fixed_lag is not None and self.fixed_lag < 1:
            raise ValueError("fixed_lag must be at least 1")
        self.horizon_steps = max(1, int(horizon_steps))
        if self.random_lag and self.horizon_steps > 1:
            raise ValueError("random_lag cannot be combined with multi-horizon supervision")
        if range_mode not in ("normalized", "global", "raw"):
            raise ValueError(f"Unknown range_mode: {range_mode}")
        self.range_mode = range_mode
        self.include_re = bool(include_re)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self._cache_path = None
        self._cache = None
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = int(data["time"].shape[0]) // SUBSAMPLE_FACTOR
            # Reserve frames for accumulated-yaw targets.
            lag = self.fixed_lag if self.fixed_lag is not None else MAX_LAG
            required_span = lag * self.horizon_steps
            self.samples.extend(
                (file_index, start)
                for start in range(0, max(0, count - required_span), self.stride)
            )

    def __len__(self):
        return len(self.samples)

    def _cache_file(self, path):
        if self.cache_dir is None:
            return None
        re_tag = "_re" if self.include_re else ""
        return self.cache_dir / f"rotation_only_v1_{self.range_mode}{re_tag}_{path.stem}.npz"

    def _load_sequence(self, path):
        if self._cache_path == path:
            return self._cache
        cache_file = self._cache_file(path)
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                # Keep cached arrays in float32.
                ranges = np.asarray(data["ranges"], dtype=np.float32)
                yaw = np.asarray(data["yaw"], dtype=np.float32)
        else:
            with np.load(path, allow_pickle=False) as data:
                indices = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
                if self.range_mode == "raw":
                    make_range = lambda prefix: np.stack(
                        [
                            data[f"radar_{prefix}_1"][indices, 0],
                            data[f"radar_{prefix}_3"][indices, 0],
                            data[f"radar_{prefix}_5"][indices, 0],
                        ],
                        axis=1,
                    )
                elif self.range_mode == "global":
                    make_range = lambda prefix: np.stack(
                        [
                            normalize_range_global(data[f"radar_{prefix}_1"][indices]),
                            normalize_range_global(data[f"radar_{prefix}_3"][indices]),
                            normalize_range_global(data[f"radar_{prefix}_5"][indices]),
                        ],
                        axis=1,
                    )
                else:
                    make_range = lambda prefix: np.stack(
                        [
                            normalize_range(data[f"radar_{prefix}_1"][indices]),
                            normalize_range(data[f"radar_{prefix}_3"][indices]),
                            normalize_range(data[f"radar_{prefix}_5"][indices]),
                        ],
                        axis=1,
                    )
                ranges = make_range("r")
                if self.include_re:
                    ranges = np.concatenate([ranges, make_range("re")], axis=1)
                ranges = ranges.astype(np.float32, copy=False)
                pose = np.asarray(data["pose_gt"][indices], dtype=np.float64)
                yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
            if cache_file is not None:
                temporary = cache_file.with_name(
                    f"{cache_file.stem}.{os.getpid()}.tmp.npz"
                )
                np.savez_compressed(temporary, ranges=ranges, yaw=yaw)
                try:
                    temporary.replace(cache_file)
                except PermissionError:
                    if cache_file.exists():
                        temporary.unlink(missing_ok=True)
                    else:
                        raise
        self._cache = {
            "ranges": np.asarray(ranges, dtype=np.float32),
            "yaw": np.asarray(yaw, dtype=np.float32),
        }
        self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path)
        lag = (
            int(np.random.randint(1, MAX_LAG + 1))
            if self.random_lag
            else (self.fixed_lag if self.fixed_lag is not None else MAX_LAG)
        )

        pairs = []
        step_targets = []
        accumulated_targets = []
        for step in range(self.horizon_steps):
            previous_index = start + step * lag
            current_index = previous_index + lag
            previous = data["ranges"][previous_index]
            current = data["ranges"][current_index]
            # Radarize reverses the current channels in the pair.
            if self.include_re:
                current = current[[2, 1, 0, 5, 4, 3]]
            else:
                current = current[::-1]
            pairs.append(np.concatenate([previous, current], axis=0).copy())
            step_targets.append(
                normalize_angle(data["yaw"][current_index] - data["yaw"][previous_index])
            )
            accumulated_targets.append(
                normalize_angle(data["yaw"][current_index] - data["yaw"][start])
            )

        result = {
            # Keep the old keys for compatibility.
            "range_pair": torch.from_numpy(pairs[0]).float(),
            "rotation": torch.tensor([step_targets[0]], dtype=torch.float32),
        }
        if self.horizon_steps > 1:
            result.update(
                {
                    "range_pairs": torch.from_numpy(np.stack(pairs)).float(),
                    "rotation_steps": torch.tensor(step_targets, dtype=torch.float32).unsqueeze(-1),
                    "rotation_accumulated": torch.tensor(
                        accumulated_targets, dtype=torch.float32
                    ).unsqueeze(-1),
                }
            )
        return result


class SequenceBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle):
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


class WFMRotation(nn.Module):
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
        self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.range_adapter.weight.fill_(1.0 / 6.0)
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, 1),
        )

    def _encode(self, images):
        tokens, token_mask = self.backbone._tokens_from_vision(images)
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        return encoded[:, 0]

    def forward(self, range_pair):
        range_pair = F.interpolate(
            range_pair, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        features = self._encode(self.range_adapter(range_pair))
        return self.rotation_head(features)


def load_base(model):
    state = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else state
    current = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    model.backbone.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} official WFM tensors from {BASE_CHECKPOINT}")


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode == "frozen":
        for module in (model.range_adapter, model.rotation_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def rotation_loss(model, batch):
    x = batch["range_pair"]
    y = batch["rotation"]
    # Evaluate both directions in one batch.
    both = torch.cat([x, torch.flip(x, dims=[1])], dim=0)
    forward, reverse = model(both).chunk(2, dim=0)
    loss = torch.sqrt(
        (F.mse_loss(forward, y) + F.mse_loss(reverse, -y)) / 2.0 + 1e-8
    )
    estimate = (forward - reverse) / 2.0
    return loss, estimate, y


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    total_loss = absolute = squared = count = 0.0
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            loss, estimate, target = rotation_loss(model, batch)
        error = estimate.float() - target.float()
        total_loss += float(loss)
        absolute += float(error.abs().sum())
        squared += float((error * error).sum())
        count += error.numel()
    return {
        "loss": total_loss / max(1, len(loader)),
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("frozen", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--val-stride", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = RadarizeRotationDataset(
        splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir, random_lag=True
    )
    val_data = RadarizeRotationDataset(
        splits["VAL_SPLIT"], args.val_stride, args.cache_dir, random_lag=False
    )
    loader_options = {"num_workers": args.num_workers, "pin_memory": amp_enabled}
    if args.num_workers > 0:
        loader_options.update({"persistent_workers": True, "prefetch_factor": 2})
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        **loader_options,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        **loader_options,
    )

    model = WFMRotation()
    load_base(model)
    trainable = configure_trainable(model, args.mode)
    model.to(device)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in trainable)
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={trainable_count}/{total_count}"
    )
    lr = args.lr if args.lr is not None else (1e-3 if args.mode == "frozen" else 1e-4)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"rotation {args.mode} {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss, _, _ = rotation_loss(model, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        validation = evaluate(model, val_loader, device, amp_enabled)
        scheduler.step(validation["rmse"])
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": running / max(1, len(train_loader)),
            "validation": validation,
        }
        history.append(record)
        print(record)
        checkpoint = {
            "model": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "validation": validation,
            "trainable_parameters": trainable_count,
            "total_parameters": total_count,
            "subsample_factor": SUBSAMPLE_FACTOR,
            "max_lag": MAX_LAG,
            "input": "range pair: previous [r1,r3,r5] + current [r5,r3,r1]",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
