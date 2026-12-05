"""Train a WFM velocity estimator while keeping Radarize's other blocks intact.

The model receives only Radarize's two Doppler channels and predicts the same
body-frame ``(v_x, v_y)`` target used by Radarize's ResNet flow model.  It does
not predict rotation or scans.

Two controlled modes are supported:

``frozen``
    Load the official WFM checkpoint, freeze its transformer, and train only
    the two-channel Doppler adapter and velocity head.

``full``
    Load the same official WFM checkpoint and fine-tune the complete WFM
    transformer, Doppler adapter, and velocity head.
"""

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
NATIVE_SIZE = (96, 88)

sys.path.insert(0, str(WAVESFM_ROOT))


def load_splits() -> dict[str, list[Path]]:
    config = yaml.safe_load(CONFIG_PATH.read_text())["DATASET"]
    splits = {}
    for name in ("TRAIN_SPLIT", "VAL_SPLIT", "TEST_SPLIT"):
        paths = [DATA_DIR / f"{sequence}.npz" for sequence in config[name]]
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(missing[0])
        splits[name] = paths
    return splits


def normalize_doppler(array: np.ndarray, preprocess: str = "wfm") -> np.ndarray:
    """Use the established WFM preprocessing for the two Doppler maps."""

    array = np.asarray(array)
    if array.ndim == 4:
        array = array[:, 0]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    if preprocess == "raw":
        return array.astype(np.float32, copy=False)
    array = np.log1p(np.abs(array)).astype(np.float32)
    mean = array.mean(axis=(1, 2), keepdims=True)
    std = array.std(axis=(1, 2), keepdims=True)
    array = np.where(std > 1e-6, (array - mean) / std, array)
    scale = (1.0, NATIVE_SIZE[0] / array.shape[1], NATIVE_SIZE[1] / array.shape[2])
    return zoom(array, scale, order=1).astype(np.float32, copy=False)


class RadarizeVelocityDataset(Dataset):
    def __init__(self, files, stride=1, cache_dir=None, augment=False, preprocess="wfm"):
        self.files = [Path(path) for path in files]
        self.stride = int(stride)
        self.augment = bool(augment)
        self.preprocess = str(preprocess)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self._cache_path = None
        self._cache = None
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = int(data["time"].shape[0])
            self.samples.extend((file_index, frame) for frame in range(0, count, self.stride))

    def __len__(self):
        return len(self.samples)

    def _cache_file(self, path: Path) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"velocity_only_{self.preprocess}_v1_{path.stem}.npz"

    def _load_sequence(self, path: Path):
        if self._cache_path == path:
            return self._cache

        cache_file = self._cache_file(path)
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                doppler = np.asarray(data["doppler"])
                flow = np.asarray(data["flow"])
                time = np.asarray(data["time"])
        else:
            with np.load(path, allow_pickle=False) as data:
                doppler = np.stack(
                    [normalize_doppler(data["radar_d"], self.preprocess), normalize_doppler(data["radar_de"], self.preprocess)],
                    axis=1,
                )
                flow = np.asarray(data["velo_gt"][:, :2], dtype=np.float32)
                time = np.asarray(data["time"], dtype=np.float64)
            if cache_file is not None:
                temporary = cache_file.with_name(
                    f"{cache_file.stem}.{os.getpid()}.tmp.npz"
                )
                np.savez_compressed(temporary, doppler=doppler, flow=flow, time=time)
                try:
                    temporary.replace(cache_file)
                except PermissionError:
                    if cache_file.exists():
                        temporary.unlink(missing_ok=True)
                    else:
                        raise

        self._cache = {"doppler": doppler, "flow": flow, "time": time}
        self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, frame = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path)
        doppler = torch.from_numpy(data["doppler"][frame]).float()
        flow = torch.from_numpy(data["flow"][frame]).float()
        if self.augment and torch.rand(()) < 0.5:
            # Match Radarize's official FlipFlow augmentation.
            doppler = torch.flip(doppler, dims=[-2])
            flow = -flow
        return {
            "doppler": doppler,
            "flow": flow,
            "time": torch.tensor(float(data["time"][frame]), dtype=torch.float64),
            "sequence": path.stem,
            "frame": torch.tensor(frame, dtype=torch.long),
        }


class SequenceBatchSampler(Sampler):
    """Keep consecutive batches inside one sequence.

    The compressed NPZ cache is sequence-sized.  Grouping samples prevents a
    random batch from repeatedly opening and decompressing different files.
    """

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


class WFMVelocity(nn.Module):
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
        self.doppler_adapter = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.doppler_adapter.weight.fill_(0.5)
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, 2),
        )

    def _encode(self, images):
        tokens, token_mask = self.backbone._tokens_from_vision(images)
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        return encoded[:, 0]

    def forward(self, doppler):
        doppler = F.interpolate(
            doppler, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        features = self._encode(self.doppler_adapter(doppler))
        return self.velocity_head(features)


def load_base(model: WFMVelocity) -> None:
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


def configure_trainable(model: WFMVelocity, mode: str) -> list[nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode == "frozen":
        for module in (model.doppler_adapter, model.velocity_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def flow_loss(prediction, target):
    # This matches Radarize's sqrt(MSE) training objective.
    return torch.sqrt(F.mse_loss(prediction, target) + 1e-8)


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    absolute = squared = count = loss_total = 0.0
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            prediction = model(batch["doppler"])
            loss = flow_loss(prediction, batch["flow"])
        error = prediction.float() - batch["flow"].float()
        absolute += float(error.abs().sum())
        squared += float((error * error).sum())
        count += error.numel()
        loss_total += float(loss)
    return {
        "loss": loss_total / max(1, len(loader)),
        "mae": absolute / max(1, count),
        "rmse": (squared / max(1, count)) ** 0.5,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("frozen", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--val-stride", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_flow_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preprocess", choices=("wfm", "raw"), default="wfm")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = RadarizeVelocityDataset(
        splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir, augment=True, preprocess=args.preprocess
    )
    val_data = RadarizeVelocityDataset(
        splits["VAL_SPLIT"], args.val_stride, args.cache_dir, augment=False, preprocess=args.preprocess
    )
    loader_options = {
        "num_workers": args.num_workers,
        "pin_memory": amp_enabled,
    }
    if args.num_workers > 0:
        loader_options.update({"persistent_workers": True, "prefetch_factor": 2})
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, shuffle=True),
        **loader_options,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, shuffle=False),
        **loader_options,
    )

    model = WFMVelocity()
    load_base(model)
    trainable = configure_trainable(model, args.mode)
    model.to(device)
    trainable_count = sum(parameter.numel() for parameter in trainable)
    total_count = sum(parameter.numel() for parameter in model.parameters())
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
        progress = tqdm(train_loader, desc=f"{args.mode} epoch {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(batch["doppler"])
                loss = flow_loss(prediction, batch["flow"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss):.4f}")

        train_loss = running / max(1, len(train_loader))
        validation = evaluate(model, val_loader, device, amp_enabled)
        scheduler.step(validation["rmse"])
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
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
            "preprocessing": "log1p_abs_per_frame_standardize_resize_96x88_then_224",
            "target": "Radarize velo_gt[:, :2] body velocity",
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
