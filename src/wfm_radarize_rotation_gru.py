"""GRU rotation model using Radarize-compatible spatial pairs.

The model predicts four consecutive relative rotations with a resettable GRU.
Each GRU input is an exact Radarize pair:

    previous [r1, r3, r5] + reversed-current [r5, r3, r1]

The WFM produces spatial features from that pair, while an explicit circular
azimuth correlation tells the temporal head how much the radar pattern moved.
The GRU state is used only inside a four-step window; it is reset for every
window, so errors are not carried between unrelated sequences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

from wfm_radarize_rotation_geometric import (
    BASE_LAG,
    CONFIG_PATH,
    DATA_DIR,
    IMAGE_SIZE,
    RANGE_NAMES,
    SUBSAMPLE_FACTOR,
    fit_calibration,
    load_initialization,
    load_splits,
    move_batch,
    normalize_range,
    seed_everything,
    wrap_angle,
)


SEQ_LEN = BASE_LAG
MAX_SHIFT = 8


class GRURotationDataset(Dataset):
    """Consecutive subsampled frame pairs and their relative-yaw labels."""

    def __init__(self, files, stride=8):
        self.files = [Path(path) for path in files]
        self.stride = int(stride)
        self.samples = []
        self._cache_path = None
        self._cache = None
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = len(data["time"]) // SUBSAMPLE_FACTOR
            for start in range(0, max(0, count - SEQ_LEN), self.stride):
                self.samples.append((file_index, start))

    def __len__(self):
        return len(self.samples)

    def _load(self, path):
        if self._cache_path == path:
            return self._cache
        with np.load(path, allow_pickle=False) as data:
            ids = np.arange(0, len(data["time"]), SUBSAMPLE_FACTOR)
            ranges = np.stack(
                [normalize_range(data[name][ids]) for name in RANGE_NAMES], axis=1
            ).astype(np.float32)
            pose = np.asarray(data["pose_gt"][ids], dtype=np.float64)
            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
        self._cache_path = path
        self._cache = {"ranges": ranges, "yaw": yaw}
        return self._cache

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        sequence = self._load(self.files[file_index])
        frames = sequence["ranges"][start : start + SEQ_LEN + 1]
        yaw = sequence["yaw"][start : start + SEQ_LEN + 1]
        target = wrap_angle(np.diff(yaw)).astype(np.float32)
        return {
            "sequence": self.files[file_index].stem,
            "start": torch.tensor(start, dtype=torch.long),
            "previous": torch.from_numpy(frames[:-1]).float(),
            "current": torch.from_numpy(frames[1:]).float(),
            "target": torch.from_numpy(target).float(),
            "target_total": torch.tensor(
                float(wrap_angle(yaw[-1] - yaw[0])), dtype=torch.float32
            ),
        }


class SequenceBatchSampler(Sampler):
    """Keep batches inside a sequence so the cache and temporal labels are clear."""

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


class GRURotationWFM(nn.Module):
    """WFM pair encoder followed by a small temporal GRU."""

    def __init__(self, hidden_size=256):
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
        self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.range_adapter.weight.fill_(1.0 / 6.0)

        azimuth = torch.linspace(-np.pi, np.pi, self.grid)
        azimuth_grid = azimuth[None, :].repeat(self.grid, 1)
        self.azimuth_projection = nn.Linear(2, self.embed_size)
        self.register_buffer(
            "azimuth_position",
            torch.stack([torch.sin(azimuth_grid), torch.cos(azimuth_grid)], dim=-1),
        )
        self.register_buffer(
            "correlation_shifts",
            torch.arange(-MAX_SHIFT, MAX_SHIFT + 1, dtype=torch.float32),
        )

        feature_size = 3 * self.embed_size + (2 * MAX_SHIFT + 1) + 2
        self.gru = nn.GRU(feature_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 2),
        )
        # Start with a zero-angle prediction instead of an arbitrary angle.
        nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([0.0, 1.0]))

    def _encode_pairs(self, previous, current):
        batch, steps = previous.shape[:2]
        previous = previous.reshape(batch * steps, *previous.shape[2:])
        current = current.reshape(batch * steps, *current.shape[2:])
        # This is Radarize's ordered six-channel input.  The flip is over the
        # three radar channels, not over the azimuth pixels.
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

        # The input correlation is circular in azimuth, so the 88-bin radar
        # wrap-around is respected instead of treating the edge as a boundary.
        previous = F.normalize(previous, dim=1)
        current = F.normalize(current, dim=1)
        correlations = []
        for shift in self.correlation_shifts.to(previous.device).long():
            shifted = torch.roll(current, shifts=int(shift), dims=3)
            correlations.append((previous * shifted).mean(dim=(1, 2, 3)))
        correlations = torch.stack(correlations, dim=1)
        weights = torch.softmax(8.0 * correlations, dim=1)
        soft_shift = (weights * self.correlation_shifts.to(previous.device)).sum(
            dim=1, keepdim=True
        ) / MAX_SHIFT
        confidence = (
            correlations - correlations.mean(dim=1, keepdim=True)
        ).max(dim=1, keepdim=True).values
        feature = torch.cat(
            [
                cls,
                patches.mean(dim=(2, 3)),
                patches.std(dim=(2, 3), unbiased=False),
                correlations,
                soft_shift,
                confidence,
            ],
            dim=1,
        )
        return feature.reshape(batch, steps, -1)

    def forward(self, previous, current):
        features = self._encode_pairs(previous, current)
        hidden, _ = self.gru(features)
        vector = F.normalize(self.head(hidden), dim=-1)
        # vector[..., 0] = sin(theta), vector[..., 1] = cos(theta)
        return torch.atan2(vector[..., 0], vector[..., 1])


def angle_loss(prediction, target):
    return (1.0 - torch.cos(prediction - target)).mean()


def run_model(model, batch, device):
    forward = model(batch["previous"], batch["current"])
    reverse = model(
        torch.flip(batch["current"], dims=[1]),
        torch.flip(batch["previous"], dims=[1]),
    )
    reverse_as_forward = -torch.flip(reverse, dims=[1])
    estimate = 0.5 * (forward + reverse_as_forward)
    return forward, reverse, estimate


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    local_errors = []
    total_predictions = []
    total_targets = []
    trajectory_data = {}
    total_loss = 0.0
    batches = 0
    for batch in loader:
        batch = move_batch(batch, device)
        _, _, estimate = run_model(model, batch, device)
        target = batch["target"]
        total = torch.atan2(
            torch.sin(estimate.sum(dim=1)), torch.cos(estimate.sum(dim=1))
        )
        target_total = batch["target_total"]
        total_loss += float(angle_loss(total, target_total))
        batches += 1
        error = torch.atan2(
            torch.sin(estimate - target), torch.cos(estimate - target)
        )
        local_errors.append(error.detach().cpu().numpy().reshape(-1))
        total_predictions.append(total.cpu().numpy())
        total_targets.append(target_total.cpu().numpy())
        for name, start, pred, truth in zip(
            batch["sequence"],
            batch["start"].cpu().numpy(),
            total.cpu().numpy(),
            target_total.cpu().numpy(),
        ):
            trajectory_data.setdefault(str(name), []).append(
                (int(start), float(pred), float(truth))
            )

    drift_values = []
    for values in trajectory_data.values():
        values.sort(key=lambda value: value[0])
        estimated = 0.0
        reference = 0.0
        errors = []
        for _, pred, truth in values:
            estimated = float(wrap_angle(estimated + pred))
            reference = float(wrap_angle(reference + truth))
            errors.append(abs(float(wrap_angle(estimated - reference))))
        drift_values.append(float(np.mean(errors)))
    local = np.concatenate(local_errors)
    predictions = np.concatenate(total_predictions)
    targets = np.concatenate(total_targets)
    return {
        "loss": total_loss / max(1, batches),
        "rotation_mae": float(np.mean(np.abs(local))),
        "rotation_rmse": float(np.sqrt(np.mean(local**2))),
        "rotation_correlation": float(np.corrcoef(predictions, targets)[0, 1]),
        "validation_yaw_trajectory_drift": float(np.mean(drift_values)),
        "predictions": predictions,
        "targets": targets,
        "sequences": len(drift_values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    train_data = GRURotationDataset(splits["TRAIN_SPLIT"], args.train_stride)
    val_data = GRURotationDataset(splits["VAL_SPLIT"], args.val_stride)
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

    model = GRURotationWFM()
    load_initialization(model, args.init_checkpoint)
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
        f"trainable={sum(parameter.numel() for parameter in trainable)}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"GRU rotation {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                forward, reverse, estimate = run_model(model, batch, device)
                target = batch["target"]
                reverse_target = -torch.flip(target, dims=[1])
                step_loss = 0.5 * (
                    angle_loss(forward, target)
                    + angle_loss(reverse, reverse_target)
                )
                accumulated = angle_loss(
                    estimate.sum(dim=1), batch["target_total"]
                )
                loss = 0.5 * step_loss + 0.5 * accumulated
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        validation = evaluate(model, val_loader, device)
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
            "architecture": "gru",
            "initialization": "wfm_checkpoint",
            "validation": record["validation"],
            "input": "Radarize ordered six-channel pair + circular azimuth correlation + GRU",
            "sequence_length": SEQ_LEN,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        drift = validation["validation_yaw_trajectory_drift"]
        if drift < best_drift:
            best_drift = drift
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best GRU checkpoint: drift={best_drift:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping on validation yaw trajectory drift")
                break

    best = torch.load(args.output_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    calibrated = evaluate(model, val_loader, device)
    calibration = fit_calibration(calibrated["predictions"], calibrated["targets"])
    (args.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print("Validation calibration:", json.dumps(calibration))
    print("Best validation drift:", best_drift)


if __name__ == "__main__":
    main()
