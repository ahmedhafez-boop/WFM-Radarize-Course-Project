"""Train temporal WFM with an explicit two-step accumulated-yaw loss."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import RadarizeRotationDataset, load_splits
from wfm_radarize_rotation_temporal import TemporalPairWFMRotation, configure_trainable, load_compatible, move_batch, evaluate


PROJECT = Path(__file__).resolve().parents[1]
LAG = 4
MAX_HORIZON = 8


class ConsistencyDataset(RadarizeRotationDataset):
    def __init__(self, files, stride, cache_dir, random_lag=False):
        super().__init__(files, stride=stride, cache_dir=cache_dir, random_lag=False)
        self.samples = []
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                count = int(data["time"].shape[0]) // 2
            self.samples.extend(
                (file_index, start)
                for start in range(0, max(0, count - MAX_HORIZON), self.stride)
            )
        self.random_start_lag = bool(random_lag)

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        data = self._load_sequence(self.files[file_index])
        if self.random_start_lag:
            start += int(np.random.randint(0, 2))
        first = data["ranges"][start]
        middle = data["ranges"][start + LAG]
        last = data["ranges"][start + 2 * LAG]
        pair1 = np.concatenate([first, middle[::-1]], axis=0)
        pair2 = np.concatenate([middle, last[::-1]], axis=0)
        pair8 = np.concatenate([first, last[::-1]], axis=0)
        target1 = np.arctan2(np.sin(data["yaw"][start + LAG] - data["yaw"][start]), np.cos(data["yaw"][start + LAG] - data["yaw"][start]))
        target2 = np.arctan2(np.sin(data["yaw"][start + 2 * LAG] - data["yaw"][start + LAG]), np.cos(data["yaw"][start + 2 * LAG] - data["yaw"][start + LAG]))
        target8 = np.arctan2(np.sin(data["yaw"][start + 2 * LAG] - data["yaw"][start]), np.cos(data["yaw"][start + 2 * LAG] - data["yaw"][start]))
        return {
            "pair1": torch.from_numpy(pair1.copy()).float(),
            "pair2": torch.from_numpy(pair2.copy()).float(),
            "pair8": torch.from_numpy(pair8.copy()).float(),
            "target1": torch.tensor([target1], dtype=torch.float32),
            "target2": torch.tensor([target2], dtype=torch.float32),
            "target8": torch.tensor([target8], dtype=torch.float32),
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
        return sum((len(x) + self.batch_size - 1) // self.batch_size for x in self.groups.values())


def wrap_torch(value):
    return torch.atan2(torch.sin(value), torch.cos(value))


def consistency_loss(model, batch, turn_weight=4.0):
    pairs = torch.cat([batch["pair1"], batch["pair2"], batch["pair8"]], dim=0)
    predictions = model(pairs)
    p1, p2, p8 = predictions.chunk(3, dim=0)
    targets = torch.cat([batch["target1"], batch["target2"], batch["target8"]], dim=0)
    estimate = torch.cat([p1, p2, p8], dim=0)
    weights = 1.0 + turn_weight * targets.abs()
    supervised = (weights * (estimate - targets).square()).sum() / weights.sum()
    additive_error = wrap_torch(p1 + p2 - p8)
    consistency = additive_error.square().mean()
    return torch.sqrt(supervised + 0.5 * consistency + 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=32)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = ConsistencyDataset(splits["TRAIN_SPLIT"], args.train_stride, PROJECT / "wfm_radarize_rotation_cache", True)
    val_data = RadarizeRotationDataset(splits["VAL_SPLIT"], args.val_stride, PROJECT / "wfm_radarize_rotation_cache", False)
    train_loader = DataLoader(train_data, batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True), pin_memory=amp_enabled)
    val_loader = DataLoader(val_data, batch_sampler=__import__("wfm_radarize_rotation_only", fromlist=["SequenceBatchSampler"]).SequenceBatchSampler(val_data, args.batch_size, False), pin_memory=amp_enabled)
    model = TemporalPairWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model, args.mode)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    print(f"device={device} mode={args.mode} train_windows={len(train_data)} val_windows={len(val_data)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"consistency {args.mode} {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss = consistency_loss(model, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record)
        print(record)
        checkpoint = {"model": model.state_dict(), "model_type": "temporal", "training": "two_step_accumulated_yaw_consistency", "epoch": epoch, "validation": validation}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if epoch == 1 or validation["rmse"] < min(x["validation"]["rmse"] for x in history[:-1]):
            torch.save(checkpoint, args.output_dir / "best.pth")
        elif epoch >= args.patience:
            print("No validation improvement; stopping consistency screen")
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))


if __name__ == "__main__":
    main()
