"""Three-frame temporal-attention WFM rotation screen.

The deployed two-frame replacement only sees the first and last range frame.
This controlled variant gives WFM the start, midpoint, and end frames and asks
for the start-to-end yaw.  It uses no Radarize prediction at inference.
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
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "wavesfm"))

from wfm_radarize_rotation_only import (  # noqa: E402
    IMAGE_SIZE,
    MAX_LAG,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
)
from wfm_radarize_rotation_temporal import (  # noqa: E402
    TemporalPairWFMRotation,
    load_compatible,
    move_batch,
)


class ThreeFrameDataset(RadarizeRotationDataset):
    def __getitem__(self, index):
        file_index, start = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path)
        lag = int(np.random.randint(1, MAX_LAG + 1)) if self.random_lag else MAX_LAG
        end = start + lag
        middle = start + max(1, lag // 2)
        frames = np.stack(
            [data["ranges"][start], data["ranges"][middle], data["ranges"][end]],
            axis=0,
        ).astype(np.float32, copy=False)
        target = np.arctan2(
            np.sin(data["yaw"][end] - data["yaw"][start]),
            np.cos(data["yaw"][end] - data["yaw"][start]),
        )
        return {
            "range_sequence": torch.from_numpy(frames).float(),
            "rotation": torch.tensor([target], dtype=torch.float32),
        }


class ThreeFrameWFMRotation(TemporalPairWFMRotation):
    def __init__(self):
        super().__init__()
        old = self.temporal_role.detach().clone()
        self.temporal_role = nn.Parameter(torch.zeros(3, 1, self.embed_size))
        with torch.no_grad():
            self.temporal_role[:2].copy_(old)
            self.temporal_role[2].copy_(old.mean(dim=0))

    def _score(self, sequence):
        batch, frames, channels, _, _ = sequence.shape
        flat = sequence.reshape(batch * frames, channels, sequence.size(-2), sequence.size(-1))
        flat = F.interpolate(flat, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(flat))
        token_count = tokens.size(1)
        tokens = tokens.reshape(batch, frames, token_count, self.embed_size)
        tokens = tokens + self.temporal_role.unsqueeze(0)
        joint = tokens.reshape(batch, frames * token_count, self.embed_size)
        mask = torch.ones(batch, joint.size(1), dtype=torch.bool, device=joint.device)
        encoded, _ = self.backbone.forward_features(joint, mask)
        return self.rotation_head(encoded[:, 0])

    def forward(self, sequence):
        reverse = sequence.flip(1)
        scores = self._score(torch.cat([sequence, reverse], dim=0))
        forward, backward = scores.chunk(2, dim=0)
        return (forward - backward) / 2.0


def evaluate(model, loader, device, amp_enabled):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                pred = model(batch["range_sequence"]).reshape(-1)
            predictions.append(pred.float().cpu().numpy())
            targets.append(batch["rotation"].reshape(-1).float().cpu().numpy())
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    error = prediction - target
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_std": float(prediction.std()),
        "target_std": float(target.std()),
        "correlation": float(np.corrcoef(prediction, target)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument("--train-sequence-limit", type=int, default=0)
    args = parser.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_files = splits["TRAIN_SPLIT"]
    if args.train_sequence_limit > 0:
        train_files = train_files[:args.train_sequence_limit]
    train = ThreeFrameDataset(train_files, args.train_stride,
                              PROJECT / "wfm_radarize_rotation_cache", args.random_train_lag)
    val = ThreeFrameDataset(splits["VAL_SPLIT"], args.val_stride,
                            PROJECT / "wfm_radarize_rotation_cache", False)
    train_loader = DataLoader(train, batch_sampler=SequenceBatchSampler(train, args.batch_size, True), pin_memory=amp_enabled)
    val_loader = DataLoader(val, batch_sampler=SequenceBatchSampler(val, args.batch_size, False), pin_memory=amp_enabled)
    model = ThreeFrameWFMRotation()
    load_compatible(model, args.init_checkpoint)
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad = args.mode == "full"
    if args.mode == "frozen":
        for module in (model.frame_adapter, model.temporal_role, model.rotation_head):
            parameters = [module] if isinstance(module, nn.Parameter) else module.parameters()
            for parameter in parameters:
                parameter.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf"); history = []
    print(f"device={device} mode={args.mode} train_sequences={len(train_files)} train_windows={len(train)} val_windows={len(val)} trainable={sum(p.numel() for p in trainable)} random_train_lag={args.random_train_lag}")
    for epoch in range(1, args.epochs + 1):
        model.train(); running = 0.0
        for batch in tqdm(train_loader, desc=f"three-frame {args.mode} {epoch}/{args.epochs}"):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                pred = model(batch["range_sequence"])
                target = batch["rotation"]
                weight = 1.0 + args.turn_weight * target.abs()
                loss = torch.sqrt((weight * (pred - target).square()).sum() / weight.sum() + 1e-8)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer); scaler.update(); running += float(loss.detach())
        validation = evaluate(model, val_loader, device, amp_enabled)
        record = {"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record); print(json.dumps(record))
        checkpoint = {"model": model.state_dict(), "model_type": "three_frame", "architecture": "three_frame_temporal_attention", "epoch": epoch, "validation": validation, "random_train_lag": args.random_train_lag}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]; torch.save(checkpoint, args.output_dir / "best.pth")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"best validation RMSE={best:.6f}")


if __name__ == "__main__":
    main()
