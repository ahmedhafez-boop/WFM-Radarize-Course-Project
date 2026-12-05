"""Lag-conditioned temporal WFM rotation screen.

The deployed Radarize pair is four subsampled frames apart, but the temporal
WFM training recipe deliberately samples lags 1..4.  The original model was
never told which lag it received.  This small experiment adds one learned
embedding for the lag and otherwise keeps the same input, backbone, loss, and
forward/reverse antisymmetry.

The model's normal ``forward`` uses lag 4, so a saved checkpoint can be used
by the existing exporter without changing the production input contract.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_only import (
    MAX_LAG,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
    normalize_angle,
)
from wfm_radarize_rotation_temporal import (
    IMAGE_SIZE,
    TemporalPairWFMRotation,
    load_base,
    load_compatible,
    move_batch,
)


PROJECT = Path(__file__).resolve().parents[1]


class LagConditionedDataset(RadarizeRotationDataset):
    """The original dataset plus the sampled lag as a model input."""

    def __getitem__(self, index):
        file_index, start = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path)
        lag = int(np.random.randint(1, MAX_LAG + 1)) if self.random_lag else MAX_LAG
        end = start + lag
        previous = data["ranges"][start]
        current = data["ranges"][end][::-1]
        pair = np.concatenate([previous, current], axis=0).copy()
        target = normalize_angle(data["yaw"][end] - data["yaw"][start])
        return {
            "range_pair": torch.from_numpy(pair).float(),
            "rotation": torch.tensor([target], dtype=torch.float32),
            # lag=1 maps to index 0; lag=4 maps to index 3.
            "lag": torch.tensor(lag, dtype=torch.long),
        }


class LagConditionedTemporalWFMRotation(TemporalPairWFMRotation):
    """Temporal WFM with an explicit keyframe-lag token embedding."""

    def __init__(self):
        super().__init__()
        self.lag_role = nn.Parameter(torch.zeros(MAX_LAG, 1, self.embed_size))
        nn.init.normal_(self.lag_role, std=0.01)

    def _score_with_lag(self, pair, lag):
        previous = pair[:, :3]
        current = torch.flip(pair[:, 3:], dims=[1])
        frames = torch.cat([previous, current], dim=0)
        frames = F.interpolate(
            frames,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        tokens, _ = self.backbone._tokens_from_vision(self.frame_adapter(frames))
        previous_tokens, current_tokens = tokens.chunk(2, dim=0)
        previous_tokens = previous_tokens + self.temporal_role[0]
        current_tokens = current_tokens + self.temporal_role[1]

        # The same lag describes both directions of the pair.  Add it to all
        # patches so attention can use time separation as context.
        lag_index = lag.to(torch.long).clamp(1, MAX_LAG) - 1
        lag_token = self.lag_role[lag_index]
        previous_tokens = previous_tokens + lag_token
        current_tokens = current_tokens + lag_token
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0),
            joint_tokens.size(1),
            dtype=torch.bool,
            device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        return self.rotation_head(encoded[:, 0])

    def forward_with_lag(self, pair, lag):
        reverse = self.reverse_pair(pair)
        both_pair = torch.cat([pair, reverse], dim=0)
        both_lag = torch.cat([lag, lag], dim=0)
        scores = self._score_with_lag(both_pair, both_lag)
        forward, backward = scores.chunk(2, dim=0)
        return (forward - backward) / 2.0

    def forward(self, pair):
        # The exporter calls model(pair), and Radarize always deploys lag 4.
        lag = torch.full(
            (pair.shape[0],), MAX_LAG, dtype=torch.long, device=pair.device
        )
        return self.forward_with_lag(pair, lag)


def rotation_loss(model, batch, turn_weight):
    prediction = model.forward_with_lag(batch["range_pair"], batch["lag"])
    target = batch["rotation"]
    weight = 1.0 + turn_weight * target.abs()
    error = prediction - target
    loss = torch.sqrt((weight * error.square()).sum() / weight.sum() + 1e-8)
    return loss, prediction, target


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    total_loss = absolute = squared = count = 0.0
    predictions, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            loss, estimate, target = rotation_loss(model, batch, turn_weight=0.0)
        error = estimate.float() - target.float()
        total_loss += float(loss)
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
        predictions.append(estimate.float().cpu().numpy().reshape(-1))
        targets.append(target.float().cpu().numpy().reshape(-1))
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return {
        "loss": total_loss / max(1, len(loader)),
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
        "prediction_std": float(predictions.std()),
        "target_std": float(targets.std()),
        "correlation": float(np.corrcoef(predictions, targets)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    splits = load_splits()
    train_data = LagConditionedDataset(
        splits["TRAIN_SPLIT"],
        stride=args.train_stride,
        cache_dir=PROJECT / "wfm_radarize_rotation_cache",
        random_lag=args.random_train_lag,
    )
    val_data = LagConditionedDataset(
        splits["VAL_SPLIT"],
        stride=args.val_stride,
        cache_dir=PROJECT / "wfm_radarize_rotation_cache",
        random_lag=False,
    )
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        pin_memory=amp_enabled,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        pin_memory=amp_enabled,
    )

    model = LagConditionedTemporalWFMRotation()
    load_base(model)
    initial = load_compatible(model, args.init_checkpoint)
    model.to(device)
    trainable = [p for p in model.parameters() if args.mode == "full" or not p.requires_grad]
    if args.mode == "frozen":
        for p in model.parameters():
            p.requires_grad = False
        for module in (model.frame_adapter, model.temporal_role, model.lag_role, model.rotation_head):
            for p in module.parameters():
                p.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]
    else:
        for p in model.parameters():
            p.requires_grad = True
        trainable = list(model.parameters())

    total = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={sum(p.numel() for p in trainable)}/{total}"
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float(initial.get("validation", {}).get("rmse", "inf"))
    if best < float("inf"):
        torch.save(initial, args.output_dir / "best.pth")
    no_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"lag_conditioned {args.mode} {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss, _, _ = rotation_loss(model, batch, args.turn_weight)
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
            "trainable_parameters": sum(p.numel() for p in trainable),
            "total_parameters": total,
            "random_train_lag": args.random_train_lag,
            "turn_weight": args.turn_weight,
            "input": "joint WFM patch tokens + temporal roles + explicit lag role",
            "model_type": "lag_conditioned",
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best - args.min_delta:
            best = validation["rmse"]
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        else:
            no_improvement += 1
            print(f"No validation improvement for {no_improvement}/{args.patience} epochs")
            if no_improvement >= args.patience:
                print("Early stopping")
                break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
