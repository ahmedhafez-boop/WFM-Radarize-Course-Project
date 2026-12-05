"""Temporal WFM rotation model with an explicit azimuth-correlation cue.

This keeps the best temporal WFM model unchanged and adds a small residual head
fed by differentiable circular correlations between the previous and current
range-azimuth frames.  The residual is initialized to zero, so loading the
strong temporal checkpoint starts from exactly the same predictions.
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

from wfm_radarize_rotation_temporal import (
    PROJECT,
    IMAGE_SIZE,
    TemporalPairWFMRotation,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_base,
    load_compatible,
    load_splits,
    move_batch,
    rotation_loss,
    evaluate,
)


class TemporalCorrelationWFM(TemporalPairWFMRotation):
    """Best temporal WFM model plus an explicit circular azimuth branch."""

    def __init__(self, max_shift: int = 16):
        super().__init__()
        self.max_shift = int(max_shift)
        correlation_size = 3 * (2 * self.max_shift + 1)
        hidden = max(64, self.embed_size // 2)
        self.correlation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size + correlation_size),
            nn.Linear(self.embed_size + correlation_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Start as the already-trained temporal model.  The new branch is a
        # residual whose final layer initially contributes exactly zero.
        nn.init.zeros_(self.correlation_head[-1].weight)
        nn.init.zeros_(self.correlation_head[-1].bias)

    def _azimuth_correlation(self, previous: torch.Tensor, current: torch.Tensor):
        # Normalize each range channel before correlating.  Width is azimuth.
        # FFT computes every circular shift at once; a Python loop here makes
        # this small branch slower than the WFM backbone itself.
        previous = previous - previous.mean(dim=(2, 3), keepdim=True)
        current = current - current.mean(dim=(2, 3), keepdim=True)
        previous = previous / previous.square().mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-5)
        current = current / current.square().mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-5)
        width = previous.size(3)
        spectrum = torch.fft.rfft(previous, dim=3).conj() * torch.fft.rfft(current, dim=3)
        all_shifts = torch.fft.irfft(spectrum, n=width, dim=3).mean(dim=2)
        shifts = torch.arange(
            -self.max_shift,
            self.max_shift + 1,
            device=previous.device,
            dtype=torch.long,
        ) % width
        selected = all_shifts.index_select(2, shifts)
        return selected.transpose(1, 2).reshape(previous.size(0), -1)

    def _score(self, pair):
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
        joint_tokens = torch.cat([previous_tokens, current_tokens], dim=1)
        token_mask = torch.ones(
            joint_tokens.size(0), joint_tokens.size(1),
            dtype=torch.bool, device=joint_tokens.device,
        )
        encoded, _ = self.backbone.forward_features(joint_tokens, token_mask)
        cls = encoded[:, 0]
        base = self.rotation_head(cls)
        corr = self._azimuth_correlation(previous, current)
        residual = self.correlation_head(torch.cat([cls, corr], dim=1))
        return base + residual


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode == "frozen":
        for module in (model.frame_adapter, model.temporal_role, model.rotation_head, model.correlation_head):
            for parameter in module.parameters() if hasattr(module, "parameters") else [module]:
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = load_splits()
    train_data = RadarizeRotationDataset(splits["TRAIN_SPLIT"], args.train_stride, args.cache_dir, args.random_train_lag)
    val_data = RadarizeRotationDataset(splits["VAL_SPLIT"], args.val_stride, args.cache_dir, False)
    train_loader = DataLoader(train_data, batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True), pin_memory=amp_enabled)
    val_loader = DataLoader(val_data, batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False), pin_memory=amp_enabled)
    model = TemporalCorrelationWFM().to(device)
    load_compatible(model, args.init_checkpoint)
    trainable = configure_trainable(model, args.mode)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf"); history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); running = 0.0
        for batch in tqdm(train_loader, desc=f"temporal_corr {args.mode} {epoch}/{args.epochs}"):
            batch = move_batch(batch, device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss, _, _ = rotation_loss(model, batch, args.turn_weight)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); scaler.step(optimizer); scaler.update()
            running += float(loss.detach())
        validation = evaluate(model, val_loader, device, amp_enabled)
        scheduler.step(validation["rmse"])
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": running / max(1, len(train_loader)), "validation": validation}
        history.append(record); print(record)
        checkpoint = {"model": model.state_dict(), "architecture": "temporal_corr", "mode": args.mode, "epoch": epoch, "validation": validation, "max_shift": model.max_shift}
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]; torch.save(checkpoint, args.output_dir / "best.pth"); print(f"Saved new best checkpoint: RMSE={best:.6f}")
        if len(history) - 1 - max((i for i, x in enumerate(history) if x["validation"]["rmse"] == best), default=0) >= args.patience:
            break
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
