"""Rotation-only LoRA fine-tuning for the temporal WFM Radarize model.

The temporal rotation architecture and preprocessing are identical to
``wfm_radarize_rotation_temporal.py``.  Only the adaptation method changes:

* the original WFM weights are frozen;
* Q/V LoRA adapters are trainable in every WFM attention block;
* the radar frame adapter, temporal-role embeddings, and rotation head remain
  trainable because they are task-specific parameters.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_temporal import (
    TemporalPairWFMRotation,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    evaluate,
    load_base,
    load_compatible,
    load_splits,
    move_batch,
    rotation_loss,
)


PROJECT = Path(__file__).resolve().parents[1]


def attach_lora(model: TemporalPairWFMRotation, rank: int, alpha: float) -> None:
    """Wrap each WFM attention Q/V projection with zero-initialized LoRA."""
    import sys

    wavesfm_root = str(PROJECT / "wavesfm")
    if wavesfm_root not in sys.path:
        sys.path.insert(0, wavesfm_root)
    from lora import create_lora_model

    model.backbone = create_lora_model(
        model.backbone,
        lora_rank=int(rank),
        lora_alpha=float(alpha),
    )
    model.lora_rank = int(rank)
    model.lora_alpha = float(alpha)


class TemporalPairWFMRotationLoRA(TemporalPairWFMRotation):
    """Temporal WFM rotation model with frozen-base Q/V LoRA adapters."""

    def __init__(self, lora_rank: int = 16, lora_alpha: float = 32.0):
        super().__init__()
        attach_lora(self, lora_rank, lora_alpha)


def configure_trainable(model: TemporalPairWFMRotationLoRA) -> list[torch.nn.Parameter]:
    """Freeze WFM and train LoRA plus the task-specific temporal modules."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    for module in (model.frame_adapter, model.rotation_head):
        for parameter in module.parameters():
            parameter.requires_grad = True
    model.temporal_role.requires_grad = True

    for name, parameter in model.named_parameters():
        if ".lora_q." in name or ".lora_v." in name:
            parameter.requires_grad = True

    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def checkpoint(model, validation, epoch, trainable_parameters, total_parameters, args):
    return {
        "model": model.state_dict(),
        "method": "temporal_rotation_lora",
        "epoch": int(epoch),
        "validation": validation,
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "trainable_parameters": int(trainable_parameters),
        "total_parameters": int(total_parameters),
        "random_train_lag": bool(args.random_train_lag),
        "turn_weight": float(args.turn_weight),
        "input": "joint previous/current WFM patch tokens with temporal role embeddings",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--turn-weight", type=float, default=4.0)
    parser.add_argument("--random-train-lag", action="store_true")
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    splits = load_splits()
    train_data = RadarizeRotationDataset(
        splits["TRAIN_SPLIT"],
        stride=args.train_stride,
        cache_dir=PROJECT / "wfm_radarize_rotation_cache",
        random_lag=args.random_train_lag,
    )
    val_data = RadarizeRotationDataset(
        splits["VAL_SPLIT"],
        stride=args.val_stride,
        cache_dir=PROJECT / "wfm_radarize_rotation_cache",
        random_lag=False,
    )
    train_loader = DataLoader(
        train_data,
        batch_sampler=SequenceBatchSampler(train_data, args.batch_size, True),
        num_workers=args.num_workers,
        pin_memory=amp_enabled,
    )
    val_loader = DataLoader(
        val_data,
        batch_sampler=SequenceBatchSampler(val_data, args.batch_size, False),
        num_workers=args.num_workers,
        pin_memory=amp_enabled,
    )

    if args.init_checkpoint is None and args.resume_checkpoint is None:
        raise ValueError("Provide --init-checkpoint or --resume-checkpoint")

    # Load the official WFM first, then initialize the temporal model before
    # adding LoRA. A resume checkpoint already contains LoRA wrapper weights.
    model = TemporalPairWFMRotation()
    load_base(model)
    if args.resume_checkpoint is None:
        load_compatible(model, args.init_checkpoint)
    attach_lora(model, args.lora_rank, args.lora_alpha)
    resume_state = None
    if args.resume_checkpoint is not None:
        resume_state = torch.load(
            args.resume_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(resume_state["model"], strict=True)
        print(f"Resumed LoRA model from epoch {resume_state.get('epoch', '?')}")
    model.to(device)

    trainable = configure_trainable(model)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"trainable={trainable_parameters}/{total_parameters} "
        f"lora_rank={args.lora_rank} lora_alpha={args.lora_alpha}"
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate the starting point. When resuming in the same output directory,
    # preserve its existing best checkpoint (usually the zero-LoRA baseline).
    initial_validation = evaluate(model, val_loader, device, amp_enabled)
    existing_best = args.output_dir / "best.pth"
    if resume_state is not None and existing_best.exists():
        saved_best = torch.load(existing_best, map_location="cpu", weights_only=False)
        best = float(saved_best.get("validation", {}).get("rmse", float("inf")))
    else:
        best = float(initial_validation["rmse"])
        total = checkpoint(
            model,
            initial_validation,
            0,
            trainable_parameters,
            total_parameters,
            args,
        )
        torch.save(total, existing_best)
    start_epoch = int(resume_state.get("epoch", 0)) if resume_state is not None else 0
    print({"epoch": start_epoch, "validation": initial_validation, "best": best})

    epochs_without_improvement = 0
    history = []
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(
            train_loader,
            desc=f"rotation_temporal_lora {epoch}/{args.epochs}",
        )
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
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
        latest = checkpoint(
            model,
            validation,
            epoch,
            trainable_parameters,
            total_parameters,
            args,
        )
        torch.save(latest, args.output_dir / "latest.pth")

        if validation["rmse"] < best - args.min_delta:
            best = validation["rmse"]
            epochs_without_improvement = 0
            torch.save(latest, args.output_dir / "best.pth")
            print(f"Saved new best checkpoint: RMSE={best:.6f}")
        else:
            epochs_without_improvement += 1
            print(
                f"No validation improvement for {epochs_without_improvement}/"
                f"{args.patience} epochs"
            )
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation metric stopped improving.")
                break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
