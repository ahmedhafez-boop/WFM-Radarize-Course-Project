"""LoRA adaptation of the current WFM Radarize rotation model.

The base WFM representation is initialized from the matched supervised WFM
checkpoint and then frozen.  Only attention Q/V LoRA adapters plus the
radar-specific interface and rotation head are trained.  At the end, the LoRA
weights are merged into the ordinary QKV layers so the existing exporter can
use the result without any LoRA code.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_rotation_geometric import (
    PhaseRotationWFM,
    RotationSequenceDataset,
    SequenceBatchSampler,
    evaluate,
    fit_calibration,
    load_initialization,
    load_splits,
    move_batch,
    rotation_loss,
    seed_everything,
)
from wavesfm.lora import create_lora_model


def configure_lora(model, rank: int, alpha: float):
    """Freeze WFM and enable LoRA plus the task-specific layers."""
    model.backbone = create_lora_model(
        model.backbone, lora_rank=int(rank), lora_alpha=float(alpha)
    )
    for parameter in model.parameters():
        parameter.requires_grad = False

    # These layers translate Radarize's six channels into the WFM interface
    # and convert the representation into a rotation estimate.
    for module in (model.range_adapter, model.azimuth_projection, model.rotation_head):
        for parameter in module.parameters():
            parameter.requires_grad = True

    # LoRA modifies only query and value projections in each transformer block.
    for block in model.backbone.blocks:
        for name in ("lora_q", "lora_v"):
            for parameter in getattr(block.attn.qkv, name).parameters():
                parameter.requires_grad = True

    return [p for p in model.parameters() if p.requires_grad]


def merge_lora(model):
    """Merge Q/V LoRA matrices and restore ordinary Linear QKV modules."""
    for block in model.backbone.blocks:
        wrapper = block.attn.qkv
        base = wrapper.qkv
        dim = wrapper.dim
        scale = float(wrapper.lora_q.alpha) / math.sqrt(wrapper.lora_q.rank)
        delta_q = scale * (wrapper.lora_q.A @ wrapper.lora_q.B).T
        delta_v = scale * (wrapper.lora_v.A @ wrapper.lora_v.B).T
        with torch.no_grad():
            base.weight[:dim].add_(delta_q.to(base.weight))
            base.weight[-dim:].add_(delta_v.to(base.weight))
        block.attn.qkv = base
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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

    model = PhaseRotationWFM()
    load_initialization(model, args.init_checkpoint)
    trainable = configure_lora(model, args.lora_rank, args.lora_alpha)
    model.to(device)
    teacher = None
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
        f"trainable={sum(p.numel() for p in trainable)} "
        f"total={sum(p.numel() for p in model.parameters())} "
        f"lora_rank={args.lora_rank} teacher=False"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"LoRA rotation {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss, _, _ = rotation_loss(model, teacher, batch, device, 0.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        validation = evaluate(model, teacher, val_loader, device, 0.0, False)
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
            "architecture": "phase",
            "method": "lora",
            "initialization": "wfm_supervised_checkpoint",
            "validation": record["validation"],
            "teacher": None,
            "teacher_weight": 0.0,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        drift = validation["validation_yaw_trajectory_drift"]
        if drift < best_drift:
            best_drift = drift
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best LoRA checkpoint: drift={best_drift:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping on validation yaw trajectory drift")
                break

    best = torch.load(args.output_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    calibrated = evaluate(model, None, val_loader, device, 0.0, False)
    calibration = fit_calibration(calibrated["predictions"], calibrated["targets"])
    (args.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))

    merged = merge_lora(model)
    merged_checkpoint = {
        "model": merged.state_dict(),
        "epoch": best["epoch"],
        "architecture": "phase",
        "method": "lora_merged",
        "initialization": "wfm_supervised_checkpoint",
        "validation": best["validation"],
        "teacher": None,
        "teacher_weight": 0.0,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
    }
    torch.save(merged_checkpoint, args.output_dir / "best_merged.pth")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    print("Validation calibration:", json.dumps(calibration))
    print("Best validation drift:", best_drift)
    print("Merged checkpoint:", args.output_dir / "best_merged.pth")


if __name__ == "__main__":
    main()
