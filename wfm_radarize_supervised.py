"""Supervised controls requested for the two weak Radarize replacements.

This script compares two initializations for one task at a time:

* ``full``: load the official WFM checkpoint, then train every parameter;
* ``scratch``: keep the same radar-aware architecture, but start every
  transformer and task parameter from random initialization.

These are supervised task experiments, not WFM pre-training.  The labels are
Radarize's velocity/pose/depth labels, and the validation split is never used
for gradient updates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from wfm_radarize_complete import (
    PROJECT,
    RadarAwareWFM,
    load_wfm_backbone,
    make_loader,
    move_batch,
    seed_everything,
)


def dice_loss(logits, target):
    probability = logits.softmax(dim=1)
    one_hot = F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
    intersection = (probability * one_hot).sum(dim=(0, 2, 3))
    denominator = probability.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    return 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()


def rotation_loss(output, target):
    forward_error = torch.atan2(
        torch.sin(output["rotation"] - target),
        torch.cos(output["rotation"] - target),
    )
    reverse_error = torch.atan2(
        torch.sin(output["rotation_reverse"] + target),
        torch.cos(output["rotation_reverse"] + target),
    )
    loss = 0.5 * (
        F.smooth_l1_loss(forward_error, torch.zeros_like(forward_error))
        + F.smooth_l1_loss(reverse_error, torch.zeros_like(reverse_error))
    )
    return loss, forward_error


def mapping_loss(output, target, class_weights):
    cross_entropy = F.cross_entropy(
        output["mapping"], target, weight=class_weights
    )
    return 0.5 * cross_entropy + dice_loss(output["mapping"], target)


@torch.inference_mode()
def validate(model, loader, device, task, class_weights, max_batches=None):
    model.eval()
    total_loss = 0.0
    absolute = 0.0
    squared = 0.0
    count = 0
    values, targets = [], []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            output = model(
                batch["doppler"],
                batch["range_current"],
                batch["range_previous"],
            )
            if task == "rotation":
                loss, error = rotation_loss(output, batch["rotation"])
                prediction = output["rotation"].float()
                target = batch["rotation"].float()
            else:
                loss = mapping_loss(output, batch["depth"], class_weights)
                prediction = output["mapping"].argmax(dim=1)
                target = batch["depth"]
                error = (prediction != target).float()

        total_loss += float(loss)
        if task == "rotation":
            absolute += float(error.float().abs().sum())
            squared += float(error.float().square().sum())
            count += error.numel()
            values.append(prediction.cpu().numpy().reshape(-1))
            targets.append(target.cpu().numpy().reshape(-1))
        else:
            # For mapping, report the foreground Dice in addition to loss.
            pred_fg = prediction == 1
            true_fg = target == 1
            intersection = float((pred_fg & true_fg).sum())
            denominator = float(pred_fg.sum() + true_fg.sum())
            absolute += 2.0 * intersection
            squared += denominator
            count += 1

    batches = max(1, min(len(loader), max_batches or len(loader)))
    result = {"loss": total_loss / batches, "batches": batches}
    if task == "rotation":
        values = np.concatenate(values)
        targets = np.concatenate(targets)
        result.update(
            {
                "rotation_mae": absolute / max(1, count),
                "rotation_rmse": float(np.sqrt(squared / max(1, count))),
                "rotation_correlation": float(np.corrcoef(values, targets)[0, 1]),
            }
        )
    else:
        result["foreground_dice"] = absolute / max(1e-8, squared)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("rotation", "mapping"), required=True)
    parser.add_argument("--initialization", choices=("scratch", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT / "wfm_radarize_complete_cache",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = __import__("wfm_radarize_multitask").make_splits()
    train_loader = make_loader(
        splits["TRAIN_SPLIT"],
        args.train_stride,
        args.batch_size,
        args.cache_dir,
        True,
    )
    val_loader = make_loader(
        splits["VAL_SPLIT"],
        args.val_stride,
        args.batch_size,
        args.cache_dir,
        False,
    )

    model = RadarAwareWFM()
    if args.initialization == "full":
        load_wfm_backbone(model)
    # For scratch, no official WFM tensor is loaded.  Every parameter remains
    # trainable, including vis_patch_embed.proj (the input embedding).
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.to(device)
    parameters = list(model.parameters())
    print(
        f"device={device} task={args.task} initialization={args.initialization} "
        f"train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)} "
        f"trainable={sum(p.numel() for p in parameters)}/{sum(p.numel() for p in parameters)}"
    )

    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    class_weights = torch.tensor([5.0, 0.5], device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    no_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(
            train_loader,
            desc=f"supervised {args.task} {args.initialization} {epoch}/{args.epochs}",
        )
        for batch_index, batch in enumerate(progress):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(
                    batch["doppler"],
                    batch["range_current"],
                    batch["range_previous"],
                )
                if args.task == "rotation":
                    loss, _ = rotation_loss(output, batch["rotation"])
                else:
                    loss = mapping_loss(output, batch["depth"], class_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        batches = max(1, min(len(train_loader), args.max_train_batches or len(train_loader)))
        validation = validate(
            model,
            val_loader,
            device,
            args.task,
            class_weights,
            args.max_val_batches,
        )
        scheduler.step(validation["loss"])
        record = {
            "epoch": epoch,
            "task": args.task,
            "initialization": args.initialization,
            "train_loss": running / batches,
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "task": args.task,
            "initialization": args.initialization,
            "epoch": epoch,
            "validation": validation,
            "rotation_lag": 8,
            "input_size": 224,
            "target_size": (96, 88),
            "all_parameters_trainable": True,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["loss"] < best:
            best = validation["loss"]
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best checkpoint: {best:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping")
                break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    print(f"Best validation loss: {best:.6f}")


if __name__ == "__main__":
    main()
