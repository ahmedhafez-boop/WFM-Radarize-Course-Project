"""Parameter-efficient LoRA adaptation of the corrected Radarize WFM model.

The official WFM encoder is frozen.  Trainable parameters are:

* Q/V LoRA modules inside the WFM attention blocks;
* a small adapter and prediction head for velocity;
* a small adapter and prediction head for rotation;
* a small spatial adapter and prediction head for mapping.

Training and export use the same dataset/preprocessing implementation as the
corrected full-finetuning run.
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
from tqdm.auto import tqdm

from wfm_radarize_multitask import (
    BASE_CHECKPOINT,
    CONFIG_PATH,
    IMAGE_SIZE,
    MultiTaskRadarizeDataset,
    TARGET_SIZE,
    WFMRadarizeMultiTask,
    load_pretrained_backbone,
    make_loader,
    make_splits,
    move_batch,
    resize_for_wfm,
)


PROJECT = Path(__file__).resolve().parents[1]


class TaskLoRA(nn.Module):
    """A zero-initialized bottleneck residual adapter for one task."""

    def __init__(self, width: int, rank: int):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.activation = nn.GELU()
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.up(self.activation(self.down(features)))


class SpatialTaskLoRA(nn.Module):
    """A zero-initialized bottleneck residual adapter for mapping features."""

    def __init__(self, channels: int, rank: int):
        super().__init__()
        self.down = nn.Conv2d(channels, rank, kernel_size=1, bias=False)
        self.activation = nn.GELU()
        self.up = nn.Conv2d(rank, channels, kernel_size=1, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.up(self.activation(self.down(features)))


class WFMRadarizeLoRA(WFMRadarizeMultiTask):
    """Corrected WFM model with task-specific adapters and WFM LoRA."""

    def __init__(self, lora_rank: int = 8, lora_alpha: float = 16.0, task_rank: int = 32):
        super().__init__()
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.task_rank = int(task_rank)
        self.velocity_task_adapter = TaskLoRA(self.embed_size, task_rank)
        self.rotation_task_adapter = TaskLoRA(self.embed_size * 3, task_rank)
        self.mapping_task_adapter = SpatialTaskLoRA(self.embed_size + 32, task_rank)
        self._lora_attached = False

    def attach_lora(self) -> None:
        if self._lora_attached:
            return
        from lora import create_lora_model

        self.backbone = create_lora_model(
            self.backbone,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
        )
        self._lora_attached = True

    def forward(self, doppler, range_current, range_previous):
        doppler = resize_for_wfm(doppler)
        range_current = resize_for_wfm(range_current)
        range_previous = resize_for_wfm(range_previous)
        batch_size = doppler.shape[0]

        current_reversed = torch.flip(range_current, dims=[1])
        previous_reversed = torch.flip(range_previous, dims=[1])
        images = torch.cat(
            [
                self.doppler_adapter(doppler),
                self.range_adapter(range_current),
                self.range_adapter(range_previous),
                self.range_adapter(current_reversed),
                self.range_adapter(previous_reversed),
            ],
            dim=0,
        )
        cls, patches = self._encode(images)
        doppler_cls = cls[:batch_size]
        current_cls = cls[batch_size : 2 * batch_size]
        previous_cls = cls[2 * batch_size : 3 * batch_size]
        current_reversed_cls = cls[3 * batch_size : 4 * batch_size]
        previous_reversed_cls = cls[4 * batch_size :]

        rotation_features = torch.cat(
            [previous_cls, current_reversed_cls, current_reversed_cls - previous_cls],
            dim=1,
        )
        reverse_rotation_features = torch.cat(
            [current_cls, previous_reversed_cls, previous_reversed_cls - current_cls],
            dim=1,
        )
        mapping_features = F.interpolate(
            patches[batch_size : 2 * batch_size],
            size=TARGET_SIZE,
            mode="bilinear",
            align_corners=False,
        )
        range_skip = F.interpolate(
            range_current,
            size=TARGET_SIZE,
            mode="bilinear",
            align_corners=False,
        )
        mapping_features = torch.cat(
            [mapping_features, self.range_skip(range_skip)], dim=1
        )

        return {
            "flow": self.velocity_head(self.velocity_task_adapter(doppler_cls)),
            "rotation": self.rotation_head(
                self.rotation_task_adapter(rotation_features)
            ),
            "rotation_reverse": self.rotation_head(
                self.rotation_task_adapter(reverse_rotation_features)
            ),
            "mapping": self.mapping_head(
                self.mapping_task_adapter(mapping_features)
            ),
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_trainable_parameters(model: WFMRadarizeLoRA) -> list[nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad = False

    # These are the task-specific radar adapters and prediction heads.
    task_modules = (
        model.doppler_adapter,
        model.range_adapter,
        model.velocity_task_adapter,
        model.velocity_head,
        model.rotation_task_adapter,
        model.rotation_head,
        model.range_skip,
        model.mapping_task_adapter,
        model.mapping_head,
    )
    for module in task_modules:
        for parameter in module.parameters():
            parameter.requires_grad = True

    # Only the low-rank Q/V parameters inside the official WFM attention blocks.
    for name, parameter in model.named_parameters():
        if ".lora_q." in name or ".lora_v." in name:
            parameter.requires_grad = True

    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def load_official_wfm(model: WFMRadarizeLoRA) -> None:
    """Load the official, unadapted WFM checkpoint before adding LoRA."""
    load_pretrained_backbone(model)
    model.attach_lora()


def angular_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Periodic loss for yaw; it does not break at +/- pi."""
    difference = prediction - target
    return (1.0 - torch.cos(difference)).mean()


def rare_class_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Dice loss for class 0, the sparse obstacle/no-depth class.

    The first occupied range bin is determined by class 0, so this class is
    more important to scan quality than a mean Dice dominated by class 1.
    """
    probability = logits.softmax(dim=1)[:, 0]
    target_rare = (target == 0).float()
    intersection = (probability * target_rare).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + target_rare.sum(dim=(1, 2))
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - dice.mean()


def multitask_lora_loss(output, batch, class_weights, flow_weight, rotation_weight, mapping_weight):
    flow = F.smooth_l1_loss(output["flow"], batch["flow"])
    rotation_forward = angular_loss(output["rotation"], batch["rotation"])
    rotation_reverse = angular_loss(output["rotation_reverse"], -batch["rotation"])
    rotation = 0.5 * (rotation_forward + rotation_reverse)

    cross_entropy = F.cross_entropy(
        output["mapping"], batch["depth"], weight=class_weights
    )
    dice = rare_class_dice_loss(output["mapping"], batch["depth"])
    mapping = 0.5 * cross_entropy + dice

    total = flow_weight * flow + rotation_weight * rotation + mapping_weight * mapping
    return total, {
        "flow": float(flow.detach()),
        "rotation": float(rotation.detach()),
        "cross_entropy": float(cross_entropy.detach()),
        "dice": float(dice.detach()),
        "mapping": float(mapping.detach()),
        "total": float(total.detach()),
    }


def evaluate(model, loader, device, class_weights, weights, amp_enabled):
    model.eval()
    totals = {
        "flow": 0.0,
        "rotation": 0.0,
        "cross_entropy": 0.0,
        "dice": 0.0,
        "mapping": 0.0,
        "total": 0.0,
    }
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                _, parts = multitask_lora_loss(
                    model(batch["doppler"], batch["range_current"], batch["range_previous"]),
                    batch,
                    class_weights,
                    *weights,
                )
            for key in totals:
                totals[key] += parts[key]
    return {key: value / max(1, len(loader)) for key, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--rotation-lag", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--task-rank", type=int, default=32)
    parser.add_argument("--lora-lr", type=float, default=3e-4)
    parser.add_argument("--task-lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--flow-weight", type=float, default=5.0)
    parser.add_argument("--rotation-weight", type=float, default=5.0)
    parser.add_argument("--mapping-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT / "wfm_radarize_runs" / "lora_task_full",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT / "wfm_radarize_multitask_cache",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits = make_splits()
    train_data = MultiTaskRadarizeDataset(
        splits["TRAIN_SPLIT"], args.rotation_lag, args.train_stride, args.cache_dir
    )
    val_data = MultiTaskRadarizeDataset(
        splits["VAL_SPLIT"], args.rotation_lag, args.val_stride, args.cache_dir
    )
    train_loader = make_loader(
        train_data, args.batch_size, True, amp_enabled, num_workers=args.num_workers
    )
    val_loader = make_loader(
        val_data, args.batch_size, False, amp_enabled, num_workers=args.num_workers
    )

    model = WFMRadarizeLoRA(
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        task_rank=args.task_rank,
    )
    load_official_wfm(model)
    model.to(device)
    trainable = configure_trainable_parameters(model)
    lora_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and (".lora_q." in name or ".lora_v." in name)
    ]
    lora_ids = {id(parameter) for parameter in lora_parameters}
    task_parameters = [parameter for parameter in trainable if id(parameter) not in lora_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": task_parameters, "lr": args.task_lr},
            {"params": lora_parameters, "lr": args.lora_lr},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # The rare class is approximately 4.5% of training pixels.  A moderate
    # 10:1 weight prevents empty scans without overwhelming the Dice term.
    class_weights = torch.tensor([5.0, 0.5], dtype=torch.float32, device=device)
    loss_weights = (args.flow_weight, args.rotation_weight, args.mapping_weight)
    best_validation = float("inf")
    history = []

    print(
        f"device={device} train_windows={len(train_data)} val_windows={len(val_data)} "
        f"train_sequences={len(splits['TRAIN_SPLIT'])} val_sequences={len(splits['VAL_SPLIT'])} "
        f"test_sequences={len(splits['TEST_SPLIT'])} "
        f"total_params={sum(p.numel() for p in model.parameters())} "
        f"trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad)} "
        f"lora_params={sum(p.numel() for p in lora_parameters)}"
    )

    for epoch in range(args.epochs):
        model.train()
        running = {
            "flow": 0.0,
            "rotation": 0.0,
            "cross_entropy": 0.0,
            "dice": 0.0,
            "mapping": 0.0,
            "total": 0.0,
        }
        progress = tqdm(
            train_loader, desc=f"LoRA epoch {epoch + 1}/{args.epochs}"
        )
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                output = model(
                    batch["doppler"],
                    batch["range_current"],
                    batch["range_previous"],
                )
                loss, parts = multitask_lora_loss(
                    output, batch, class_weights, *loss_weights
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            for key in running:
                running[key] += parts[key]
            progress.set_postfix(loss=f"{parts['total']:.4f}", dice=f"{parts['dice']:.3f}")

        train_metrics = {
            key: value / max(1, len(train_loader)) for key, value in running.items()
        }
        validation = evaluate(
            model, val_loader, device, class_weights, loss_weights, amp_enabled
        )
        record = {"epoch": epoch + 1, "train": train_metrics, "validation": validation}
        history.append(record)
        print(json.dumps(record))

        checkpoint = {
            "model": model.state_dict(),
            "history": history,
            "method": "lora_task_adapters",
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "task_rank": args.task_rank,
            "rotation_lag": args.rotation_lag,
            "input_size": (IMAGE_SIZE, IMAGE_SIZE),
            "target_size": TARGET_SIZE,
            "source_checkpoint": str(BASE_CHECKPOINT.resolve()),
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["total"] < best_validation:
            best_validation = validation["total"]
            torch.save(checkpoint, args.output_dir / "best.pth")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "method": "lora_task_adapters",
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "train_stride": args.train_stride,
                "val_stride": args.val_stride,
                "rotation_lag": args.rotation_lag,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "task_rank": args.task_rank,
                "lora_lr": args.lora_lr,
                "task_lr": args.task_lr,
                "num_workers": args.num_workers,
                "loss_weights": loss_weights,
                "mapping_loss": "0.5 weighted cross entropy + rare-class soft Dice",
                "train_windows": len(train_data),
                "validation_windows": len(val_data),
                "train_sequences": len(splits["TRAIN_SPLIT"]),
                "validation_sequences": len(splits["VAL_SPLIT"]),
                "test_sequences": len(splits["TEST_SPLIT"]),
            },
            indent=2,
        )
    )
    print("saved", args.output_dir / "best.pth")


if __name__ == "__main__":
    main()
