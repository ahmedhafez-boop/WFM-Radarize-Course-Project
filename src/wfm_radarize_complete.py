"""Complete WFM replacement model and training helpers."""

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
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[1]
WAVESFM = PROJECT / "wavesfm"
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(WAVESFM))

from wfm_radarize_multitask import (  # noqa: E402
    BASE_CHECKPOINT,
    DATA_DIR,
    IMAGE_SIZE,
    TARGET_SIZE,
    MultiTaskRadarizeDataset,
    SequenceBatchSampler,
    make_splits,
    move_batch,
    resize_for_wfm,
    wrap_angle,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_wfm_backbone(model: nn.Module) -> None:
    """Load matching tensors from the WFM checkpoint."""
    import models_vit

    state = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else state
    current = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    model.backbone.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} official WFM tensors")


def attach_lora(model: nn.Module, rank: int, alpha: float) -> None:
    """Add LoRA modules to WFM attention."""
    from lora import create_lora_model

    model.backbone = create_lora_model(
        model.backbone, lora_rank=int(rank), lora_alpha=float(alpha)
    )
    model.lora_rank = int(rank)
    model.lora_alpha = float(alpha)


class RadarAwareWFM(nn.Module):
    """WFM backbone with Radarize task heads."""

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
        self.grid = IMAGE_SIZE // 16

        # Separate adapters for Doppler and range inputs.
        self.doppler_adapter = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.range_adapter = nn.Conv2d(6, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.doppler_adapter.weight.fill_(1.0 / 2.0)
            self.range_adapter.weight.fill_(1.0 / 6.0)

        self.velocity_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, 2),
        )

        # Rotation uses temporal features and azimuth correlation.
        self.max_shift = 6
        correlation_size = 2 * self.max_shift + 1
        rotation_input = self.embed_size * 3 + correlation_size
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(rotation_input),
            nn.Linear(rotation_input, self.embed_size // 2),
            nn.GELU(),
            nn.Linear(self.embed_size // 2, 1),
        )

        self.range_skip = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.mapping_head = nn.Sequential(
            nn.Conv2d(self.embed_size + 32, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 2, kernel_size=1),
        )

    def _encode(self, images: torch.Tensor):
        tokens, token_mask = self.backbone._tokens_from_vision(images)
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        cls = encoded[:, 0]
        patches = encoded[:, 1:].transpose(1, 2)
        patches = patches.reshape(-1, self.embed_size, self.grid, self.grid)
        return cls, patches

    def _correlation(self, first: torch.Tensor, second: torch.Tensor):
        """Measure circular azimuth shifts between feature maps."""
        first = F.normalize(first, dim=1)
        second = F.normalize(second, dim=1)
        scores = []
        for shift in range(-self.max_shift, self.max_shift + 1):
            shifted = torch.roll(second, shifts=shift, dims=3)
            scores.append((first * shifted).sum(dim=1).mean(dim=(1, 2)))
        return torch.stack(scores, dim=1)

    def _rotation(self, first_cls, second_cls, first_patch, second_patch):
        correlation = self._correlation(first_patch, second_patch)
        features = torch.cat(
            [first_cls, second_cls, second_cls - first_cls, correlation], dim=1
        )
        return self.rotation_head(features)

    def forward(self, doppler, range_current, range_previous):
        doppler = resize_for_wfm(doppler)
        range_current = resize_for_wfm(range_current)
        range_previous = resize_for_wfm(range_previous)

        # Encode forward and reversed pairs together.
        current_reverse = torch.flip(range_current, dims=[1])
        previous_reverse = torch.flip(range_previous, dims=[1])
        images = torch.cat(
            [
                self.doppler_adapter(doppler),
                self.range_adapter(range_previous),
                self.range_adapter(range_current),
                self.range_adapter(previous_reverse),
                self.range_adapter(current_reverse),
            ],
            dim=0,
        )
        cls, patches = self._encode(images)
        batch = doppler.shape[0]

        doppler_cls = cls[:batch]
        previous_cls = cls[batch : 2 * batch]
        current_cls = cls[2 * batch : 3 * batch]
        previous_reverse_cls = cls[3 * batch : 4 * batch]
        current_reverse_cls = cls[4 * batch :]

        previous_patches = patches[batch : 2 * batch]
        current_patches = patches[2 * batch : 3 * batch]
        previous_reverse_patches = patches[3 * batch : 4 * batch]
        current_reverse_patches = patches[4 * batch :]

        rotation = self._rotation(
            previous_cls, current_cls, previous_patches, current_patches
        )
        rotation_reverse = self._rotation(
            current_reverse_cls,
            previous_reverse_cls,
            current_reverse_patches,
            previous_reverse_patches,
        )

        mapping_features = F.interpolate(
            current_patches, size=TARGET_SIZE, mode="bilinear", align_corners=False
        )
        range_skip = F.interpolate(
            range_current, size=TARGET_SIZE, mode="bilinear", align_corners=False
        )
        mapping_features = torch.cat(
            [mapping_features, self.range_skip(range_skip)], dim=1
        )
        mapping = self.mapping_head(mapping_features)

        return {
            "flow": self.velocity_head(doppler_cls),
            "rotation": rotation,
            "rotation_reverse": rotation_reverse,
            "mapping": mapping,
        }


def dice_loss(logits, target):
    probability = logits.softmax(dim=1)
    one_hot = F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
    intersection = (probability * one_hot).sum(dim=(0, 2, 3))
    denominator = probability.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    return 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()


def multitask_loss(output, batch, class_weights):
    flow = F.smooth_l1_loss(output["flow"], batch["flow"])
    forward_error = torch.atan2(
        torch.sin(output["rotation"] - batch["rotation"]),
        torch.cos(output["rotation"] - batch["rotation"]),
    )
    reverse_error = torch.atan2(
        torch.sin(output["rotation_reverse"] + batch["rotation"]),
        torch.cos(output["rotation_reverse"] + batch["rotation"]),
    )
    rotation = 0.5 * (
        F.smooth_l1_loss(forward_error, torch.zeros_like(forward_error))
        + F.smooth_l1_loss(reverse_error, torch.zeros_like(reverse_error))
    )
    cross_entropy = F.cross_entropy(
        output["mapping"], batch["depth"], weight=class_weights
    )
    segmentation = 0.5 * cross_entropy + dice_loss(output["mapping"], batch["depth"])
    # Keep all three task losses in the objective.
    total = 5.0 * flow + 5.0 * rotation + segmentation
    return total, {"flow": flow, "rotation": rotation, "segmentation": segmentation}


@torch.inference_mode()
def evaluate(model, loader, device, class_weights, amp_enabled, max_batches=None):
    model.eval()
    sums = {key: 0.0 for key in ("flow", "rotation", "mapping", "dice")}
    flow_abs = flow_sq = rot_abs = rot_sq = 0.0
    flow_count = rot_count = 0
    flow_values, flow_targets, rot_values, rot_targets = [], [], [], []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            output = model(
                batch["doppler"], batch["range_current"], batch["range_previous"]
            )
            _, parts = multitask_loss(output, batch, class_weights)
        flow_error = output["flow"].float() - batch["flow"].float()
        rot_error = torch.atan2(
            torch.sin(output["rotation"].float() - batch["rotation"].float()),
            torch.cos(output["rotation"].float() - batch["rotation"].float()),
        )
        flow_abs += float(flow_error.abs().sum())
        flow_sq += float(flow_error.square().sum())
        flow_count += flow_error.numel()
        rot_abs += float(rot_error.abs().sum())
        rot_sq += float(rot_error.square().sum())
        rot_count += rot_error.numel()
        flow_values.append(output["flow"].float().cpu().numpy().reshape(-1))
        flow_targets.append(batch["flow"].float().cpu().numpy().reshape(-1))
        rot_values.append(output["rotation"].float().cpu().numpy().reshape(-1))
        rot_targets.append(batch["rotation"].float().cpu().numpy().reshape(-1))
        sums["flow"] += float(parts["flow"])
        sums["rotation"] += float(parts["rotation"])
        sums["mapping"] += float(parts["segmentation"])
        sums["dice"] += float(dice_loss(output["mapping"], batch["depth"]))

    flow_values = np.concatenate(flow_values)
    flow_targets = np.concatenate(flow_targets)
    rot_values = np.concatenate(rot_values)
    rot_targets = np.concatenate(rot_targets)
    batches = max(1, min(len(loader), max_batches or len(loader)))
    return {
        "flow_mae": flow_abs / max(1, flow_count),
        "flow_rmse": float(np.sqrt(flow_sq / max(1, flow_count))),
        "flow_correlation": float(np.corrcoef(flow_values, flow_targets)[0, 1]),
        "rotation_mae": rot_abs / max(1, rot_count),
        "rotation_rmse": float(np.sqrt(rot_sq / max(1, rot_count))),
        "rotation_correlation": float(np.corrcoef(rot_values, rot_targets)[0, 1]),
        "mapping_loss": sums["mapping"] / batches,
        "mapping_dice_loss": sums["dice"] / batches,
        "combined_loss": (
            5.0 * sums["flow"] + 5.0 * sums["rotation"] + sums["mapping"]
        ) / batches,
        "batches": batches,
    }


def configure_trainable(model, mode):
    """Configure LP, FT2, LoRA, LoRA+FT2, or full fine-tuning."""
    if mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return [parameter for parameter in model.parameters() if parameter.requires_grad]
    if mode not in ("lp", "ft2", "lora", "lora_ft2"):
        raise ValueError(f"Unknown training mode: {mode}")
    for parameter in model.parameters():
        parameter.requires_grad = False

    task_modules = (
        model.doppler_adapter,
        model.range_adapter,
        model.velocity_head,
        model.rotation_head,
        model.range_skip,
        model.mapping_head,
    )
    for module in task_modules:
        for parameter in module.parameters():
            parameter.requires_grad = True

    if mode in ("ft2", "lora_ft2"):
        for block in model.backbone.blocks[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in model.backbone.norm.parameters():
            parameter.requires_grad = True

    if mode in ("lora", "lora_ft2"):
        for name, parameter in model.named_parameters():
            if ".lora_q." in name or ".lora_v." in name:
                parameter.requires_grad = True

    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def make_loader(files, stride, batch_size, cache_dir, shuffle):
    dataset = MultiTaskRadarizeDataset(
        files,
        rotation_lag=8,
        stride=stride,
        cache_dir=cache_dir,
    )
    return DataLoader(
        dataset,
        batch_sampler=SequenceBatchSampler(dataset, batch_size, shuffle),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("lp", "ft2", "lora", "lora_ft2", "full"),
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT / "wfm_radarize_runs" / "complete_lp",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT / "wfm_radarize_complete_cache",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = make_splits()
    train_loader = make_loader(
        splits["TRAIN_SPLIT"], args.train_stride, args.batch_size, args.cache_dir, True
    )
    val_loader = make_loader(
        splits["VAL_SPLIT"], args.val_stride, args.batch_size, args.cache_dir, False
    )

    model = RadarAwareWFM()
    load_wfm_backbone(model)
    if args.mode in ("lora", "lora_ft2"):
        attach_lora(model, args.lora_rank, args.lora_alpha)
    model.to(device)
    trainable = configure_trainable(model, args.mode)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(
        f"device={device} mode={args.mode} train_windows={len(train_loader.dataset)} "
        f"val_windows={len(val_loader.dataset)} trainable={trainable_parameters}/{total_parameters}"
    )

    head_parameters = [
        parameter
        for parameter in trainable
        if not any(parameter is item for item in model.backbone.parameters())
    ]
    backbone_parameters = [
        parameter
        for parameter in trainable
        if any(parameter is item for item in model.backbone.parameters())
    ]
    groups = [{"params": head_parameters, "lr": args.head_lr}]
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    class_weights = torch.tensor([5.0, 0.5], device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    no_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {key: 0.0 for key in ("total", "flow", "rotation", "segmentation")}
        progress = tqdm(train_loader, desc=f"complete {args.mode} {epoch}/{args.epochs}")
        for batch_index, batch in enumerate(progress):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss, parts = multitask_loss(
                    model(
                        batch["doppler"],
                        batch["range_current"],
                        batch["range_previous"],
                    ),
                    batch,
                    class_weights,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running["total"] += float(loss.detach())
            for key, value in parts.items():
                running[key] += float(value.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        batches = max(1, min(len(train_loader), args.max_train_batches or len(train_loader)))
        train_metrics = {key: value / batches for key, value in running.items()}
        validation = evaluate(
            model, val_loader, device, class_weights, amp_enabled, args.max_val_batches
        )
        scheduler.step(validation["combined_loss"])
        record = {
            "epoch": epoch,
            "mode": args.mode,
            "train": train_metrics,
            "validation": validation,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "validation": validation,
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "rotation_lag": 8,
            "input_size": IMAGE_SIZE,
            "target_size": TARGET_SIZE,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        score = validation["combined_loss"]
        if score < best:
            best = score
            no_improvement = 0
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(f"Saved best checkpoint: {best:.6f}")
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print("Early stopping")
                break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation combined loss: {best:.6f}")


if __name__ == "__main__":
    main()
