"""Train an order-aware WFM rotation estimator for Radarize.

Unlike the first rotation attempt, this model never compresses the six-channel
previous/current pair into one symmetric image. It encodes the previous and
current range triplets with the same WFM encoder and predicts from their
feature difference. Swapping the two frames therefore changes the sign of the
rotation estimate by construction.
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
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[1]
WAVESFM_ROOT = PROJECT / "wavesfm"
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(WAVESFM_ROOT))

from wfm_radarize_rotation_only import (  # noqa: E402
    BASE_CHECKPOINT,
    DATA_DIR,
    IMAGE_SIZE,
    MAX_LAG,
    RadarizeRotationDataset,
    SequenceBatchSampler,
    load_splits,
    normalize_range,
)


NATIVE_SIZE = (96, 88)
SUBSAMPLE_FACTOR = 2


class PairDifferenceWFMRotation(nn.Module):
    """WFM encoder with an explicitly directional previous/current head."""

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
        self.frame_adapter = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.frame_adapter.weight.fill_(1.0 / 3.0)

        # No affine bias: reversing the feature difference cannot create a
        # constant rotation offset. LayerNorm without affine parameters keeps
        # the difference normalization sign-symmetric.
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size, elementwise_affine=False),
            nn.Linear(self.embed_size, 1, bias=False),
        )

    def _encode_frames(self, frames):
        frames = F.interpolate(
            frames,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        tokens, token_mask = self.backbone._tokens_from_vision(
            self.frame_adapter(frames)
        )
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        return encoded[:, 0]

    def forward(self, range_pair):
        # Dataset layout: previous [r1,r3,r5] + current [r5,r3,r1].
        previous = range_pair[:, :3]
        current = torch.flip(range_pair[:, 3:], dims=[1])

        # One concatenated call is faster and uses the same encoder weights.
        features = self._encode_frames(torch.cat([previous, current], dim=0))
        previous_features, current_features = features.chunk(2, dim=0)
        difference = current_features - previous_features
        return self.rotation_head(difference)


def load_base(model):
    state = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else state
    current = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    model.backbone.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} official WFM tensors from {BASE_CHECKPOINT}")


def load_checkpoint(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(state, strict=True)
    print(f"Initialized from {path}")


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = mode == "full"
    if mode == "frozen":
        for module in (model.frame_adapter, model.rotation_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def rotation_loss(model, batch):
    x = batch["range_pair"]
    y = batch["rotation"]
    forward = model(x)
    # The shared-frame feature difference is antisymmetric by construction:
    # model(flip(x)) == -model(x).  Reuse that exact reverse prediction rather
    # than running a second expensive WFM forward pass.
    reverse = -forward
    loss = torch.sqrt(
        (F.mse_loss(forward, y) + F.mse_loss(reverse, -y)) / 2.0 + 1e-8
    )
    return loss, forward, y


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
            loss, estimate, target = rotation_loss(model, batch)
        error = estimate.float() - target.float()
        total_loss += float(loss)
        absolute += float(error.abs().sum())
        squared += float((error * error).sum())
        count += error.numel()
        predictions.append(estimate.float().cpu().numpy().reshape(-1))
        targets.append(target.float().cpu().numpy().reshape(-1))
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    correlation = float(np.corrcoef(predictions, targets)[0, 1])
    return {
        "loss": total_loss / max(1, len(loader)),
        "mae": absolute / max(1, count),
        "rmse": float(np.sqrt(squared / max(1, count))),
        "prediction_std": float(predictions.std()),
        "target_std": float(targets.std()),
        "correlation": correlation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "wfm_radarize_rotation_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--random-train-lag",
        action="store_true",
        help="Sample lags 1..MAX_LAG during training, matching Radarize's rotation augmentation.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    splits = load_splits()
    train_data = RadarizeRotationDataset(
        splits["TRAIN_SPLIT"],
        stride=args.train_stride,
        cache_dir=args.cache_dir,
        random_lag=args.random_train_lag,
    )
    val_data = RadarizeRotationDataset(
        splits["VAL_SPLIT"],
        stride=args.val_stride,
        cache_dir=args.cache_dir,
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

    model = PairDifferenceWFMRotation()
    load_base(model)
    if args.init_checkpoint is not None:
        load_checkpoint(model, args.init_checkpoint)
    model.to(device)
    trainable = configure_trainable(model, args.mode)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(
        f"device={device} mode={args.mode} train_windows={len(train_data)} "
        f"val_windows={len(val_data)} trainable={trainable_parameters}/{total_parameters} "
        f"lag={MAX_LAG} sampled_frames"
    )

    lr = args.lr if args.lr is not None else (1e-3 if args.mode == "frozen" else 1e-4)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"rotation_pair {args.mode} {epoch}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss, _, _ = rotation_loss(model, batch)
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
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "subsample_factor": SUBSAMPLE_FACTOR,
            "max_lag": MAX_LAG,
            "input": "shared previous/current frame encoder with feature difference",
            "random_train_lag": args.random_train_lag,
        }
        torch.save(checkpoint, args.output_dir / "latest.pth")
        if validation["rmse"] < best:
            best = validation["rmse"]
            torch.save(checkpoint, args.output_dir / "best.pth")
            print(
                f"Saved new best checkpoint: RMSE={best:.6f} "
                f"corr={validation['correlation']:.4f} "
                f"pred_std={validation['prediction_std']:.6f}"
            )

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Best validation RMSE: {best:.6f}")


if __name__ == "__main__":
    main()
