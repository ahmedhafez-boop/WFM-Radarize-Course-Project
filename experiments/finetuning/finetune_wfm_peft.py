"""Parameter-efficient Radarize adaptation for the WavesFM model.

This script runs two controlled experiments:

    python finetune_wfm_peft.py --method lp
    python finetune_wfm_peft.py --method lora

The Radarize test sequences are never used for optimization.  Each checkpoint
is saved in a format understood by export_wfm_radarize.py.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / 'src'
_EXPERIMENT_DIRS = (
    _REPO_ROOT / 'experiments' / 'pipeline',
    _REPO_ROOT / 'experiments' / 'rotation',
    _REPO_ROOT / 'experiments' / 'rotation' / 'temporal',
    _REPO_ROOT / 'experiments' / 'finetuning',
    _REPO_ROOT / 'experiments' / 'mapping',
    _REPO_ROOT / 'experiments' / 'evaluation',
)
for _path in (_REPO_ROOT, _SRC_ROOT, *_EXPERIMENT_DIRS):
    if str(_path) not in _sys.path:
        _sys.path.insert(0, str(_path))


import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm.auto import tqdm


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
RADARIZE_CONFIG = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
WAVESFM_ROOT = PROJECT / "wavesfm"
BASE_CHECKPOINT = WAVESFM_ROOT / "best_wavesfm_model.pth"
CURRENT_CHECKPOINT = PROJECT / "wfm_radarize_runs" / "best_finetuned.pth"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(WAVESFM_ROOT))

from export_wfm_radarize import RadarizeWFM  # noqa: E402
from wfm_radarize_loader import (  # noqa: E402
    FastCachedRadarizeWFMWindowDataset,
    make_sequence_loader,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("lp", "lora"), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-train-sequences",
        type=int,
        default=None,
        help="Optional fixed-size pilot subset; omit for the full train split.",
    )
    parser.add_argument(
        "--max-val-sequences",
        type=int,
        default=None,
        help="Optional fixed-size pilot validation subset.",
    )
    parser.add_argument("--checkpoint", type=Path, default=CURRENT_CHECKPOINT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to wfm_radarize_runs/peft_<method>.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_backbone_pretraining(model: RadarizeWFM) -> None:
    state = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else state
    current = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and value.shape == current[key].shape
    }
    model.backbone.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} compatible WavesFM tensors")


def load_starting_model(checkpoint: Path, device: torch.device) -> RadarizeWFM:
    model = RadarizeWFM()
    load_backbone_pretraining(model)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model


def configure_trainable_parameters(model: RadarizeWFM, method: str, rank: int, alpha: float) -> None:
    if method == "lora":
        from lora import create_lora_model

        model.backbone = create_lora_model(
            model.backbone, lora_rank=rank, lora_alpha=alpha
        )

    for parameter in model.parameters():
        parameter.requires_grad = False

    # The task heads are newly specific to Radarize and must adapt in both
    # experiments.  The channel adapter learns how the eight radar maps should
    # be combined for the one-channel WavesFM patch embedder.
    for module in (model.flow_head, model.rotation_head, model.mapping_head):
        for parameter in module.parameters():
            parameter.requires_grad = True
    if model.backbone.channel_adapter is not None:
        for parameter in model.backbone.channel_adapter.parameters():
            parameter.requires_grad = True

    if method == "lora":
        for name, parameter in model.named_parameters():
            if ".lora_q." in name or ".lora_v." in name:
                parameter.requires_grad = True


def make_splits() -> tuple[list[Path], list[Path], list[Path]]:
    config = yaml.safe_load(RADARIZE_CONFIG.read_text())["DATASET"]

    def files(name: str) -> list[Path]:
        paths = [DATA_DIR / f"{sequence}.npz" for sequence in config[name]]
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(missing[0])
        return paths

    return files("TRAIN_SPLIT"), files("VAL_SPLIT"), files("TEST_SPLIT")


def move_batch(batch: dict, device: torch.device) -> dict:
    batch = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    batch_size, sequence_length, channels, height, width = batch["x_seq"].shape
    images = batch["x_seq"].reshape(
        batch_size * sequence_length, channels, height, width
    )
    images = F.interpolate(
        images, size=(224, 224), mode="bilinear", align_corners=False
    )
    batch["x_seq"] = images.reshape(
        batch_size, sequence_length, channels, 224, 224
    )
    return batch


def loss_function(output: dict, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
    flow = F.mse_loss(output["flow"], batch["flow"])
    rotation = F.smooth_l1_loss(output["rotation"], batch["rotation"])
    mapping = F.cross_entropy(output["mapping"], batch["depth"])
    total = flow + rotation + mapping
    return total, {
        "flow": float(flow.detach()),
        "rotation": float(rotation.detach()),
        "mapping": float(mapping.detach()),
        "total": float(total.detach()),
    }


def run_validation(model, loader, device, amp_enabled: bool) -> float:
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                loss, _ = loss_function(model(batch["x_seq"]), batch)
            total += float(loss)
    return total / max(1, len(loader))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    output_dir = args.output_dir or (PROJECT / "wfm_radarize_runs" / f"peft_{args.method}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_files, val_files, test_files = make_splits()
    if args.max_train_sequences is not None:
        train_files = train_files[: args.max_train_sequences]
    if args.max_val_sequences is not None:
        val_files = val_files[: args.max_val_sequences]
    train_data = FastCachedRadarizeWFMWindowDataset(
        train_files,
        stride=args.train_stride,
        cache_dir=PROJECT / "wfm_radarize_cache",
    )
    val_data = FastCachedRadarizeWFMWindowDataset(
        val_files,
        stride=args.val_stride,
        cache_dir=PROJECT / "wfm_radarize_cache",
    )
    train_loader = make_sequence_loader(
        train_data, args.batch_size, shuffle=True, pin_memory=amp_enabled
    )
    val_loader = make_sequence_loader(
        val_data, args.batch_size, shuffle=False, pin_memory=amp_enabled
    )

    model = load_starting_model(args.checkpoint, device)
    configure_trainable_parameters(
        model, args.method, args.lora_rank, args.lora_alpha
    )
    # LoRA wrappers are inserted after the starting model is loaded; move the
    # newly created adapter parameters to the same device as the base model.
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in trainable)
    print(
        "device=", device,
        "train_windows=", len(train_data),
        "val_windows=", len(val_data),
        "test_sequences=", len(test_files),
        "total_params=", total_count,
        "trainable_params=", trainable_count,
    )

    if args.lr is None:
        args.lr = 1e-3 if args.method == "lp" else 3e-4
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_validation = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"{args.method.upper()} epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                loss, parts = loss_function(model(batch["x_seq"]), batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += parts["total"]
            progress.set_postfix(loss=f"{parts['total']:.4f}")

        train_loss = running / max(1, len(train_loader))
        validation_loss = run_validation(model, val_loader, device, amp_enabled)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        history.append(record)
        print(record)

        checkpoint = {
            "model": model.state_dict(),
            "method": args.method,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "history": history,
            "source_checkpoint": str(args.checkpoint.resolve()),
        }
        torch.save(checkpoint, output_dir / "latest.pth")
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(checkpoint, output_dir / "best.pth")

    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "method": args.method,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "train_stride": args.train_stride,
                "val_stride": args.val_stride,
                "lr": args.lr,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "source_checkpoint": str(args.checkpoint.resolve()),
                "train_windows": len(train_data),
                "validation_windows": len(val_data),
                "test_sequences": len(test_files),
                "train_sequences": len(train_files),
                "validation_sequences": len(val_files),
                "total_parameters": total_count,
                "trainable_parameters": trainable_count,
            },
            indent=2,
        )
    )
    print("saved", output_dir / "best.pth")


if __name__ == "__main__":
    main()
