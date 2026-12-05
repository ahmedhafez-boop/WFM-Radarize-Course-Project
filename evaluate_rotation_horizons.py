"""Evaluate one rotation checkpoint with the export-matched multi-step metric."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import wfm_radarize_rotation_temporal as temporal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizon-steps", type=int, default=4)
    parser.add_argument("--fixed-lag", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    splits = temporal.load_splits()
    dataset = temporal.RadarizeRotationDataset(
        splits["VAL_SPLIT"],
        stride=args.stride,
        cache_dir=Path("wfm_radarize_rotation_cache"),
        random_lag=False,
        fixed_lag=args.fixed_lag,
        horizon_steps=args.horizon_steps,
        range_mode="normalized",
    )
    loader = DataLoader(
        dataset,
        batch_sampler=temporal.SequenceBatchSampler(dataset, args.batch_size, False),
        pin_memory=amp_enabled,
    )
    model = temporal.TemporalPairWFMRotation()
    temporal.load_base(model)
    temporal.load_compatible(model, args.checkpoint)
    model.to(device)
    result = temporal.evaluate(model, loader, device, amp_enabled)
    print(result)


if __name__ == "__main__":
    main()
