"""Export a supervised WFM mapping checkpoint as Radarize-compatible scans.

This exporter deliberately changes only the scan/mapping block.  It uses the
official Radarize odometry files when Cartographer is run, so the resulting
SLAM test measures the mapping head rather than mixing mapping and odometry
errors together.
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
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from wfm_radarize_complete import RadarAwareWFM
from wfm_radarize_multitask import (
    DATA_DIR,
    load_raw_sequence,
    make_splits,
    preprocess_raw_channels,
)


PROJECT = _REPO_ROOT
DEFAULT_OUTPUT_ROOT = PROJECT / "radarize_ae" / "output_main_0"


def load_model(checkpoint_path: Path, device: torch.device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = RadarAwareWFM()
    state = saved["model"] if isinstance(saved, dict) else saved
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, saved


@torch.inference_mode()
def predict_mapping(model, frames: np.ndarray, device: torch.device, batch_size: int):
    predictions = []
    for start in tqdm(
        range(0, len(frames), batch_size),
        desc="WFM mapping inference",
        leave=False,
    ):
        end = min(len(frames), start + batch_size)
        batch = torch.from_numpy(frames[start:end]).to(device, non_blocking=True)
        previous_ids = np.maximum(np.arange(start, end) - 8, 0)
        previous = torch.from_numpy(frames[previous_ids]).to(
            device, non_blocking=True
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            output = model(batch[:, :2], batch[:, 2:], previous[:, 2:])
        # Cartographer's converter expects (N, 1, range_bins, azimuth_bins).
        predictions.append(output["mapping"].argmax(dim=1).cpu().numpy()[:, None])
    return np.concatenate(predictions).astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    model, checkpoint = load_model(args.checkpoint, device)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", args.checkpoint)
    print("Validation:", checkpoint.get("validation", {}))

    output_dir = args.output_root / f"{args.prefix}_scan"
    prediction_dir = args.output_root / f"{args.prefix}_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    sequences = [path.stem for path in make_splits()["TEST_SPLIT"]]
    for sequence in sequences:
        print("Processing", sequence)
        data = load_raw_sequence(DATA_DIR / f"{sequence}.npz")
        frames = preprocess_raw_channels(data)
        mapping = predict_mapping(model, frames, device, args.batch_size)
        np.savez_compressed(
            output_dir / f"{sequence}.npz",
            time=data["time"],
            depth_map=mapping,
        )
        np.savez_compressed(
            prediction_dir / f"{sequence}.npz",
            time=data["time"],
            mapping=mapping,
        )

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "prefix": args.prefix,
        "test_sequence_count": len(sequences),
        "test_sequences": sequences,
        "preprocessing": "preprocess_raw_channels + model-native resize_for_wfm",
        "output": "Radarize depth_map scan only; use official Radarize odometry for isolation",
    }
    (args.output_root / f"{args.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("Export complete:", output_dir)


if __name__ == "__main__":
    main()
