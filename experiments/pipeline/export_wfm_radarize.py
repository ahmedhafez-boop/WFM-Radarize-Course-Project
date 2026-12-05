"""Export the trained WFM model in the file format expected by Radarize.

The Windows GPU performs inference.  Ubuntu/WSL later consumes the exported
files and runs Cartographer.

Outputs under radarize_ae/output_main_0/:
    wfm_odometry/<sequence>.txt   TUM trajectory files
    wfm_scan/<sequence>.npz       time + depth_map files for Radarize scans
    wfm_predictions/<sequence>.npz raw WFM predictions for reproducibility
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
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


PROJECT = _REPO_ROOT
DATA_DIR = PROJECT / "Radarize dataset" / "data" / "all"
WAVESFM_REPO = PROJECT / "wavesfm"
BASE_CHECKPOINT = WAVESFM_REPO / "best_wavesfm_model.pth"
DEFAULT_CHECKPOINT = PROJECT / "wfm_radarize_runs" / "best_finetuned.pth"
DEFAULT_CONFIG = PROJECT / "radarize_ae" / "configs" / "main_0.yaml"
DEFAULT_OUTPUT_ROOT = PROJECT / "radarize_ae" / "output_main_0"

CHANNELS = (
    "radar_d",
    "radar_de",
    "radar_r_1",
    "radar_r_3",
    "radar_r_5",
    "radar_re_1",
    "radar_re_3",
    "radar_re_5",
)
SEQUENCE_LENGTH = 4
IMAGE_SIZE = 224


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--prefix",
        default="wfm",
        help="Prefix for exported folders, for example lp -> lp_odometry and lp_scan.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--odom-stride",
        type=int,
        default=2,
        help="Write one odometry pose every N raw frames, matching Radarize's default.",
    )
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def normalize_image(array):
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.log1p(np.abs(array)).astype(np.float32)
    standard_deviation = array.std()
    if standard_deviation > 1e-6:
        array = (array - array.mean()) / standard_deviation
    return array


def quaternion_yaw(quaternion):
    return Rotation.from_quat(quaternion).as_euler("ZYX")[0]


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw_quaternions(yaws):
    euler = np.column_stack(
        [yaws, np.zeros_like(yaws), np.zeros_like(yaws)]
    )
    return Rotation.from_euler("ZYX", euler).as_quat()


def load_sequence(path):
    with np.load(path, allow_pickle=False) as data:
        loaded = {}
        for name in CHANNELS:
            loaded[name] = data[name].astype(np.float32)
        loaded["pose"] = data["pose_gt"].astype(np.float32)
        loaded["time"] = data["time"].astype(np.float64)
        loaded["flow"] = data["velo_gt"].astype(np.float32)
    return loaded


class SequenceWindows(Dataset):
    """All frames from one sequence, with left padding for the first 3 frames."""

    def __init__(self, data):
        self.data = data
        self.frame_count = len(data["time"])

    def __len__(self):
        return self.frame_count

    def make_frame(self, frame_index):
        channels = []
        for name in CHANNELS:
            image = self.data[name][frame_index]
            if image.ndim == 3:
                image = image[0]
            tensor = torch.from_numpy(normalize_image(image))[None, None]
            tensor = F.interpolate(
                tensor,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            channels.append(tensor[0, 0])
        return torch.stack(channels)

    def __getitem__(self, end_frame):
        frame_numbers = [
            max(0, end_frame - SEQUENCE_LENGTH + 1 + offset)
            for offset in range(SEQUENCE_LENGTH)
        ]
        x = torch.stack([self.make_frame(frame) for frame in frame_numbers])
        return x, end_frame


class RadarizeWFM(nn.Module):
    """The same WFM-to-Radarize model used by the training notebook."""

    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(WAVESFM_REPO))
        import models_vit

        self.backbone = models_vit.vit_multi_small(
            modality="vision",
            num_outputs=1,
            global_pool="token",
            vis_img_size=IMAGE_SIZE,
            vis_patch=16,
            vis_in_chans_actual=8,
            iq_segment_len=256,
            iq_downsample=None,
            iq_target_len=1024,
            use_conditional_ln=False,
        )
        self.embed_size = self.backbone.embed_dim
        self.grid_size = IMAGE_SIZE // 16
        self.flow_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, 2),
        )
        self.rotation_head = nn.Sequential(
            nn.LayerNorm(self.embed_size),
            nn.Linear(self.embed_size, 1),
        )
        self.mapping_head = nn.Sequential(
            nn.Conv2d(self.embed_size, 128, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 2, 1),
        )

    def encode(self, images):
        tokens, token_mask = self.backbone._tokens_from_vision(images)
        encoded, _ = self.backbone.forward_features(tokens, token_mask)
        cls = encoded[:, 0]
        patches = encoded[:, 1:].transpose(1, 2)
        patches = patches.reshape(
            -1, self.embed_size, self.grid_size, self.grid_size
        )
        return cls, patches

    def forward(self, x):
        batch_size, sequence_length, channels, height, width = x.shape
        images = x.reshape(
            batch_size * sequence_length, channels, height, width
        )
        cls, patches = self.encode(images)
        cls = cls.reshape(batch_size, sequence_length, -1)
        patches = patches.reshape(
            batch_size,
            sequence_length,
            self.embed_size,
            self.grid_size,
            self.grid_size,
        )
        flow = self.flow_head(cls[:, -1])
        rotation = self.rotation_head(cls.mean(dim=1))
        mapping = self.mapping_head(patches[:, -1])
        mapping = F.interpolate(
            mapping,
            size=(96, 88),
            mode="bilinear",
            align_corners=False,
        )
        return {"flow": flow, "rotation": rotation, "mapping": mapping}


def load_model(checkpoint_path, device):
    model = RadarizeWFM()
    base_state = torch.load(
        BASE_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )
    base_state = (
        base_state.get("model", base_state)
        if isinstance(base_state, dict)
        else base_state
    )
    current_state = model.backbone.state_dict()
    compatible = {
        key: value
        for key, value in base_state.items()
        if key in current_state and value.shape == current_state[key].shape
    }
    model.backbone.load_state_dict(compatible, strict=False)

    saved = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    saved_state = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    # LoRA checkpoints contain wrapped qkv modules.  Recreate those wrappers
    # before loading so the exporter can use LP and LoRA checkpoints equally.
    if any("attn.qkv.lora_q." in key for key in saved_state):
        from lora import create_lora_model

        rank = int(saved.get("lora_rank", 8)) if isinstance(saved, dict) else 8
        alpha = float(saved.get("lora_alpha", 1.0)) if isinstance(saved, dict) else 1.0
        model.backbone = create_lora_model(
            model.backbone, lora_rank=rank, lora_alpha=alpha
        )
    model.load_state_dict(saved_state)
    model.to(device).eval()
    return model


def predict_sequence(model, data, device, batch_size):
    dataset = SequenceWindows(data)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    flows = []
    rotations = []
    mappings = []
    frame_numbers = []
    with torch.inference_mode():
        for x, indices in tqdm(loader, desc="WFM inference", leave=False):
            x = x.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(x)
            flows.append(output["flow"].float().cpu().numpy())
            rotations.append(
                output["rotation"].float().cpu().numpy()[:, 0]
            )
            mappings.append(
                output["mapping"].argmax(dim=1).cpu().numpy()[:, None]
            )
            frame_numbers.append(indices.numpy())
    return {
        "frame": np.concatenate(frame_numbers),
        "flow": np.concatenate(flows),
        "rotation": np.concatenate(rotations),
        "mapping": np.concatenate(mappings).astype(np.float64),
    }


def build_odometry(data, predictions, odom_stride):
    """Integrate WFM motion and keep Radarize's short GT warm-up."""
    times = data["time"]
    pose_gt = data["pose"]
    frame_count = len(times)
    gt_yaw = np.array([quaternion_yaw(q) for q in pose_gt[:, 3:7]])
    pose = np.zeros((frame_count, 3), dtype=np.float64)
    pose[0] = [pose_gt[0, 0], pose_gt[0, 1], gt_yaw[0]]

    # Radarize's default odometry starts with 4 subsampled keyframes.
    warmup_frames = min(frame_count, 4 * odom_stride)
    pose[:warmup_frames, 0:2] = pose_gt[:warmup_frames, :2]
    pose[:warmup_frames, 2] = gt_yaw[:warmup_frames]

    flow = predictions["flow"]
    rotation = predictions["rotation"]
    for index in range(max(1, warmup_frames), frame_count):
        dt = float(times[index] - times[index - 1])
        if not np.isfinite(dt) or dt <= 0.0 or dt > 1.0:
            dt = 1.0 / 30.0
        start = max(0, index - SEQUENCE_LENGTH + 1)
        window_dt = float(times[index] - times[start])
        if not np.isfinite(window_dt) or window_dt <= 0.0:
            window_dt = dt * (SEQUENCE_LENGTH - 1)
        yaw_step = float(rotation[index]) * dt / window_dt
        pose[index, 2] = normalize_angle(pose[index - 1, 2] + yaw_step)
        cosine = np.cos(pose[index - 1, 2])
        sine = np.sin(pose[index - 1, 2])
        world_velocity = np.array(
            [
                cosine * flow[index, 0] - sine * flow[index, 1],
                sine * flow[index, 0] + cosine * flow[index, 1],
            ]
        )
        pose[index, :2] = pose[index - 1, :2] + world_velocity * dt

    indices = np.arange(0, frame_count, odom_stride, dtype=np.int64)
    if indices[-1] != frame_count - 1:
        indices = np.append(indices, frame_count - 1)
    return times[indices], pose[indices]


def save_tum(path, times, pose):
    quaternions = yaw_quaternions(pose[:, 2])
    trajectory = np.column_stack(
        [
            times,
            pose[:, 0],
            pose[:, 1],
            np.zeros(len(pose)),
            quaternions,
        ]
    )
    np.savetxt(path, trajectory, delimiter=" ")


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(BASE_CHECKPOINT)

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    print("Python:", sys.executable)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", args.checkpoint)

    with args.config.open() as handle:
        config = yaml.safe_load(handle)["DATASET"]
    test_names = list(config["TEST_SPLIT"])
    test_files = [DATA_DIR / f"{name}.npz" for name in test_names]
    missing = [path for path in test_files if not path.exists()]
    if missing:
        raise FileNotFoundError(missing[0])

    output_root = args.output_root
    odom_dir = output_root / f"{args.prefix}_odometry"
    scan_dir = output_root / f"{args.prefix}_scan"
    prediction_dir = output_root / f"{args.prefix}_predictions"
    for directory in (odom_dir, scan_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint, device)
    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()),
        "test_sequences": test_names,
        "sequence_length": SEQUENCE_LENGTH,
        "image_size": IMAGE_SIZE,
        "odom_stride": args.odom_stride,
        "scan_stride": 1,
        "device": str(device),
        "torch": torch.__version__,
        "prefix": args.prefix,
        "checkpoint_name": args.checkpoint.name,
    }

    for path in test_files:
        print(f"\nProcessing {path.name}")
        data = load_sequence(path)
        predictions = predict_sequence(model, data, device, args.batch_size)
        odom_times, odom_pose = build_odometry(
            data,
            predictions,
            args.odom_stride,
        )

        sequence_name = path.stem
        np.savez_compressed(
            prediction_dir / f"{sequence_name}.npz",
            time=data["time"],
            frame=predictions["frame"],
            flow=predictions["flow"],
            rotation=predictions["rotation"],
            mapping=predictions["mapping"],
        )
        np.savez_compressed(
            scan_dir / f"{sequence_name}.npz",
            time=data["time"],
            depth_map=predictions["mapping"],
        )
        save_tum(
            odom_dir / f"{sequence_name}.txt",
            odom_times,
            odom_pose,
        )
        print(
            "  predictions:", predictions["flow"].shape[0],
            "scan:", predictions["mapping"].shape,
            "odom:", odom_pose.shape,
        )

    (output_root / f"{args.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("\nExport complete:", output_root.resolve())


if __name__ == "__main__":
    main()
