"""Efficient Radarize -> WFM sequence loader used by the research notebook.

The source NPZ files are already converted, but they are compressed archives.
This loader keeps one sequence in memory and makes batches sequence-contiguous,
so an archive is decompressed once per sequence instead of once per sample.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset, Sampler, DataLoader


RADAR_CHANNELS = (
    "radar_d", "radar_de", "radar_r_1", "radar_r_3", "radar_r_5",
    "radar_re_1", "radar_re_3", "radar_re_5",
)


def _image_channel(value):
    value = np.nan_to_num(np.asarray(value), nan=0.0, posinf=0.0, neginf=0.0)
    value = np.log1p(np.abs(value)).astype(np.float32)
    scale = np.std(value)
    return (value - np.mean(value)) / scale if scale > 1e-6 else value


def _yaw_from_quaternion(quaternion):
    return float(Rotation.from_quat(np.asarray(quaternion)).as_euler("ZYX")[0])


def _angle_difference(a, b):
    return float(np.arctan2(np.sin(a - b), np.cos(a - b)))


class CachedRadarizeWFMWindowDataset(Dataset):
    """One-file RAM cache plus short temporal windows."""

    def __init__(self, files, seq_len=4, stride=8, image_size=224):
        self.files = [Path(path) for path in files]
        self.seq_len = int(seq_len)
        self.stride = int(stride)
        self.image_size = int(image_size)
        self.samples = []
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                n_frames = int(data["radar_d"].shape[0])
            self.samples.extend(
                (file_index, frame)
                for frame in range(self.seq_len - 1, n_frames, self.stride)
            )
        self._cache_path = None
        self._cache = None

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _load_array(data, key):
        array = np.asarray(data[key])
        # Keep absolute timestamps in float64.  At about 1.68e9 seconds,
        # float32 rounds neighbouring timestamps to jumps of roughly 128 s.
        if array.dtype == np.float64 and key != "time":
            array = array.astype(np.float32)
        return array

    def _load_sequence(self, path):
        if self._cache_path != path:
            required = list(RADAR_CHANNELS) + ["pose_gt", "depth_map", "velo_gt", "time"]
            with np.load(path, allow_pickle=False) as data:
                self._cache = {key: self._load_array(data, key) for key in required}
            self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, end = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path)
        frames = []

        for frame_index in range(end - self.seq_len + 1, end + 1):
            doppler = []
            range_maps = []
            for key in RADAR_CHANNELS[:2]:
                value = data[key][frame_index]
                if value.ndim == 3:
                    value = value[0]
                doppler.append(_image_channel(value))
            for key in RADAR_CHANNELS[2:]:
                value = data[key][frame_index]
                if value.ndim == 3:
                    value = value[0]
                range_maps.append(_image_channel(value))

            doppler = torch.from_numpy(np.stack(doppler)).float()[:, None]
            range_maps = torch.from_numpy(np.stack(range_maps)).float()[:, None]
            doppler = F.interpolate(
                doppler, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )[:, 0]
            range_maps = F.interpolate(
                range_maps, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )[:, 0]
            frames.append(torch.cat([doppler, range_maps], dim=0))

        pose = data["pose_gt"][end - self.seq_len + 1:end + 1]
        rotation_target = _angle_difference(
            _yaw_from_quaternion(pose[-1, 3:7]),
            _yaw_from_quaternion(pose[0, 3:7]),
        )
        depth = torch.from_numpy(np.asarray(data["depth_map"][end, 0], dtype=np.int64))
        depth = (depth > 0).long().clamp_max(1)

        return {
            "x_seq": torch.stack(frames),
            "flow": torch.from_numpy(np.asarray(data["velo_gt"][end, :2], dtype=np.float32)),
            "rotation": torch.tensor([rotation_target], dtype=torch.float32),
            "depth": depth,
            "time": torch.tensor(float(data["time"][end]), dtype=torch.float64),
            "position": torch.from_numpy(np.asarray(data["pose_gt"][end, :3], dtype=np.float32)),
            "sequence": path.stem,
            "frame": torch.tensor(end),
        }


class FastCachedRadarizeWFMWindowDataset(Dataset):
    """Cached loader that keeps normalized 96x88 frames and resizes on GPU.

    The original loader normalizes and interpolates every channel inside
    ``__getitem__``.  That is easy to read, but it repeats expensive CPU work
    for every batch.  This version normalizes one sequence once, returns the
    native radar resolution, and lets the training step resize a whole batch
    on the GPU.
    """

    def __init__(self, files, seq_len=4, stride=8, cache_dir=None):
        self.files = [Path(path) for path in files]
        self.seq_len = int(seq_len)
        self.stride = int(stride)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.samples = []
        for file_index, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                n_frames = int(data["radar_d"].shape[0])
            self.samples.extend(
                (file_index, frame)
                for frame in range(self.seq_len - 1, n_frames, self.stride)
            )
        self._needed_frames = []
        for file_index in range(len(self.files)):
            ends = [end for sample_file, end in self.samples if sample_file == file_index]
            needed = sorted(
                {
                    frame
                    for end in ends
                    for frame in range(end - self.seq_len + 1, end + 1)
                }
            )
            self._needed_frames.append(needed)
        self._cache_path = None
        self._cache = None

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _normalize_sequence(array):
        array = np.asarray(array)
        if array.ndim == 4:
            array = array[:, 0]
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        array = np.log1p(np.abs(array)).astype(np.float32)
        mean = array.mean(axis=(1, 2), keepdims=True)
        std = array.std(axis=(1, 2), keepdims=True)
        array = np.where(std > 1e-6, (array - mean) / std, array)
        # Doppler maps are 60x181 while range maps are 96x88.  Convert every
        # channel to the native range-map resolution once per sequence so the
        # returned eight-channel tensor has one consistent shape.
        scale = (1.0, 96.0 / array.shape[1], 88.0 / array.shape[2])
        return zoom(array, scale, order=1).astype(np.float32, copy=False)

    def _load_sequence(self, path, needed_frames):
        if self._cache_path != path:
            cache_file = None
            if self.cache_dir is not None:
                cache_file = self.cache_dir / (
                    f"{path.stem}_seq{self.seq_len}_stride{self.stride}.npz"
                )

            if cache_file is not None and cache_file.exists():
                with np.load(cache_file, allow_pickle=False) as cached:
                    frames = np.asarray(cached["frames"])
                    pose = np.asarray(cached["pose"])
                    velocity = np.asarray(cached["velocity"])
                    depth = np.asarray(cached["depth"])
                    time = np.asarray(cached["time"])
            else:
                with np.load(path, allow_pickle=False) as data:
                    frames = np.stack(
                        [
                            self._normalize_sequence(data[key][needed_frames])
                            for key in RADAR_CHANNELS
                        ],
                        axis=1,
                    )
                    pose = np.asarray(data["pose_gt"][needed_frames], dtype=np.float32)
                    velocity = np.asarray(data["velo_gt"][needed_frames], dtype=np.float32)
                    depth = (
                        np.asarray(data["depth_map"][needed_frames, 0]) > 0
                    ).astype(np.int64)
                    time = np.asarray(data["time"][needed_frames], dtype=np.float64)

                if cache_file is not None:
                    temporary = cache_file.with_suffix(".tmp.npz")
                    np.savez_compressed(
                        temporary,
                        frames=frames,
                        pose=pose,
                        velocity=velocity,
                        depth=depth,
                        time=time,
                    )
                    temporary.replace(cache_file)

            yaw = Rotation.from_quat(pose[:, 3:7]).as_euler("ZYX")[:, 0]
            self._cache = {
                "frames": frames,
                "pose": pose,
                "velocity": velocity,
                "depth": depth,
                "time": time,
                "yaw": yaw,
                "positions": {frame: i for i, frame in enumerate(needed_frames)},
            }
            self._cache_path = path
        return self._cache

    def __getitem__(self, index):
        file_index, end = self.samples[index]
        path = self.files[file_index]
        data = self._load_sequence(path, self._needed_frames[file_index])
        start = end - self.seq_len + 1
        positions = [data["positions"][frame] for frame in range(start, end + 1)]
        end_position = data["positions"][end]
        start_position = data["positions"][start]
        rotation_target = _angle_difference(
            data["yaw"][end_position], data["yaw"][start_position]
        )
        return {
            "x_seq": torch.from_numpy(data["frames"][positions]),
            "flow": torch.from_numpy(data["velocity"][end_position, :2]),
            "rotation": torch.tensor([rotation_target], dtype=torch.float32),
            "depth": torch.from_numpy(data["depth"][end_position]),
            "time": torch.tensor(float(data["time"][end_position]), dtype=torch.float64),
            "position": torch.from_numpy(data["pose"][end_position, :3]),
            "sequence": path.stem,
            "frame": torch.tensor(end),
        }


class SequenceBatchSampler(Sampler):
    """Shuffle sequences and frames, but never mix files inside one batch."""

    def __init__(self, dataset, batch_size, shuffle):
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.groups = {}
        for index, (file_index, _) in enumerate(dataset.samples):
            self.groups.setdefault(file_index, []).append(index)

    def __iter__(self):
        file_order = list(self.groups)
        rng = np.random.default_rng()
        if self.shuffle:
            rng.shuffle(file_order)
        for file_index in file_order:
            indices = list(self.groups[file_index])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start:start + self.batch_size]

    def __len__(self):
        return sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.groups.values()
        )


def make_sequence_loader(dataset, batch_size, shuffle, pin_memory):
    sampler = SequenceBatchSampler(dataset, batch_size, shuffle)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=pin_memory,
    )
