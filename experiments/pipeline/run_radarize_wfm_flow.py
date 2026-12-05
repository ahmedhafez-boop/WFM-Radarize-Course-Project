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

from pathlib import Path
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = _REPO_ROOT
WFM_ROOT = ROOT / "wavesfm"
NPZ_ROOT = ROOT / "Radarize dataset" / "data" / "all"
CKPT = WFM_ROOT / "best_wavesfm_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class FlowDataset(Dataset):
    def __init__(self, refs):
        self.refs = list(refs)
        self.cache_path = None
        self.cache = None

    def __len__(self):
        return len(self.refs)

    def _load(self, path):
        if self.cache_path != path:
            with np.load(path) as z:
                d = np.asarray(z["radar_d"], dtype=np.float32)
                de = np.asarray(z["radar_de"], dtype=np.float32)
                y = np.asarray(z["velo_gt"], dtype=np.float32)
            n = min(len(d), len(de), len(y))
            self.cache_path = path
            self.cache = d[:n], de[:n], y[:n, :2]
        return self.cache

    def __getitem__(self, index):
        path, local_index = self.refs[index]
        d, de, y = self._load(path)
        x = np.concatenate([d[local_index], de[local_index]], axis=0)
        return torch.from_numpy(x), torch.from_numpy(y[local_index])

def split_refs(paths):
    paths = list(paths)
    random.Random(42).shuffle(paths)
    if len(paths) != 1:
        n_train = max(1, int(0.70 * len(paths)))
        n_val = max(1, int(0.15 * len(paths)))
        groups = [paths[:n_train], paths[n_train:n_train+n_val], paths[n_train+n_val:]]
        result = []
        for group in groups:
            refs = []
            for path in group:
                with np.load(path) as z:
                    n = min(len(z["radar_d"]), len(z["radar_de"]), len(z["velo_gt"]))
                refs.extend((path, i) for i in range(n))
            result.append(refs)
        return result
    path = paths[0]
    with np.load(path) as z:
        n = min(len(z["radar_d"]), len(z["radar_de"]), len(z["velo_gt"]))
    a, b = int(0.70*n), int(0.85*n)
    return [[(path, i) for i in range(0, a)], [(path, i) for i in range(a, b)], [(path, i) for i in range(b, n)]]

def prepare(x):
    return F.interpolate(x.float(), size=(224, 224), mode="bilinear", align_corners=False)

def build_model():
    sys.path.insert(0, str(WFM_ROOT))
    from models_vit import vit_multi_small
    model = vit_multi_small(modality="vision", num_outputs=2, vis_img_size=224,
                            vis_patch=16, vis_in_chans_actual=2,
                            iq_segment_len=16, iq_downsample=None, iq_target_len=256)
    state = torch.load(CKPT, map_location="cpu", weights_only=True)
    transferable = {k: v for k, v in state.items()
                    if not k.startswith("head.") and k != "channel_adapter.weight"}
    print(model.load_state_dict(transferable, strict=False))
    with torch.no_grad():
        model.channel_adapter.weight.fill_(0.5)
    return model.to(DEVICE)

def evaluate(model, loader):
    model.eval(); sq = ab = count = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(prepare(x).to(DEVICE)); y = y.to(DEVICE)
            sq += ((pred-y)**2).sum().item(); ab += (pred-y).abs().sum().item(); count += y.numel()
    return {"RMSE": (sq/count)**0.5, "MAE": ab/count}

def train(model, train_loader, val_loader, epochs, lr, freeze):
    for p in model.parameters(): p.requires_grad = not freeze
    if freeze:
        for p in model.head.parameters(): p.requires_grad = True
        for p in model.channel_adapter.parameters(): p.requires_grad = True
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    for epoch in range(epochs):
        model.train(); total = n = 0
        for x, y in train_loader:
            x, y = prepare(x).to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y); loss.backward(); optimizer.step()
            total += loss.item() * len(y); n += len(y)
        print({"epoch": epoch + 1, "train_loss": total/n, "val": evaluate(model, val_loader)})

def main():
    files = sorted(NPZ_ROOT.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No Radarize .npz files found. Run ROS preprocessing first.")
    train_refs, val_refs, test_refs = split_refs(files)
    loaders = [DataLoader(FlowDataset(refs), batch_size=32, shuffle=i == 0, num_workers=0)
               for i, refs in enumerate((train_refs, val_refs, test_refs))]
    train_loader, val_loader, test_loader = loaders
    print("device", DEVICE, "split sizes", len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    lp = build_model(); train(lp, train_loader, val_loader, epochs=5, lr=1e-3, freeze=True)
    print("LP test", evaluate(lp, test_loader)); torch.save(lp.state_dict(), WFM_ROOT / "radarize_flow_wfm_lp.pth")
    ft = build_model(); train(ft, train_loader, val_loader, epochs=10, lr=1e-4, freeze=False)
    print("FT test", evaluate(ft, test_loader)); torch.save(ft.state_dict(), WFM_ROOT / "radarize_flow_wfm_ft.pth")

if __name__ == "__main__":
    main()
