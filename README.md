# WFM replacement for Radarize

Course project code for testing WavesFM as a replacement for the learned
Radarize velocity, rotation, and range-scan mapping blocks.

## Start here

1. Open `notebooks/WFM_Radarize_Velocity.ipynb` for the smallest example.
2. Open `notebooks/WFM_Radarize_Rotation.ipynb` for the rotation study.
3. Open `notebooks/WFM_Radarize_Finetuning.ipynb` for the complete experiment.
4. Open `notebooks/WFM_Radarize_All_Experiments.ipynb` for the result table.

Run the cells from top to bottom. Training, export, and Cartographer are off by
default. Turn them on only after the shape checks pass.

## Repository layout

```text
notebooks/                         four beginner-friendly notebooks
src/                               models, datasets, losses, preprocessing
experiments/finetuning/            LP, FT2, LoRA, and full fine-tuning
experiments/rotation/              rotation ablations and validation
experiments/rotation/temporal/     temporal rotation experiments
experiments/mapping/               mapping-head export
experiments/pipeline/              prediction export and SLAM hand-off
experiments/evaluation/            contract and output checks
tools/                             WSL preprocessing helper
docs/                              paper and proposed pipeline figure
```

The source files are plain Python modules. The notebooks add `src/` to the
Python path, and experiment scripts do the same when run directly.

## Environment

Use the `.venv` selected by the notebook kernel. Install a CUDA PyTorch build
that matches the machine first, then install the project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r notebooks\requirements.txt
```

The first notebook cell prints the Python executable, PyTorch version, CUDA
status, and GPU name. It should print `Device: cuda` and the RTX 5070 Ti.

The expected local layout is:

```text
Ahmed/
  Radarize dataset/data/all/*.npz
  radarize_ae/configs/main_0.yaml
  wavesfm/best_wavesfm_model.pth
```

The two source repositories are kept outside this course repository. Clone
them beside this folder when running the full pipeline:

```powershell
git clone https://github.com/ConnectedSystemsLab/radarize_ae.git radarize_ae
git clone https://github.com/AhmedTarek62/wavesfm.git wavesfm
```

The notebooks use the local folders above and do not download data or weights.

## Upstream sources

- [WavesFM open-source model](https://github.com/AhmedTarek62/wavesfm) — the
  shared wireless foundation-model code and fine-tuning utilities used here.
- [Radarize official repository](https://github.com/ConnectedSystemsLab/radarize_ae)
  — the reference Radarize pipeline, configuration files, Cartographer tools,
  and evaluation scripts.
- [Radarize dataset and released evaluation assets](https://zenodo.org/records/11093859)
  — the official download source linked by the Radarize repository.

`main_0.yaml` is the official Radarize split configuration used for the local
controlled comparison: 83 training sequences, 13 validation sequences, and
the fixed 29-sequence test set. It is one official configuration, not the
complete 146-sequence release by itself.

## Training and evaluation order

```text
NPZ files -> preprocessing -> loaders -> WFM heads
-> validation checkpoint -> test metrics
-> scan and TUM odometry export -> WSL ROS bags
-> Cartographer -> eval_traj.py
```

The test sequences are not used for early stopping. For the staged rotation
experiment, the velocity and scan folders can remain official Radarize output
so that only rotation changes.

Do not commit the dataset, zip archives, `.venv`, model checkpoints, caches,
or Cartographer output folders. The root `.gitignore` contains the patterns
for those generated files.
