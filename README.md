# WFM replacement for Radarize

Course project code for testing WavesFM as a replacement for the three learned
Radarize blocks: velocity, rotation, and range-scan mapping.

The small notebooks are in [`course_project`](course_project/README.md). The
code is split into short notebook steps and a few helper files so the training
can be read and reproduced without a large framework.

## Start here

1. Open `course_project/WFM_Radarize_Velocity.ipynb` for the smallest example.
2. Open `course_project/WFM_Radarize_Rotation.ipynb` for the rotation study.
3. Open `course_project/WFM_Radarize_Finetuning.ipynb` for the complete
   multi-task experiment.
4. Open `course_project/WFM_Radarize_All_Experiments.ipynb` for the compact
   results table.

Run the cells from top to bottom. Training, export, and Cartographer are off by
default. Turn them on only after the shape checks pass.

## Files used by the notebooks

```text
course_project/
  WFM_Radarize_Velocity.ipynb        simple velocity replacement
  WFM_Radarize_Rotation.ipynb        rotation and temporal experiments
  WFM_Radarize_Finetuning.ipynb      LP, FT2, LoRA, and full fine-tuning
  WFM_Radarize_All_Experiments.ipynb short result tables
  requirements.txt

wfm_radarize_multitask.py            NPZ loading and shared preprocessing
wfm_radarize_complete.py             WFM model, heads, losses, training tools
wfm_radarize_rotation_only.py        rotation dataset and fixed-lag pairs
wfm_radarize_rotation_temporal.py    temporal rotation models and losses
export_wfm_radarize_complete.py      predictions -> scans and odometry
run_hybrid_odom_wfm_rotation_pair.py rotation replacement export
radarize_ae/                         official Radarize code and WSL tools
wavesfm/                             official WavesFM code and checkpoint
Radarize dataset/data/all/            preprocessed Radarize NPZ files
```

The other root scripts are research records and diagnostics. They are not
required for the clean course-project run.

## Environment

Use the `.venv` selected by the notebook kernel. Install a CUDA PyTorch build
that matches the machine first, then install the small project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r course_project\requirements.txt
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

The notebooks use the local folders above and do not download data or model
weights automatically.

`main_0.yaml` is the official Radarize split configuration used for the local
controlled comparison: 83 training sequences, 13 validation sequences, and
the fixed 29-sequence test set. It is one official configuration, not the
complete 146-sequence release by itself.

## Training and evaluation order

```text
NPZ files
  -> shared preprocessing
  -> train / validation / test loaders
  -> WFM task heads
  -> validation checkpoint and early stopping
  -> test metrics
  -> export scan and TUM odometry files
  -> WSL ROS bags
  -> Cartographer
  -> eval_traj.py
```

The test sequences are not used for early stopping. For the staged rotation
experiment, the velocity and scan folders can remain official Radarize output
so that only rotation changes.

## Final experiment scope

The active experiments use supervised training, WFM initialization, linear
probing, FT2, LoRA, full fine-tuning, and the radar-aware temporal rotation
adapter.

Do not commit the dataset, zip archives, `.venv`, model checkpoints, caches,
or Cartographer output folders. The root `.gitignore` contains the suggested
patterns for those generated files.
