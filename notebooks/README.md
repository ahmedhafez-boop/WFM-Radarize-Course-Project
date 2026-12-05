# WFM + Radarize course notebooks

These four notebooks use the same NPZ preprocessing and the same 29 Radarize
test sequences as the research code.

## Notebooks

- `WFM_Radarize_Velocity.ipynb`: smallest velocity-only lesson.
- `WFM_Radarize_Rotation.ipynb`: rotation and temporal experiments.
- `WFM_Radarize_Finetuning.ipynb`: velocity, rotation, mapping, LP, FT2,
  LoRA, validation, early stopping, testing, and export.
- `WFM_Radarize_All_Experiments.ipynb`: compact historical result table.

The older exploratory notebooks are also kept here for reference. They are
not required for the clean course-project run.

The longer model classes are in `../src/`. The experiment scripts are grouped
in `../experiments/`.

## Install

Run this from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r notebooks\requirements.txt
```

The notebooks find the repository root automatically. They expect:

```text
Ahmed/
|-- notebooks/
|-- src/
|-- experiments/
|-- Radarize dataset/data/all/*.npz
|-- radarize_ae/configs/main_0.yaml
`-- wavesfm/best_wavesfm_model.pth
```

## Notebook workflow

```text
inspect NPZ files
-> build train/validation/test loaders
-> choose initialization or fine-tuning method
-> train with separate task losses
-> select the best validation checkpoint
-> test on the untouched split
-> export scans and TUM odometry
-> optionally run the WSL Cartographer pipeline
```

Training and Cartographer are disabled by default. Enable them only after the
shape checks pass.

The reference staged result was WFM velocity with official Radarize rotation
and scan blocks:

```text
APE translation: 0.536424 m
RPE translation: 0.018708 m
APE rotation:    0.093553 rad
RPE rotation:    0.019788 rad
```

Those values are a reference from the earlier research run, not a claim that
the simplified notebook reproduces them before training and export.

The equivalent export command is:

```powershell
python experiments\pipeline\export_wfm_radarize_complete.py `
  --checkpoint wfm_radarize_runs/course_ft2/best.pth `
  --output-root radarize_ae/output_main_0 `
  --prefix course_wfm_complete `
  --batch-size 64
```

The exporter writes predictions, scan files, and TUM odometry files. WSL must
provide ROS Noetic and Cartographer before the Radarize ROS tools can run.
