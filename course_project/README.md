# WFM + Radarize course project

These are the four reproducible course-project notebooks. They use the same
NPZ preprocessing and the same 29 Radarize test sequences as the research
code. The parent-folder `README.md` is the short repository guide.

## Notebooks

- `WFM_Radarize_Finetuning.ipynb` contains the complete multi-task experiment:
  velocity, rotation, mapping, loss functions, WFM initialization or random
  initialization, LP/FT2/LoRA choices, validation, early stopping, test
  evaluation, export, and the Cartographer command.
- `WFM_Radarize_Rotation.ipynb` contains the rotation-only experiments:
  supervised training from scratch, WFM initialization, temporal roles,
  trainable input/azimuth embeddings, correlation features, and accumulated yaw
  validation.
- `WFM_Radarize_Velocity.ipynb` is the smallest velocity-only lesson.
- `WFM_Radarize_All_Experiments.ipynb` is only the short historical result
  table; it is not the implementation notebook.

The two main notebooks are intentionally simple.  The longer model classes
are kept in `wfm_radarize_complete.py` and `wfm_radarize_rotation_temporal.py`
so the notebook cells can be read and rerun from top to bottom without hiding
the training logic in a package.

The notebook expects this folder layout. The notebooks find the parent folder
automatically, so the absolute Windows path does not need to be edited:

```text
Ahmed/
|-- course_project/
|-- Radarize dataset/data/all/*.npz
|-- radarize_ae/configs/main_0.yaml
`-- wavesfm/best_wavesfm_model.pth
```

## Install the small project dependencies

Install a CUDA-enabled PyTorch build first. Then run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r course_project/requirements.txt
```

The notebook prints the interpreter, PyTorch version, CUDA status, and GPU
name. If it prints `Device: cpu`, VS Code is using the wrong kernel or the CPU
build of PyTorch.

## What the main notebooks do

```text
inspect NPZ files
-> build sequence-level train/validation/test loaders
-> choose WFM initialization, random initialization, LP, FT2, or LoRA
-> train the task heads with separate velocity/rotation/mapping losses
-> select the best checkpoint using validation loss and early stopping
-> report task metrics on the untouched test split
-> export predictions, scan files, and TUM odometry files
-> optionally call the Radarize WSL Cartographer pipeline
```

The reference end-to-end local Cartographer result from the full research run
was:

```text
APE translation: 0.536424 m
RPE translation: 0.018708 m
APE rotation:    0.093553 rad
RPE rotation:    0.019788 rad
```

Those values use WFM for velocity and the official Radarize rotation and scan
blocks. They are not a complete WFM replacement. The simplified notebook must
be trained and exported before claiming a new reproduction of these values.

The notebook already contains the export cell.  The equivalent command from
the project root is:

```powershell
python export_wfm_radarize_complete.py `
  --checkpoint wfm_radarize_runs/course_ft2/best.pth `
  --output-root radarize_ae/output_main_0 `
  --prefix course_wfm_complete `
  --batch-size 64
```

The exporter writes model predictions, `*_scan/*.npz`, and
`*_odometry/*.txt`.  In WSL, `radarize_ae/tools/run_carto.py` converts those
files into bags, runs Cartographer, and calls `tools/eval_traj.py` for the
trajectory metrics.  ROS Noetic and Cartographer must be installed in WSL;
Windows Python alone cannot run those ROS commands.

## Research material

The many rotation, mapping, LoRA, FT2, and Cartographer ablations
remain in the parent project as research records. They are intentionally not
imported into this notebook. The paper and complete experiment history are in:

- `../WFM_Radarize_Revised.tex`
- `../radarize_ae/SLAM_COMPARISON.md`
- `../radarize_ae/PAPER_PROTOCOL_COMPARISON.md`
- `../wfm_radarize_runs/COMPLETE_REPLACEMENT_REPORT.md`
