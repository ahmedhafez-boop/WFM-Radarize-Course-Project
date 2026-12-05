# Experiments

The notebooks are the main reproducible entry point. These folders keep the
larger research experiments separate from the teaching code.

```text
finetuning/        LP, FT2, LoRA, and full fine-tuning
rotation/          rotation ablations and validation
rotation/temporal/ temporal rotation and correlation tests
mapping/           mapping-head export
pipeline/          prediction export and SLAM hand-off
evaluation/        output and contract checks
analysis/          small analysis scripts
```

Run commands from the repository root. Each script adds the root and `src/`
to its Python path, so the paths used by the data and external repositories
remain the same.
