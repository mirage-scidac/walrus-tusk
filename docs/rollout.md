# Rollout and visualization

Run autoregressive rollouts from a trained checkpoint, render comparison
videos, and export models. For the Python equivalents, see
[python_api.md](python_api.md).

## Rollout from a checkpoint

Run a rollout from a saved checkpoint and an evaluation dataset:

```bash
walrus-tusk rollout \
  --checkpoint-path outputs/run/checkpoints/last \
  --dataset-path data/evaluation/run_001.h5
```

Example call with more of the settings, including the flag to generate rollout visual, which field to use, and setting max-rollout-steps to a value that doesn't limit the progression:
```bash
walrus-tusk rollout \
  --checkpoint-path ./experiments/checkpoints/best/ \
  --dataset-path ./data/file.hdf5 \
  --generate-rollout-visuals \
  --rollout-visualization-format both \
  --visualization-field latent_000 \
  --max-rollout-steps 1000
```

Render a side-by-side rollout video from existing Walrus `ypred`/`yref` dumps.
The training manifest is enough to resolve `--visualization-field` when it
contains `variable_field_names`. When `--visualization-field` is omitted,
rollout commands render the first variable field:

```bash
walrus-tusk render-rollout-video \
  --dump-dir outputs/run/viz/phase_field/full_trajectory_dumps \
  --manifest-path outputs/run/walrus_tusk_manifest.yaml \
  --output outputs/run/viz/phase_field/full_trajectory_dumps/damage_comparison.mp4 \
  --visualization-field damage \
  --image-output-dir outputs/run/viz/phase_field/full_trajectory_dumps/damage_frames
```

## Experimental direct inference with `clean_rollout`

> [!WARNING]
> `clean_rollout` is still under development and testing. Use the existing
> `rollout` command as the fallback for walrus-style validation.

`clean_rollout` loads a trained model once and runs direct autoregressive
inference without entering the Walrus training or validation loop. It accepts
either one HDF5 trajectory or a directory of trajectories, limits each rollout
to the available ground-truth frames, writes checkpoint- and sample-labelled
`ypred`/`yref` NumPy files, renders an MP4 comparison, and reports timing for
model loading and each processing phase.

Run with the default output location and automatic device selection:

```bash
walrus-tusk clean_rollout \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/trajectory_or_directory \
  --num-rollout-steps 100
```

Specify an output directory and device explicitly:

```bash
walrus-tusk clean_rollout \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/trajectory_or_directory \
  --num-rollout-steps 100 \
  --output-path /path/to/rollout_output \
  --device cuda
```

When `--output-path` is omitted, outputs are written beside the checkpoint run
under `rollout_<timestamp>/`.

Export a trained checkpoint bundle for downstream inference:

```bash
walrus-tusk export-model --checkpoint-path <path> --manifest-path <manifest.yaml> --output-dir saved_models/my_model
```
