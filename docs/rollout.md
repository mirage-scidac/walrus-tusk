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

The manifest and effective config are found automatically next to the
checkpoint. Outputs go to a new dataset-labeled folder under the run unless you
pass `--output-dir`.

Common options:

- `--generate-rollout-visuals` renders prediction-vs-reference videos;
  `--rollout-visualization-format` picks `gif`, `mp4`, or `both`.
- `--visualization-field` selects the field to render. It defaults to the first
  variable field in the training manifest.
- `--max-rollout-steps` overrides the rollout length from the saved config
  (200 in the base config). Set it at least as long as your trajectories to
  roll out to the end.

```bash
walrus-tusk rollout \
  --checkpoint-path outputs/run/checkpoints/last \
  --dataset-path data/evaluation/run_001.h5 \
  --generate-rollout-visuals \
  --rollout-visualization-format both \
  --visualization-field <field> \
  --max-rollout-steps 1000
```

## Rendering videos from existing dumps

Walrus writes `ypred`/`yref` dumps to
`<run>/viz/<dataset>/full_trajectory_dumps/`. Render a side-by-side video from
them without rerunning the model. The training manifest resolves
`--visualization-field`; without it, the first variable field is rendered:

```bash
walrus-tusk render-rollout-video \
  --dump-dir outputs/run/viz/<dataset>/full_trajectory_dumps \
  --manifest-path outputs/run/walrus_tusk_manifest.yaml \
  --output outputs/run/viz/<dataset>/<field>_comparison.mp4 \
  --visualization-field <field> \
  --image-output-dir outputs/run/viz/<dataset>/<field>_frames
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

## Exporting a model

Export a trained checkpoint bundle for downstream inference:

```bash
walrus-tusk export-model --checkpoint-path <path> --manifest-path <manifest.yaml> --output-dir saved_models/my_model
```
