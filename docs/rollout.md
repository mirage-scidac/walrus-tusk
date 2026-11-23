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

## Direct inference with `clean_rollout`

`clean_rollout` loads a trained checkpoint once and runs autoregressive inference without the
Walrus training loop, over one HDF5 trajectory or a directory of them.

For The Well-format data (the default, no `--layout-path`) it is training-faithful:

- each trajectory is loaded with Walrus' `MixedWellDataset`, built exactly as Walrus'
  datamodule builds its rollout-validation datasets (one dataset per file, because full-trajectory
  mode otherwise cuts every trajectory to the shortest one), so variable fields, constant fields
  and field-embedding slots match training. Constants
  listed in the effective config that the loader does not provide (for example scalars stored
  only as HDF5 root attributes) were not seen in training either; they are skipped and recorded
  in the manifest;
- the loop is Walrus' own `Trainer.rollout_model(..., train=False)` (RevIN statistics
  recomputed every step, `delta` or `full` prediction), inside autocast with the run's
  `trainer.amp_type` as in `Trainer.validation_loop`, with TF32 matmuls;
  `null` trainer settings in the effective config fall back to Walrus' defaults;
- trajectories are rolled out to their end unless `--num-rollout-steps` caps them;
- each trajectory is seeded from `--seed` and its file name, so stochastic layers (Walrus'
  patch jitter) do not depend on trajectory order, sharding or resumption.

```bash
walrus-tusk clean_rollout \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/data/valid \
  --output-path /path/to/rollout_output
```

Outputs, per trajectory `NNNN` (index in the sorted file list):
`ypred_<checkpoint>_sample_NNNN.npy` and `yref_<checkpoint>_sample_NNNN.npy`, float32 arrays
of shape `(1, T_out, *spatial, fields)`, and one `rollout_manifest.json` (software versions and
commits, config hash, settings, seeds, per-trajectory lengths and timing).

Options:

| Option | Effect |
|---|---|
| `--num-rollout-steps N` | cap each rollout at N steps (default: full trajectory) |
| `--shard-index i --num-shards n` | process trajectories with index `% n == i`; run one process per GPU; each shard writes `rollout_manifest_shard<i>of<n>.json` |
| `--skip-existing` | resume: skip trajectories whose outputs exist |
| `--seed S` | base seed (default 0) |
| `--precision P` | `config` (default: autocast as trained, `trainer.amp_type`), `fp32` (no autocast; TF32 matmuls), `bf16`, `fp16`. On A100 a bf16-trained Walrus checkpoint ran ~5x faster in `fp32` (0.66 vs 3.46 s/step) with predictions differing by ~1e-4 |
| `--video [--visualization-field F]` | also render an MP4 comparison per trajectory |
| `--dry-run` | check paths, config and field layout without loading the model |
| `--device` | `auto` (default), `cpu`, `cuda`, `cuda:1`, ... |

When `--output-path` is omitted, outputs go beside the run, in a directory named after the
checkpoint (e.g. `<run>/step_280/`).

Custom HDF5 layouts (`--layout-path`) use the generic `DatasetSelector` reader and always
render a video; `--input-steps` applies only there.

The Well rollout was adapted from `walrus-st`'s `clean_rollout` (2026-09-14).

## Exporting a model

Export a trained checkpoint bundle for downstream inference:

```bash
walrus-tusk export-model --checkpoint-path <path> --manifest-path <manifest.yaml> --output-dir saved_models/my_model
```
