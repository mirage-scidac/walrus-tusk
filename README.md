# Installation
1. clone the walrus-tusk repo
2. create a conda env `walrus-tusk` with python 3.11, the H.264 encoder, and notebook support:

```bash
conda create -n walrus-tusk python=3.11 ffmpeg imageio-ffmpeg jupyterlab ipykernel
```
3. activate conda env.
4. clone and install walrus from the sibling checkout: `pip install -e ../walrus/`
5. install walrus-tusk: `pip install -e .`

# Running tests

Use the `walrus-tusk` conda environment and the lightweight walrus-tusk test target:

```bash
conda run --no-capture-output -n walrus-tusk \
  python -m pytest -q tests/core tests/phase_field
```

Avoid plain full-repo `pytest` on laptop machines unless you explicitly want to
run the bundled upstream Walrus tests too; those can be slow and may require
heavier hardware/configuration than the local `walrus_local_tiny` checks.


# Pretrained checkpoint setup (required for Walrus finetuning)

When running the phase-field demo with `training.model_backend: walrus`, the run
will fail fast unless a pretrained checkpoint exists at
`model.walrus_checkpoint_path` (default: `./checkpoints/walrus.pt`).

From repository root, download a checkpoint with:

```bash
python scripts/download_walrus_checkpoint.py \
	--repo-id polymathic-ai/walrus \
	--filename <checkpoint-file-in-repo> \
	--checkpoint-dir checkpoints \
	--output-name walrus.pt
```

Notes:

- Current checkpoint filename: walrus.pt
- If `--filename` is omitted, auto-selection works only when exactly one
	checkpoint-like file exists in the repo.
- For gated/private repos, run `huggingface-cli login` first.
- The phase-field config that consumes this file is
	`experiments/260418/configs/phase_field_finetune_steel_horizontal.yaml`.


## Phase-Field Channel Format (Multi-Channel Physics)

The phase-field data path is schema-driven, then materialized into converted
HDF5 metadata and the rendered Walrus config.

Each converted dataset directory must include:

- `train_manifest.jsonl` and `valid_manifest.jsonl`
- `data/train/*.hdf5` and `data/valid/*.hdf5`

To train only on the later part of a trajectory, crop the trajectory during
data preparation:

```yaml
dataset:
  time_crop:
    start_index: 16
```

You can also use `start_time` for a physical-time threshold. If both
`start_index` and `start_time` are set, conversion starts at whichever point is
later. The applied crop is written to `summary.json` and each manifest entry.

Schema selection is explicit in the experiment config:

```yaml
dataset:
  channel_metadata:
    schema_path: src/walrus_tusk/phase_field/configs/schema/phase_field_schema.yaml
```

If `dataset.channel_metadata.schema_path` is missing, rendering/training fails
fast instead of guessing a default.

The schema file defines:

- variable channel names (`variable_field_names`)
- constant channel names (`constant_field_names`)
- how walrus-tusk fields are appended onto the Walrus base field index map

Rendered Walrus config (`effective_config.yaml`) receives the resolved map as:

```yaml
data:
  field_index_map_override:
    damage: 67
    g_c: 68
    ...
```

A good rule is:
- Reuse the existing schema when the same channel names mean the same physics and keep the same index mapping.
- Create a new schema when you add or remove channels, rename channels, change variable versus constant classification, or change channel meaning/units in a way that should not be silently mixed with old runs.
- Treat index stability as part of compatibility. If the mapping changes, use a new schema so checkpoints, manifests, and comparisons stay unambiguous.

Each converted HDF5 sample stores Well-style groups and metadata, including:

- time coordinates under `dimensions/time`
- variable channels under `t0_fields` (`t0_fields.attrs["field_names"]`)
- scalar simulation parameters under `scalars` (`scalars.attrs["field_names"]`)
- boundary condition metadata under `boundary_conditions`

This per-sample metadata is what Walrus uses to know which channels are present
in each sample. Channels not written into these `field_names` lists are not
loaded as model inputs.

Runtime breakdown behavior:

- Walrus flattens dataset metadata field names from each sample/dataset.
- Names are mapped to channel slots by `data.field_index_map_override`.
- Training/validation then operate only on the mapped, present channels.

The run manifest (`walrus_tusk_manifest.yaml`) stores provenance, including the
resolved field map and schema path used for the run.

Config rendering and precedence details are documented in
`docs/configs.md`.
That document is also the canonical reference for all supported experiment YAML keys; keep README examples short and put new config-surface documentation there.

Schema-driven channel extension workflow:

1. Update the schema file (`schema_path`) for new channel names and index mapping.
2. Ensure conversion writes those channels into HDF5 groups/`field_names`.
3. Re-run conversion.
4. Render config and verify `effective_config.yaml` contains expected
   `field_index_map_override` entries.

Conversion configuration:

- `dataset.derived_variable_channels` requests derived variable channels during
  conversion.
- Any requested derived channel must be implemented in
  `src/walrus_tusk/phase_field/conversion.py`.
- When both derived channels and explicit variable names are provided, they must
  match exactly (`["damage"] + derived_variable_channels`).

Walrus then consumes `field_indices` derived from this metadata and map, so no
extra model wrapper logic is required for additional channels.

## Recommended Validation Ladder

For local development on a laptop, keep the checks lightweight and progressively step up only when the previous layer is healthy:

1. Prepare a tiny converted cache with `--max-samples`.
2. Run the Walrus adapter dry run to validate config/schema/checkpoint wiring
   without instantiating the Walrus model.
3. Run the tiny local Walrus finetune config for a CPU-safe one-step execution	and artifact check.
4. Run real Walrus finetuning only on hardware that can support it.

If you are deciding between steps 2 and 3, prefer step 2 first. The dry run
checks the production Walrus handoff directly, while the tiny local run is
mainly for CPU-safe execution and artifact checks.

## Creating a Local Tiny Phase-Field Config

A local tiny config should bound multiprocessing and, when desired, the amount
of data sampled. If `training.max_samples` is omitted, walrus-tusk calculates the
Walrus train dataset length from the converted cache and passes that value to
Walrus as the epoch length. Set `training.max_samples` only when you want a
smaller deliberate cap for smoke tests. In constrained local/sandboxed
environments, `runtime.num_workers > 0` can also make PyTorch DataLoader worker
startup hang.

Use this pattern for CPU/local smoke tests:

```yaml
base_config: walrus_local_tiny

experiment:
  name: phase_field_steel_horizontal_local_tiny
  output_dir: ./outputs/phase_field_260429

dataset:
  dataset_id: phase_field_steel_horizontal_v1
  local_cache_dir: data/260429_small/cache
  channel_metadata:
    schema_path: src/walrus_tusk/phase_field/configs/schema/phase_field_schema.yaml

training:
  n_steps_input: 3
  n_steps_output: 1
  batch_size: 1
  grad_acc_steps: 1
  learning_rate: 1.0e-4
  max_epochs: 1
  max_rollout_steps: 2

runtime:
  distribution: local
  num_workers: 0
  seed: 0
  wandb: false
```

Guidelines:

- Omit `training.max_samples` to use the converted Walrus train dataset length
  as one epoch.
- Set `training.max_samples` to a value like `1` or `2` only for very small
  smoke tests, then remove it or increase it deliberately for real experiments.
- Set `runtime.num_workers: 0` unless you have verified that multiprocessing
  DataLoader workers work in your environment.
- Keep `runtime.distribution: local` for single-process debugging.
- Use `--max-train-steps N` for an extra temporary cap from the CLI; this also
  disables validation frequency for the capped diagnostic run.

Example diagnostic command:

```bash
MPLCONFIGDIR=/tmp/matplotlib-walrus-tusk conda run --no-capture-output -n walrus-tusk \
  python -u -m walrus_tusk.cli.run_finetune \
  --config experiments/260429/configs/phase_field_finetune_steel_horizontal_local_tiny.yaml \
  --max-train-steps 1
```

For full finetuning, start from a separate config and tune validation/rollout
settings and worker count only after the local tiny config completes cleanly.


# Running full finetune -> rollout -> visualize
```
conda activate walrus-tusk
python -m walrus_tusk.phase_field.cli.finetune \
  --config experiments/260418/configs/phase_field_finetune_steel_horizontal_local_tiny.yaml
```

Pipeline orchestration lives in the YAML:

```yaml
pipeline:
  dry_run: false
  run_post_train_rollout: false
  generate_rollout_visuals_after_train: true
  visualization_field: damage
  rollout_visualization_format: mp4  # one of: none, gif, mp4, both

inference:
  max_rollout_steps: 256
```

Walrus Trainer already runs final validation/test rollouts during fine-tuning.
For the usual no-duplication workflow, keep `run_post_train_rollout: false` and
set `generate_rollout_visuals_after_train: true`. The phase-field pipeline will
render movies from the rollout dumps already written by the training run.

Set `run_post_train_rollout: true` only when you intentionally want a separate
validation-mode rollout pass from the saved checkpoint. That second pass writes
under:

```text
<experiment-output>/<experiment-name>/rollout/viz/
```

The normal training-time rollout artifacts are written under:

```text
<experiment-output>/<experiment-name>/viz/
```

When `generate_rollout_visuals_after_train: true`, the walrus-tusk adapter also
sets `trainer.dump_prediction_to_disk: true` in the effective Walrus config so
the renderer has `.npy` prediction/reference dumps to read. This applies even
when the selected base config is the full `extended_config`.

For the no-duplication workflow, `training.max_rollout_steps` controls the
Trainer rollout horizon. `inference.max_rollout_steps` only affects the separate
post-train rollout path.

## Export and Use a Saved Model

For solver integration, export a trained checkpoint into a portable bundle:

```bash
conda run --no-capture-output -n walrus-tusk \
  python -m walrus_tusk.cli.export_model \
  --checkpoint-path outputs/.../checkpoints/last \
  --manifest-path outputs/.../walrus_tusk_manifest.yaml \
  --output-dir saved_models/phase_field_steel_horizontal
```

Then load the model from Python and call `predict`:

```python
from walrus_tusk import WalrusPredictor

predictor = WalrusPredictor.load_bundle(
    "saved_models/phase_field_steel_horizontal",
    device="cuda",
)

result = predictor.predict(
    input_fields=history,          # shape: B T ... C
    constant_fields=constants,     # shape: B ... C_const
    n_steps=256,
    return_fields=["damage"],
)
damage = result.fields["damage"]
```

Advanced integrations that already construct Walrus-format batches can call
`predict_batch(batch, n_steps=...)` directly.

## Re-render Rollout Videos After Training

When `trainer.dump_prediction_to_disk: true` is enabled, Walrus writes raw
rollout validation arrays under:

```text
<experiment-output>/<experiment-name>/viz/<dataset-name>/full_trajectory_dumps/
```

The phase-field pipeline enables this automatically when
`pipeline.generate_rollout_visuals_after_train: true`.

Those dumps can be re-rendered without rerunning training. For example:

```bash
conda run -n walrus-tusk python -m walrus_tusk.phase_field.cli.render_phase_field_video \
  --dump-dir outputs/phase_field_260429/phase_field_steel_horizontal_local_small_predictive/viz/phase_field_steel_horizontal_v1/full_trajectory_dumps \
  --output outputs/phase_field_260429/comparison_fast_large.mp4 \
  --fps 6 \
  --speed 1.5 \
  --fig-width 14 \
  --fig-height 4.5 \
  --dpi 180
```

Useful render controls:

- `--fps` sets base playback speed.
- `--speed` multiplies playback speed, so `--speed 2.0` is twice as fast.
- `--fig-width`, `--fig-height`, and `--dpi` control output resolution.
- `--start`, `--stop`, and `--stride` select which rollout frames to render.
- `--channel-index` selects a channel when the dump has multiple channels.
- Use `.gif` in `--output` to write a GIF instead of an MP4.

MP4 output needs an ImageIO ffmpeg backend. If MP4 rendering fails with
`Could not find a backend`, install it into the conda environment:

```bash
conda install -n walrus-tusk -c conda-forge imageio-ffmpeg ffmpeg
```

The older rollout NPZ visualizer also supports post-hoc size/playback controls:

```bash
conda run -n walrus-tusk python -m walrus_tusk.phase_field.cli.visualize_phase_field_rollout \
  --input-npz path/to/rollout.npz \
  --make-mp4 \
  --fps 8 \
  --fig-width 7 \
  --fig-height 5 \
  --dpi 180
```
