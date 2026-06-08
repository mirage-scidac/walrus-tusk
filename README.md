# walrus-tusk

`walrus-tusk` is a domain-agnostic helper/adapter package that bridges researcher-friendly experiment YAML and Walrus training/runtime configuration.

It provides:

- config rendering utilities (render an effective Walrus YAML from a compact experiment spec),
- lightweight CLI entrypoints to run fine-tuning, rollout, and visualization orchestration,
- a model adapter and `WalrusPredictor` export utilities for downstream inference,
- reusable helpers for packaging and exporting models.

The package is intentionally domain-agnostic — domain-specific data conversion, schemas, and task losses should live in separate packages that depend on `walrus-tusk`.

## Citing
Please reach out to the authors if you use `walrus-tusk` in your research.
We plan to release the adapter in a soon-to-be-submitted manuscript, and we would appreciate your citation

## Installation

1. Clone this repository.
2. Create and activate a development conda environment:

```bash
conda create -n walrus-tusk python=3.11 jupyterlab ipykernel
conda activate walrus-tusk
```

3. Install optional runtime tools (ffmpeg for video rendering):

```bash
conda install -n walrus-tusk -c conda-forge ffmpeg imageio-ffmpeg
```

4. Install Walrus (the underlying model library) in the environment. If you have a local sibling checkout of `walrus` you can install it editable, otherwise install via your project's preferred source (git, PyPI, or internal registry):

```bash
# if you have a local checkout of walrus next to this repo
pip install -e ../walrus
# then install walrus-tusk itself
pip install -e .
```

Use an editable install for iterative development across dependent repositories.

## Running tests

Run the core test suite for the adapter layer:

```bash
conda run -n walrus-tusk python -m pytest -q tests/core
```

For domain-specific tests (data conversion, metrics, visualizers), run the test suite provided by the specialization package that depends on `walrus-tusk`.

## Config details
See [configs.md](./docs/configs.md) for detailed information about config architectures.


## Common CLI commands

Render an effective Walrus config from an experiment spec:

```bash
walrus-tusk render-config --config path/to/experiment.yaml
```

Generate a grid sweep as concrete configs plus a SLURM array script:

```bash
walrus-tusk make-sweep \
  --base-config path/to/experiment.yaml \
  --sweep-config path/to/hparam_sweep.yaml \
  --output-dir path/to/sweeps/my_sweep \
  --working-dir "$PWD"
```

Run the finetune orchestration (specialization packages commonly call into these entrypoints):

```bash
walrus-tusk finetune --config path/to/experiment.yaml
```

Run a rollout from a saved checkpoint/manifest:

```bash
walrus-tusk rollout --config path/to/experiment.yaml
```

Render a side-by-side rollout video from existing Walrus `ypred`/`yref` dumps.
The training manifest is enough to resolve `--visualization-field` when it
contains `variable_field_names`:

```bash
walrus-tusk render-rollout-video \
  --dump-dir outputs/run/viz/phase_field/full_trajectory_dumps \
  --manifest-path outputs/run/walrus_tusk_manifest.yaml \
  --output outputs/run/viz/phase_field/full_trajectory_dumps/damage_comparison.mp4 \
  --visualization-field damage \
  --image-output-dir outputs/run/viz/phase_field/full_trajectory_dumps/damage_frames
```

Export a trained checkpoint bundle for downstream inference:

```bash
walrus-tusk export-model --checkpoint-path <path> --manifest-path <manifest.yaml> --output-dir saved_models/my_model
```

## Python workflow API

The importable package name is `walrus_tusk` with an underscore. The public
Python workflow functions mirror the CLI, but keep arguments explicit:

```python
from pathlib import Path
from walrus_tusk import render_config, run_finetune, run_rollout

config_path = Path("path/to/experiment.yaml")

render_report = render_config(config_path=config_path)
finetune_report = run_finetune(config_path=config_path)

rollout_report = run_rollout(
    config_path=config_path,
    checkpoint_path_override="outputs/run/checkpoints/last",
    manifest_path_override="outputs/run/walrus_tusk_manifest.yaml",
    generate_visuals_override=True,
    rollout_visualization_format_override="mp4",
    visualization_field_override="damage",
)
```

Use the CLI for shell scripts, sweeps, and cluster jobs; use the Python API for
notebooks, application code, and custom orchestration.

Run inference from an HDF5 sample selected by index or ID:

```python
from walrus_tusk import DatasetSelector, WalrusPredictor, render_rollout_video

dataset = DatasetSelector.from_hdf5("data/valid_samples.h5")
sample = dataset.select(index=12, input_steps=2)
# Optionally anchor the context window on a specific frame:
# sample = dataset.select(index=12, input_steps=2, start_step=25)

model = WalrusPredictor.from_checkpoint(
    checkpoint_path="outputs/run/checkpoints/last",
    config_path="outputs/run/effective_config.yaml",
)
result = model.predict(sample)
damage = result["damage"]
result.create_visuals(output_dir="outputs/sample12", field="damage", formats=["mp4"])

# For existing dump artifacts, no model load is needed:
render_rollout_video(
    ypred_path="outputs/run/viz/phase_field/full_trajectory_dumps/ypred_dataset_valid_epoch1_rank0_0.npy",
    output_path="outputs/run/viz/phase_field/full_trajectory_dumps/damage_comparison.mp4",
    channel_index=0,
    image_output_dir="outputs/run/viz/phase_field/full_trajectory_dumps/damage_frames",
)
```

For nonstandard HDF5 files, pass a layout mapping or YAML file to
`DatasetSelector.from_hdf5(...)`. The selector reads available fields from the
file; `WalrusPredictor` uses the effective config to choose and order the fields
the model expects.

## Pretrained checkpoints

If your workflow needs a pretrained Walrus checkpoint, obtain it from the source your project uses (a model registry, Hugging Face repo, or an internal store). This repository includes a convenience script to fetch a checkpoint from a remote repository; adapt it for your environment if needed:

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

## Continuing training from a checkpoint

Use `model.resume_checkpoint_path` when you want to continue an existing
Walrus-Tusk/Walrus training run. This is different from
`model.walrus_checkpoint_path`, which is for starting from a pretrained
coalesced checkpoint such as `checkpoints/walrus.pt`.

A resumed training config should point at a Walrus checkpoint directory, usually
the `last` symlink under the previous run:

```yaml
model:
  resume_checkpoint_path: /path/to/outputs/<run>/<experiment>/checkpoints/last
  prioritize_resume: true

training:
  max_epochs: 5
```

Checkpoint directories contain `metadata.pt` and either `full_checkpoint.pt`
for local/DDP runs or distributed checkpoint metadata for sharded runs. Do not
point `resume_checkpoint_path` at `full_checkpoint.pt`; point it at the
directory that contains it.

`training.max_epochs` is the final target epoch, not the number of additional
epochs to run. For example, if `metadata.pt` records epoch 2 and you want three
more epochs, set `max_epochs: 5`.

For a true continuation with optimizer state and epoch counter, resume from the
same run's `checkpoints/last`. If you intentionally want to initialize weights
from an older `step_N` checkpoint as a fresh fine-tune, set
`resume_checkpoint_path` to that checkpoint directory and
`prioritize_resume: false`.

## Design note

Keep domain-specific code (data converters, field schemas, derived loss/metric implementations, and example notebooks) in separate repositories or packages that depend on `walrus-tusk`. That separation keeps the adapter small and reusable across different research projects.

## Contributing

For local development across dependent checkouts, prefer editable installs (`pip install -e`) for rapid iteration. When writing a new specialization package:

1. Create a separate repository or package that depends on `walrus-tusk`.
2. Provide example configs and a small demo dataset to validate the end-to-end workflow.
3. Add tests that exercise both the conversion and the rendered Walrus config produced by `walrus-tusk`.

---

This README focuses on the adapter responsibilities and general developer guidance. Domain-specific usage and examples live in the corresponding specialization repositories.
