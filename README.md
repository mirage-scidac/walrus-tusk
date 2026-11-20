# walrus-tusk

<div align="center">
    <img src="assets/walrus-tusk_cartoon.jpeg" alt="Walrus schematic" width="600">
</div>

`walrus-tusk` is a domain-agnostic helper/adapter package that bridges researcher-friendly experiment YAML and Walrus training/runtime configuration.

It provides:

- config rendering utilities (render an effective Walrus YAML from a compact experiment spec),
- lightweight CLI entrypoints to run fine-tuning, rollout, and visualization orchestration,
- checkpoint-first Python rollout and inference helpers for downstream use,
- reusable helpers for packaging and exporting models.

The package is intentionally domain-agnostic — domain-specific data conversion, schemas, and task losses should live in separate packages that depend on `walrus-tusk`.

## Citing
A manuscript describing `walrus-tusk` is in preparation; citation details will be added here once the preprint is available.

## Installation

1. Clone this repository.
2. Create and activate a development conda environment:

```bash
conda create -n walrus-tusk python=3.11 jupyterlab ipykernel
conda activate walrus-tusk
```

3. Install runtime and analysis packages from `conda-forge`.

Use conda for compiled scientific packages (`numpy`, `pandas`, `scikit-learn`,
`umap-learn`) so they are ABI-compatible. This avoids errors such as
`ValueError: numpy.dtype size changed` when UMAP imports scikit-learn/pandas.

```bash
conda install -n walrus-tusk -c conda-forge \
  numpy pandas scikit-learn umap-learn h5py matplotlib \
  ffmpeg imageio-ffmpeg
```

4. Install Walrus (the underlying model library) at the tested commit
   [`73f2cf6`](https://github.com/PolymathicAI/walrus/commit/73f2cf6b4c5871c8f5434802725b55666c66b5ab), then install
   walrus-tusk itself:

```bash
git clone https://github.com/PolymathicAI/walrus.git ../walrus
git -C ../walrus checkout 73f2cf6b4c5871c8f5434802725b55666c66b5ab
pip install -e ../walrus
pip install -e .
```

Or, without a local checkout:

```bash
pip install "walrus @ git+https://github.com/PolymathicAI/walrus.git@73f2cf6b4c5871c8f5434802725b55666c66b5ab"
pip install -e .
```

Other Walrus versions may work but are untested.

Use an editable install for iterative development across dependent repositories.

If you are not using conda for the analysis stack, the package also exposes a
pip extra:

```bash
pip install -e ".[latent]"
```

Avoid mixing pip-installed and conda-installed copies of `numpy`, `pandas`,
`scikit-learn`, and `umap-learn` in the same environment. If an existing
environment shows a NumPy/pandas/sklearn binary incompatibility, repair it with:

```bash
conda activate walrus-tusk
pip uninstall -y numpy pandas scikit-learn scikit-learn-intelex umap-learn numba pynndescent
conda install -c conda-forge --update-deps --force-reinstall \
  numpy pandas scikit-learn umap-learn numba pynndescent
```

Check the latent analysis imports with:

```bash
python - <<'PY'
import numpy
import pandas
import sklearn
from umap import UMAP

print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("UMAP import ok", UMAP)
PY
```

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

Run the bundled laptop-friendly smoke test against the repository's small cache
under `tests/data`:

```bash
walrus-tusk finetune --config examples/generic/experiment_config.yaml --dry-run
```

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

### Experimental direct inference with `clean_rollout`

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


### Latent extraction and analysis

`walrus-tusk` can extract pooled processor latents from a saved checkpoint
without retraining. The extractor hooks the final Walrus processor block,
spatially mean-pools the processor output before decoding, and writes a single
standalone `.npz` file per config. Downstream plotting and probing commands
consume only that `.npz` file.

Extract embeddings:

```bash
walrus-tusk extract-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid_or_test_trajectories \
  --output-path /path/to/latents/config_name.npz \
  --config-id config_name \
  --device cuda
```

Extraction writes resumable partial `.npz` files as it goes. By default it
saves after every 5 completed trajectories and resumes from `--output-path` if
the command is restarted:

```bash
walrus-tusk extract-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid_or_test_trajectories \
  --output-path /path/to/latents/config_name.npz \
  --config-id config_name \
  --save-every-trajectories 5
```

Pass `--no-resume` to overwrite an existing output file instead of appending
missing trajectories.

The `.npz` contains `trajectory_id`, `timestep`, `embedding`, metadata, and
cheap per-field summaries: `<field>_mean` and `<field>_max` for each reference
field, `<field>_mean` for constant fields, and `<field>_mae`, `<field>_rmse`, and
`<field>_max_abs_error` for predicted fields. Domain-specific columns come from
`--custom-metric` (see below). The metadata also records provenance: the
walrus-tusk and Walrus versions and git commits used for extraction.

By default, latent extraction also records the latent state induced by ground
truth context:

```bash
walrus-tusk extract-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid_or_test_trajectories \
  --output-path /path/to/latents/config_name_teacher_forced.npz \
  --config-id config_name \
  --device cuda
```

This writes both `autoregressive` and `teacher_forced` rows in the
`embedding_kind` column. The teacher-forced embedding is produced by giving the
model the ground-truth input window for each one-step prediction. The file also
gets quantitative distance columns:

- `paired_latent_l2`: L2 distance between the autoregressive embedding and the
  matching teacher-forced embedding at the same trajectory/timestep.
- `latent_l2_to_teacher`: the same distance for autoregressive rows and `0` for
  teacher-forced rows.

To skip the teacher-forced pass and write rollout-context rows only, pass
`--exclude-teacher-forced`.

Plot the visual comparison and color by the latent-space distance:

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/config_name_teacher_forced.npz \
  --output-dir /path/to/latent_plots \
  --format pdf \
  --max-trajectory-length 100
```

When both embedding kinds are present, projection plotting also writes
`latent_pca_embedding_kind.pdf` and, if UMAP is enabled,
`latent_umap_embedding_kind.pdf`. Those figures show where rollout-context
latents and ground-truth-context latents land in the same projected space. It
also writes `latent_pca_paired_latent_l2.pdf` and, if UMAP is enabled,
`latent_umap_paired_latent_l2.pdf`.

#### Optional events

Plotting works without any domain knowledge. If your project has a meaningful
transition (an onset, a failure, a phase change), describe it once in a small
YAML file and pass it with `--event-spec`. The event is the first timestep in
each trajectory where `column op threshold`, located on autoregressive rows:

```yaml
# onset_event.yaml
column: onset_signal      # any per-timestep numeric column in the .npz
threshold: 0.02
op: ">"                   # ">" (default) or ">="
label: onset              # legend and axis text
slug: onset               # used in output filenames
# optional: pre_label, post_label, embedding_kind
```

The column usually comes from a `--custom-metric` at extraction. With an event:

- `plot-latent-projection` also writes `latent_pca_<slug>.pdf` (and the UMAP
  version), splitting points into pre/post stages, and marks the stages and the
  event point (a star on `--highlight-trajectory`) in the manuscript figures.
- `plot-latent-velocity --output-dir` aligns trajectories at the event and adds a
  post-event window summary.
- `plot-latent-teacher-drift` aligns trajectories at the event.

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/config_name_teacher_forced.npz \
  --output-dir /path/to/latent_plots \
  --event-spec onset_event.yaml
```

In Python, pass `event=walrus_tusk.EventSpec(...)` or
`event=walrus_tusk.load_event_spec("onset_event.yaml")` to the plotting
functions.

> [!NOTE]
> `--crack-init-delta-cutoff` and `--align-to-crack-init` are deprecated. They
> still work (hidden from `--help`, with a warning) and map to a crack-init event
> on `delta_d_max`. Files containing `delta_d_max` also fall back to that event
> when no `--event-spec` is given. Use an event spec instead; this compatibility
> will be removed in a future release.

Two plotting options control paired latent files:

- `--embedding-kind` controls which rows are plotted in trajectory, timestep,
  and physical-color plots. The default is `autoregressive`, so those plots show
  rollout-context points. Use `--embedding-kind teacher_forced` to plot only
  ground-truth-context points, or `--embedding-kind all` to plot both row types
  in those plots.
- `--projection-fit-kind` controls which rows are used to fit the PCA/UMAP
  coordinate system. The selected/plotted rows from `--embedding-kind` are then
  transformed into that fitted coordinate system. The default is `auto`, which
  fits on `teacher_forced` rows when a file contains both kinds; otherwise it
  fits on all available rows.
- `--max-trajectory-length` caps each trajectory stream before fitting and
  plotting projections. For paired files, autoregressive and teacher-forced
  streams are capped separately.

In other words, `--embedding-kind` is a row filter for what appears in the
figure, while `--projection-fit-kind` defines the 2D map those rows are placed
into. The `latent_*_embedding_kind.pdf` comparison plot is the exception: when
both row types are present, it always shows both `autoregressive` and
`teacher_forced` rows so their markers can be compared directly. To reproduce
an older rollout-only projection from a teacher-forced file, filter to
autoregressive rows and fit on those rows:

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/config_name_teacher_forced.npz \
  --output-dir /path/to/latent_plots_autoregressive \
  --embedding-kind autoregressive \
  --projection-fit-kind autoregressive \
  --random-state 0 \
  --format pdf
```

To intentionally fit PCA/UMAP on all rows together, pass
`--projection-fit-kind all`.

You can compute custom per-timestep losses during extraction by passing a
standalone Python callable. Save a file such as `custom_latent_metrics.py`:

```python
import numpy as np


def damage_mse(*, predicted_fields, reference_fields, sample, steps, trajectory_path):
    pred = predicted_fields["damage"].detach().cpu().numpy()[:, :steps]
    ref = np.asarray(reference_fields["damage"], dtype=np.float32)[:, :steps]
    err = pred - ref
    mse = np.mean(err * err, axis=tuple(range(2, err.ndim)))[0]
    return {"damage_mse_custom": mse}
```

Then include it in extraction:

```bash
walrus-tusk extract-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid_or_test_trajectories \
  --output-path /path/to/latents/config_name.npz \
  --config-id config_name \
  --custom-metric ./custom_latent_metrics.py:damage_mse
```

The callable receives keyword arguments `predicted_fields`, `reference_fields`,
`sample`, `steps`, and `trajectory_path`. Return a mapping from column name to
either a scalar or one value per extracted timestep. The returned columns can be
used anywhere a physical column can be used.

List available plottable/probe columns before choosing a color or target:

```bash
walrus-tusk inspect-latents /path/to/latents/config_name.npz
```

If you already computed a custom per-timestep loss outside `walrus-tusk`, merge
it into the latent file before plotting. The CSV must contain columns that
identify the latent row, usually `trajectory_id` and `timestep`, plus one
numeric value column:

```csv
trajectory_id,timestep,my_custom_loss
sample_0000000,2,0.012
sample_0000000,3,0.019
sample_0000001,2,0.008
```

Add that column to a copy of the embeddings file:

```bash
walrus-tusk add-latent-column \
  --input /path/to/latents/config_name.npz \
  --csv /path/to/custom_loss.csv \
  --output /path/to/latents/config_name_with_loss.npz \
  --value-column my_custom_loss \
  --output-column my_custom_loss
```

Then color the latent projection by the custom loss:

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/config_name_with_loss.npz \
  --output-dir /path/to/latent_plots \
  --physical-column my_custom_loss \
  --format pdf
```

Project embeddings to 2D with PCA, and UMAP when `umap-learn` is installed
(pass `--no-umap` for PCA only). `--physical-column` can be repeated; without
it, only `paired_latent_l2` is used for physical coloring when present:

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/M_d.npz \
  /path/to/latents/M_du.npz \
  --output-dir /path/to/latent_plots \
  --physical-column g_c_mean \
  --physical-column damage_mae \
  --format pdf
```

Fit simple trajectory-split probes from the raw embeddings to physical targets:

```bash
walrus-tusk probe-latent-decodability \
  /path/to/latents/M_d.npz \
  /path/to/latents/M_du.npz \
  --output-csv /path/to/latent_probe.csv \
  --continuous-target damage_max \
  --initiation-column damage_max \
  --initiation-threshold 0.95
```

`--continuous-target` is required. The binary initiation probe is explicit: pass
both `--initiation-column` and `--initiation-threshold`. If your project provides a domain-specific
initiation-time definition, add that label as a column to the embeddings file
or use the matching physical summary/threshold. Without those flags, the
command reports only continuous-target R².

Plot latent step-to-step velocity:

```bash
walrus-tusk plot-latent-velocity \
  /path/to/latents/M_d.npz \
  --output /path/to/latent_velocity.png \
  --max-trajectories 4 \
  --initiation-column damage_max \
  --initiation-threshold 0.95
```

For model comparisons, write the velocity plot collection. With an event spec,
trajectories are aligned at the event:

```bash
walrus-tusk plot-latent-velocity \
  /path/to/latents/M_d.npz \
  /path/to/latents/M_du.npz \
  /path/to/latents/M_extra.npz \
  --output-dir /path/to/latent_velocity_plots \
  --event-spec onset_event.yaml \
  --max-trajectory-length 100 \
  --spread std \
  --window-start 20 \
  --window-end 40
```

The collection writes `latent_velocity_since_<slug>.pdf` with all models on the
same axes, `latent_velocity_spaghetti_since_<slug>.pdf` with one faint line per
trajectory, and `latent_velocity_window_summary.pdf` summarizing the requested
post-event window. Without an event the first two are written unaligned as
`latent_velocity.pdf` and `latent_velocity_spaghetti.pdf`. Use `--spread minmax`
for an envelope instead of mean ± 1 SD. With an event,
`--max-trajectory-length` caps the plotted window after the event.

Plot autoregressive latent drift from the matching teacher-forced latent state:

```bash
walrus-tusk plot-latent-teacher-drift \
  /path/to/latents/M_d.npz \
  /path/to/latents/M_du.npz \
  --output-dir /path/to/latent_teacher_drift \
  --event-spec onset_event.yaml \
  --normalization teacher-step \
  --time-axis timesteps \
  --max-trajectory-length 100 \
  --window-start 20 \
  --window-end 40
```

This command filters to `embedding_kind == autoregressive` and uses
`latent_l2_to_teacher` as the drift signal. `--time-axis fraction` (the default)
rescales each trajectory so 0 is the event (or the first timestep without an
event) and 1 is its final timestep; `--time-axis timesteps` uses timesteps since
the event (or raw timesteps). `--window-start/--window-end` are in `--time-axis`
units. It writes, with `<since>` = `_since_<slug>` when an event is given and
`<frac>` = `_fraction` for the fraction axis:

- `latent_teacher_drift<since><frac>.pdf`: mean drift with a spread band.
- `latent_teacher_drift_spaghetti<frac>.pdf`: one faint line per trajectory.
- `latent_teacher_drift_window_summary<frac>.pdf`: per-trajectory mean drift over
  the requested window.
- `latent_teacher_drift<since><frac>_raw.pdf`: raw drift diagnostic when a
  normalized plot is requested.

Use `--normalization raw` only when comparing embedding spaces with similar
dimensions and activation scales. `--normalization teacher-norm` divides by the
matching teacher-forced embedding norm. The default,
`--normalization teacher-step`, divides by each trajectory's average
teacher-forced latent step size, making cross-config comparisons less sensitive
to embedding scale. `--max-trajectory-length` (with `--time-axis timesteps`)
caps the post-event window included in the drift curves.

The bundled local demo can exercise the full workflow after running
`examples/demo/main.sh`:

```bash
walrus-tusk extract-latents \
  --checkpoint-path examples/demo/outputs/demo/checkpoints/step_10 \
  --effective-config-path examples/demo/outputs/demo/effective_config.yaml \
  --dataset-path tests/data/train \
  --output-path examples/demo/outputs/demo/latents/demo_step10_full.npz \
  --config-id demo_step10 \
  --device cpu

walrus-tusk plot-latent-projection \
  examples/demo/outputs/demo/latents/demo_step10_full.npz \
  --output-dir examples/demo/outputs/demo/latent_plots \
  --physical-column g_c_mean \
  --no-umap \
  --format pdf

walrus-tusk probe-latent-decodability \
  examples/demo/outputs/demo/latents/demo_step10_full.npz \
  --output-csv examples/demo/outputs/demo/latent_probe/demo_step10_probe.csv \
  --continuous-target damage_max \
  --initiation-column damage_max \
  --initiation-threshold 0.95 \
  --test-fraction 0.5

walrus-tusk plot-latent-velocity \
  examples/demo/outputs/demo/latents/demo_step10_full.npz \
  --output examples/demo/outputs/demo/latent_velocity/demo_step10_velocity.png \
  --max-trajectories 2 \
  --initiation-column damage_max \
  --initiation-threshold 0.95
```


## Python workflow API

The importable package name is `walrus_tusk` with an underscore. The public
Python rollout API is checkpoint-first:

- `rollout(...)` is the rollout entrypoint.

For direct rollout from saved training artifacts, prefer the checkpoint-first
API:

```python
from walrus_tusk import rollout

rollout_report = rollout(
    checkpoint_path="outputs/run/checkpoints/last",
    dataset_path="data/evaluation/run_001.h5",
    dataset_id="active_matter_eval",
    generate_visualizations=True,
    visualization_formats={"mp4"},
    visualization_field="damage",
)
```

`checkpoint_path` may point to either the checkpoint directory or
`full_checkpoint.pt`. In the common case you do not need to pass
`manifest_path` or `effective_config_path`: walrus-tusk normalizes the
checkpoint path, finds the first `walrus_tusk_manifest.*` while walking upward,
and resolves `effective_config.yaml` relative to that manifest. This works best
when checkpoints, manifests, and configs stay together in the same run
directory. If you pass a checkpoint directory, walrus-tusk uses that directory
as-is; it does not automatically search for or switch to a "best" checkpoint.
Rollout continues to use Walrus's validation pipeline under the hood;
walrus-tusk just patches the saved Walrus config with rollout-only overrides
such as `dataset_path`, `dataset_id`, `well_base_path`, output location, and
visualization settings. If you omit `output_dir`, walrus-tusk creates a fresh
dataset-labeled rollout subdirectory so repeated rollouts do not share the same
output tree.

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

If you want Walrus validation-style rollout from a saved training run, use
`rollout(...)`. If you want sample-level inference on your
own HDF5 data, use `DatasetSelector` plus `WalrusPredictor`.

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

## Autoregressive (pushforward) training

Walrus is normally trained with full teacher forcing: every context frame fed
to the model during training is ground truth, even though at inference the
model has to condition on its own earlier predictions once it starts rolling
out autoregressively. `PushforwardTrainer`
(`walrus_tusk.core.pushforward_trainer`) narrows that train/inference gap by
replacing the trailing frames of the training context with the model's own
chained, detached predictions before the normal training forward/backward
pass runs — the "pushforward trick" (Brandstetter, Worrall & Welling,
*Message Passing Neural PDE Solvers*, ICLR 2022).

Mechanically, for a sample with `n_steps_input` ground-truth frames `s1..sN`
and a held-out target `s(N+1)`:

1. Seed a context with the first `N - K` true frames.
2. Run the model (`torch.no_grad()`, eval mode) on that context to predict
   the next frame, append it to the context, and repeat `K` times total —
   each step sees one more (now partly self-generated) frame of context than
   the last.
3. Run the normal training forward/backward pass on the resulting `N`-frame
   window (`N - K` true frames followed by `K` chained predictions), against
   the unchanged true target `s(N+1)`.

Because the generator chain runs under `torch.no_grad()`, gradients flow only
through the final training forward pass — the memory/compute cost is the same
single-window backward pass as ordinary training, plus `K` cheap extra
forward passes.

This lives entirely in `walrus-tusk`: it subclasses `walrus.trainer.Trainer`
and overrides only `rollout_model`, reusing Walrus's own (already-correct)
eval-mode rollout logic to generate the pseudo-frames. No changes to the
`walrus` package or to the dataset/`n_steps_input` are required.

### Enabling it

Point the trainer `_target_` at `PushforwardTrainer` via `walrus_overrides`
in your experiment YAML, alongside the pushforward knobs:

```yaml
walrus_overrides:
  trainer:
    _target_: walrus_tusk.core.pushforward_trainer.PushforwardTrainer
    pushforward_enabled: true
    pushforward_rate: 1.0       # probability per batch that pushforward is applied
    pushforward_steps: 1        # number of trailing context frames replaced with chained predictions
```

`pushforward_steps` accepts either a fixed int or a `[min, max]` range, in
which case a fresh value is sampled uniformly per batch:

```yaml
    pushforward_steps: [1, 3]
```

`pushforward_steps: 1` (with `n_steps_input: 8`) is the original single-frame
pushforward: a 7-true-frame context predicts the 8th frame, which then stands
in for that context position. `pushforward_steps: 2` matches a "6 true frames
+ 2 chained predictions" scheme. Any `K < n_steps_input` works without
changing `n_steps_input`/`n_steps_output` or the dataset — the extra
predicted frames replace earlier *context* positions, never the held-out
training target, so the final-position supervision is always a genuine
forecast, never circular.

### Known trade-off

Walrus's normal training loss is dense: a single forward pass already
supervises every context-length prefix of the window (length 2 through
`n_steps_input`) simultaneously, because of causal time-attention. With
pushforward enabled, the position immediately preceding each newly-introduced
pseudo-frame has that pseudo-frame itself as its target (the model matching
its own earlier guess) rather than the true frame — a minor redundant loss
term per pushforward step. This is accepted as-is for now; see
[`walrus_tusk/core/pushforward_trainer.py`](./src/walrus_tusk/core/pushforward_trainer.py)
for the full design notes.

Run the unit tests for this feature with:

```bash
conda run -n walrus-tusk python -m pytest -q tests/core/test_pushforward_trainer.py
```

## Design note

Keep domain-specific code (data converters, field schemas, derived loss/metric implementations, and example notebooks) in separate repositories or packages that depend on `walrus-tusk`. That separation keeps the adapter small and reusable across different research projects.

## Contributing

For local development across dependent checkouts, prefer editable installs (`pip install -e`) for rapid iteration. When writing a new specialization package:

1. Create a separate repository or package that depends on `walrus-tusk`.
2. Provide example configs and a small demo dataset to validate the end-to-end workflow.
3. Add tests that exercise both the conversion and the rendered Walrus config produced by `walrus-tusk`.

## License

`walrus-tusk` is released under the MIT License; see [LICENSE](LICENSE). The base
Walrus configuration in `src/walrus_tusk/core/configs/base/` is adapted from
[Walrus](https://github.com/PolymathicAI/walrus) (MIT License, Copyright (c) 2024
Polymathic AI).

---

This README focuses on the adapter responsibilities and general developer guidance. Domain-specific usage and examples live in the corresponding specialization repositories.
