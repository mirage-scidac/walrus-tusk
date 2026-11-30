# Latent extraction and analysis

Extract processor latents from a trained checkpoint and visualize, probe, and
compare them across models.

A typical workflow:

1. [Extract](#extracting-latents) latents to one `.npz` file per model.
2. [Inspect](#inspecting-columns) the columns available for coloring and probing.
3. Plot [2D projections](#projection-plots), [latent velocity](#latent-velocity),
   or [drift from the teacher-forced state](#drift-from-the-teacher-forced-state).
4. Optionally add [domain columns](#custom-columns) and an
   [event](#events-optional) such as an onset, then
   [probe](#linear-probes) what the latents encode.

## Extracting latents

`walrus-tusk` can extract pooled processor latents from a saved checkpoint
without retraining. The extractor hooks the final Walrus processor block,
spatially mean-pools the processor output before decoding, and writes a single
standalone `.npz` file per config. Downstream plotting and probing commands
consume only that `.npz` file.

```bash
walrus-tusk extract-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid_or_test_trajectories \
  --output-path /path/to/latents/config_name.npz \
  --config-id config_name \
  --device cuda
```

By default, extraction records two latents per timestep in the `embedding_kind`
column:

- `autoregressive`: the latent during the model's own rollout.
- `teacher_forced`: the latent when the model is given the ground-truth input
  window for each one-step prediction.

The file also gets quantitative distance columns:

- `paired_latent_l2`: L2 distance between the autoregressive embedding and the
  matching teacher-forced embedding at the same trajectory/timestep.
- `latent_l2_to_teacher`: the same distance for autoregressive rows and `0` for
  teacher-forced rows.

To skip the teacher-forced pass and write rollout-context rows only, pass
`--exclude-teacher-forced`.

Extraction writes resumable partial `.npz` files as it goes. It saves after
every `--save-every-trajectories` completed trajectories (default 5) and
resumes from `--output-path` if the command is restarted. Pass `--no-resume` to
overwrite an existing output file instead of appending missing trajectories.

The `.npz` contains `trajectory_id`, `timestep`, `embedding`, metadata, and
cheap per-field summaries: `<field>_mean` and `<field>_max` for each reference
field, `<field>_mean` for constant fields, and `<field>_mae`, `<field>_rmse`, and
`<field>_max_abs_error` for predicted fields. Domain-specific columns come from
`--custom-metric` (see [Custom columns](#custom-columns)). The metadata also
records provenance: the walrus-tusk and Walrus versions and git commits used for
extraction.

### The Well-format data: same inputs as training

For The Well-format files (a `t0_fields` group; no `--layout-path`), extraction runs
the same training-faithful rollout as `clean_rollout`: each trajectory is loaded with
Walrus' `MixedWellDataset` (built as Walrus' rollout-validation datasets), and the rollout
is Walrus' own `Trainer.rollout_model`, so fields, constants, field-embedding slots (including
Walrus' zero padding of 2D vector fields to three components) and normalization match
training. Teacher-forced rows repeat each step from the true preceding frames. The same
checks apply (variable fields, constants against the config and the training split), each
trajectory is seeded from `--seed` and its file name, and `--precision` selects autocast
(`config`, `fp32`, `bf16`, `fp16`). `<field>_mean` columns for constants cover the constants
the loader provides, which are the ones the model received. The metadata records
`engine` and the rollout settings; an output written by the earlier reader is not resumed.

walrus-tusk's earlier reader for these files was retired on 2026-11-23: it fed constants that
Walrus never loads (for example HDF5 root attributes), did not pad 2D vector fields, and took
field slots from `field_index_map_override`, so its latents did not match training. Custom
(non-Well) layouts still use the generic `DatasetSelector` reader with `--layout-path`.

## Per-block activations

`extract-all-latents` stores the unpooled output of the temporal (`time_mixing`) and spatial
(`space_mixing`) stage of every processor block, at every rollout step, in one HDF5 file per
trajectory (`frames/timestep_<t>/processor/block_<i>/{temporal,spatial}`); with
`--include-teacher-forced` it also stores the teacher-forced activations under
`teacher_forced/frames`. Files are large (tens of GB for a 1k-step 128x128 trajectory);
`--only-last` keeps only the last context time position, and `--max-rollout-frames` caps the
rollout. Activations keep the inference dtype, so use `--precision fp32` for bf16-trained runs.

```bash
walrus-tusk extract-all-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid/sample_0000001.hdf5 \
  --output-dir /path/to/activations \
  --include-teacher-forced --precision fp32 --device cuda
```

The Well-format data takes the same Walrus path as `extract-latents` (files have
`format_version` 3 and an `engine` attribute; `constant_field_names` lists the constants the
model received). The output directory must not be inside the dataset directory. Written by
Lohith Kanduku; added to walrus-tusk and ported to the Walrus path on 2026-11-23.

## Inspecting columns

List available plottable/probe columns before choosing a color or target:

```bash
walrus-tusk inspect-latents /path/to/latents/config_name.npz
```

## Projection plots

Project embeddings to 2D with PCA, and UMAP when `umap-learn` is installed
(pass `--no-umap` for PCA only). Pass several files to compare models.
`--physical-column` can be repeated; without it, only `paired_latent_l2` is
used for physical coloring when present:

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/model_a.npz \
  /path/to/latents/model_b.npz \
  --output-dir /path/to/latent_plots \
  --physical-column <field>_mean \
  --physical-column <field>_mae \
  --max-trajectory-length 100 \
  --format pdf
```

When both embedding kinds are present, projection plotting also writes
`latent_pca_embedding_kind.pdf` and, if UMAP is enabled,
`latent_umap_embedding_kind.pdf`. Those figures show where rollout-context
latents and ground-truth-context latents land in the same projected space. It
also writes `latent_pca_paired_latent_l2.pdf` and, if UMAP is enabled,
`latent_umap_paired_latent_l2.pdf`.

Three options control files with both embedding kinds:

- `--embedding-kind` controls which rows are plotted in trajectory, timestep,
  and physical-color plots. The default is `autoregressive`, so those plots show
  rollout-context points. Use `--embedding-kind teacher_forced` to plot only
  ground-truth-context points, or `--embedding-kind all` to plot both row types
  in those plots.
- `--projection-fit-kind` controls which rows are used to fit the PCA/UMAP
  coordinate system. The selected/plotted rows from `--embedding-kind` are then
  transformed into that fitted coordinate system. The default is `auto`, which
  fits on `teacher_forced` rows when a file contains both kinds; otherwise it
  fits on all available rows. Pass `all` to fit on all rows together.
- `--max-trajectory-length` caps each trajectory stream before fitting and
  plotting projections. For paired files, autoregressive and teacher-forced
  streams are capped separately.

In other words, `--embedding-kind` is a row filter for what appears in the
figure, while `--projection-fit-kind` defines the 2D map those rows are placed
into. The `latent_*_embedding_kind.pdf` comparison plot is the exception: when
both row types are present, it always shows both `autoregressive` and
`teacher_forced` rows so their markers can be compared directly. To reproduce
an older rollout-only projection from a paired file, filter to autoregressive
rows and fit on those rows:

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/config_name.npz \
  --output-dir /path/to/latent_plots_autoregressive \
  --embedding-kind autoregressive \
  --projection-fit-kind autoregressive \
  --random-state 0 \
  --format pdf
```

## Latent velocity

Plot latent step-to-step velocity for one model:

```bash
walrus-tusk plot-latent-velocity \
  /path/to/latents/model_a.npz \
  --output /path/to/latent_velocity.png \
  --max-trajectories 4
```

For model comparisons, write the velocity plot collection with `--output-dir`:

```bash
walrus-tusk plot-latent-velocity \
  /path/to/latents/model_a.npz \
  /path/to/latents/model_b.npz \
  --output-dir /path/to/latent_velocity_plots \
  --max-trajectory-length 100 \
  --spread std
```

The collection writes `latent_velocity.pdf` with all models on the same axes and
`latent_velocity_spaghetti.pdf` with one faint line per trajectory. Use
`--spread minmax` for an envelope instead of mean ± 1 SD. With an
[event](#events-optional), trajectories are aligned at the event, the files are
named `latent_velocity_since_<slug>.pdf` and
`latent_velocity_spaghetti_since_<slug>.pdf`, `--max-trajectory-length` caps the
plotted window after the event, and `latent_velocity_window_summary.pdf`
summarizes the post-event window from `--window-start` to `--window-end`.

## Drift from the teacher-forced state

Plot how far each autoregressive latent drifts from the matching teacher-forced
latent:

```bash
walrus-tusk plot-latent-teacher-drift \
  /path/to/latents/model_a.npz \
  /path/to/latents/model_b.npz \
  --output-dir /path/to/latent_teacher_drift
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

## Events (optional)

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

The column usually comes from a [`--custom-metric`](#custom-columns) at
extraction. With an event:

- `plot-latent-projection` also writes `latent_pca_<slug>.pdf` (and the UMAP
  version), splitting points into pre/post stages, and marks the stages and the
  event point (a star on `--highlight-trajectory`) in the manuscript figures.
- `plot-latent-velocity --output-dir` aligns trajectories at the event and adds a
  post-event window summary.
- `plot-latent-teacher-drift` aligns trajectories at the event.

```bash
walrus-tusk plot-latent-projection \
  /path/to/latents/config_name.npz \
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

## Custom columns

### During extraction

You can compute custom per-timestep losses during extraction by passing a
standalone Python callable. Save a file such as `custom_latent_metrics.py`
(replace `my_field` with one of your predicted fields):

```python
import numpy as np

def my_field_mse(*, predicted_fields, reference_fields, sample, steps, trajectory_path):
    pred = predicted_fields["my_field"].detach().cpu().numpy()[:, :steps]
    ref = np.asarray(reference_fields["my_field"], dtype=np.float32)[:, :steps]
    err = pred - ref
    mse = np.mean(err * err, axis=tuple(range(2, err.ndim)))[0]
    return {"my_field_mse_custom": mse}
```

Then include it in extraction:

```bash
walrus-tusk extract-latents \
  --checkpoint-path /path/to/run/checkpoints/step_<number> \
  --effective-config-path /path/to/run/effective_config.yaml \
  --dataset-path /path/to/valid_or_test_trajectories \
  --output-path /path/to/latents/config_name.npz \
  --config-id config_name \
  --custom-metric ./custom_latent_metrics.py:my_field_mse
```

The callable receives keyword arguments `predicted_fields`, `reference_fields`,
`sample`, `steps`, and `trajectory_path`. Return a mapping from column name to
either a scalar or one value per extracted timestep. The returned columns can be
used anywhere a physical column can be used.

### From a CSV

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

## Linear probes

Fit simple trajectory-split probes from the raw embeddings to physical targets:

```bash
walrus-tusk probe-latent-decodability \
  /path/to/latents/model_a.npz \
  /path/to/latents/model_b.npz \
  --output-csv /path/to/latent_probe.csv \
  --continuous-target <field>_max \
  --initiation-column <field>_max \
  --initiation-threshold 0.95
```

`--continuous-target` is required. The binary initiation probe is explicit: pass
both `--initiation-column` and `--initiation-threshold`. If your project provides
a domain-specific initiation-time definition, add that label as a column to the
embeddings file or use the matching physical summary/threshold. Without those
flags, the command reports only continuous-target R².

## Demo

After the demo training (`examples/demo/main.sh`, about 7 minutes on CPU), run
the latent workflow on the two validation trajectories of the heat-diffusion
data. Each step takes a few minutes on CPU:

```bash
RUN=examples/demo/outputs/demo
DATA=examples/demo/data/heat_diffusion_demo/data/valid

walrus-tusk extract-latents \
  --checkpoint-path $RUN/checkpoints/last \
  --effective-config-path $RUN/effective_config.yaml \
  --dataset-path $DATA \
  --output-path $RUN/latents/demo.npz \
  --config-id demo \
  --device cpu

walrus-tusk inspect-latents $RUN/latents/demo.npz

walrus-tusk plot-latent-projection $RUN/latents/demo.npz \
  --output-dir $RUN/latent_plots \
  --physical-column diffusivity_mean \
  --no-umap

walrus-tusk plot-latent-teacher-drift $RUN/latents/demo.npz \
  --output-dir $RUN/latent_drift
```

In `latent_pca_diffusivity_mean.pdf`, the faster-diffusing trajectory travels
farther through latent space than the slower one.
