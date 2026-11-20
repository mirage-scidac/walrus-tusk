# Latent extraction and analysis

Extract processor latents from a trained checkpoint and visualize, probe, and
compare them across models.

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

## Optional events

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
