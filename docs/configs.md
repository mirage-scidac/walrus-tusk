# walrus-tusk Config Workflow

walrus-tusk fine-tuning starts from a small experiment YAML, then renders the
concrete Walrus config consumed by the trainer.

```text
experiment.yaml
  + package base Walrus config
  + optional walrus_overrides
  + adapter-derived dataset/checkpoint/training values
  = effective_config.yaml
```

Render before training when you want to inspect exactly what Walrus will see:

```bash
walrus-tusk render-config \
  --config examples/generic/experiment_config.yaml
```

Training uses the same rendering path:

```bash
walrus-tusk finetune \
  --config examples/generic/experiment_config.yaml
```

## Experiment YAML Reference

See [experiment_config.yaml](../examples/generic/experiment_config.yaml) for a full example. 

Top-level keys:

| Key | Used by | Purpose |
| --- | --- | --- |
| `base_config` | render/train | Package base Walrus config name, or a YAML path. Defaults to `extended_config`. |
| `experiment` | render/train | Run naming and output location. |
| `dataset` | render/train | Converted cache, schema, and channel metadata. |
| `model` | render/train | Checkpoint and resume options. |
| `training` | render/train | User-facing training, sampling, validation schedule, and dataset normalization options. |
| `runtime` | render/train | Distribution, workers, and logging options. |
| `pipeline` | pipeline | Optional post-train rollout/visualization orchestration. |
| `inference` | rollout/visualization | Optional standalone rollout inputs such as `max_rollout_steps`, checkpoint paths, and output paths. |
| `walrus_overrides` | render/train | Raw deep-merge patch onto the base Walrus config before adapter-derived values are written. |

Rollout horizon appears in two places because the two phases use different
Walrus entry points: `training.max_rollout_steps` configures trainer/data
validation rollouts during fine-tuning, while `inference.max_rollout_steps`
overrides the standalone post-train rollout horizon.

Walrus Trainer already runs final validation/test rollouts during fine-tuning.
In the phase-field pipeline, `pipeline.run_post_train_rollout: false` skips only
the separate validation-mode rollout job. If
`pipeline.generate_rollout_visuals_after_train: true`, the pipeline renders from
the rollout dumps produced by training instead. Set
`pipeline.run_post_train_rollout: true` only when you intentionally want a second
rollout pass from the saved checkpoint. Training-time rollout artifacts live
under `<experiment-output>/<experiment-name>/viz/`; separate post-train rollout
artifacts live under `<experiment-output>/<experiment-name>/rollout/viz/`.

`pipeline.rollout_visualization_format` selects the optional rendered movie
format (`none`, `gif`, `mp4`, or `both`). When
`pipeline.generate_rollout_visuals_after_train: true`, the adapter sets
`trainer.dump_prediction_to_disk: true` in the effective Walrus config so the
renderer can read the generated `.npy` prediction/reference dumps, including
when `base_config: extended_config` is used.

`training.use_normalization: true` forwards to
`data.module_parameters.use_normalization` in the rendered Walrus config. That
turns on dataset-level normalization in Walrus, which is distinct from the
model's internal `RMSGroupNorm` layers. `dataset.use_normalization: true` is
also accepted as a fallback, but `training.use_normalization` is the preferred
experiment-level knob.

Important dataset keys:

| Key | Type | Required | Notes |
| --- | --- | --- | --- |
| `dataset_id` | string | yes | Dataset identifier passed into Walrus dataset metadata. |
| `local_cache_dir` | string/path | yes | Parent directory containing `${local_cache_dir}/${dataset_id}`. |
| `channel_metadata.schema_path` | string/path | yes | Explicit schema file for channels and field-index mapping. |
| `channel_metadata.variable_field_names` | list[string] | no | Optional variable-field override; defaults to schema. |
| `channel_metadata.constant_field_names` | list[string] | no | Optional constant-field override; defaults to schema. |

Schema files define `variable_field_names`, `constant_field_names`, and either a
full `field_to_index_map` or a Walrus base field map plus `appended_fields`.
Walrus already knows many fields from its base field map. The base field map can be found in the [full well field index file](../../walrus/walrus/configs/data/field_index_map_override/full_well_field_index.yaml).
Core schema handling is physics-agnostic: there is no required field named
`damage`.

Precedence is:

```text
1. package base Walrus config
2. walrus_overrides / walrus
3. adapter-derived walrus-tusk values
4. CLI flags such as --distribution and --max-train-steps
```

Rendered artifacts are written under `experiment.output_dir / experiment.name`:

| File | Purpose |
| --- | --- |
| `effective_config.yaml` | Final Walrus config passed to Trainer. |
| `restart_config.yaml` | Small resume-oriented walrus-tusk config. |
| `walrus_tusk_manifest.yaml` | Provenance, schema, portable artifact paths, and checkpoint metadata. |
| `finetune_report.json` | Machine-readable run summary. |


## Rollout
The shared rollout implementation is checkpoint-first: give walrus-tusk a saved
checkpoint path, and it discovers the colocated manifest and effective config
from there. The current CLI remains config-driven so experiment YAML can supply
or override rollout settings.

Rollout from an experiment/config wrapper:

```bash
walrus-tusk rollout \
  --config rollout.yaml \
  --checkpoint-path outputs/walrus_tusk/thermal_demo_finetune/checkpoints/last \
  --manifest-path outputs/walrus_tusk/thermal_demo_finetune/walrus_tusk_manifest.yaml
```

The standalone rollout config can be minimal. It does not need to duplicate the
fine-tuning experiment YAML because the manifest resolves the rendered Walrus
`effective_config.yaml` used for training. `run_rollout` requires a checkpoint
path, supplied either in `inference` or by CLI flag:

```yaml
inference:
  checkpoint_path: outputs/walrus_tusk/thermal_demo_finetune/checkpoints/last
```

`manifest_path` may be omitted when `walrus_tusk_manifest.yaml`,
`walrus_tusk_manifest.yml`, or `walrus_tusk_manifest.json` is next to the
checkpoint directory or one of its parents. Manifest artifact paths are resolved
relative to the manifest file first, so an experiment directory can be renamed
or moved as a unit without breaking rollout. Older manifests with absolute
paths are still accepted; if an absolute path is stale, walrus-tusk also checks
nearby parent directories for the same artifact filename. Optional rollout-only
settings are:

```yaml
inference:
  checkpoint_path: outputs/walrus_tusk/thermal_demo_finetune/checkpoints/last
  output_dir: outputs/walrus_tusk/thermal_demo_finetune/rollout
  max_rollout_steps: 256
  generate_rollout_visuals: true
  rollout_visualization_format: mp4
  visualization_field: damage
```

For programmatic use, prefer the checkpoint-first Python API:

```python
from walrus_tusk import run_rollout_from_checkpoint

report = run_rollout_from_checkpoint(
    checkpoint_path="outputs/walrus_tusk/thermal_demo_finetune/checkpoints/last",
    generate_visualizations=True,
    visualization_formats={"mp4"},
    visualization_field="damage",
)
```

`checkpoint_path` may point to either a checkpoint directory such as
`checkpoints/last` or directly to `full_checkpoint.pt`; walrus-tusk normalizes
both forms internally before resolving the manifest and effective config.

If `output_dir` is omitted, rollout artifacts are written to the manifest-local
experiment directory under `rollout/`. If `max_rollout_steps` is omitted, the
rollout uses the value from the saved effective Walrus config. Set
`generate_rollout_visuals: true` to render videos from the new rollout dumps;
`rollout_visualization_format` may be `gif`, `mp4`, `both`, or `none`, and
defaults to `mp4` when visualizations are enabled. The equivalent CLI flags
(`--checkpoint-path`, `--manifest-path`, `--output-dir`, `--max-rollout-steps`,
`--generate-rollout-visuals`, `--rollout-visualization-format`, and
`--visualization-field`) override values in the config.

For existing `ypred`/`yref` dump files, render a comparison movie without
loading a model:

```bash
walrus-tusk render-rollout-video \
  --dump-dir outputs/walrus_tusk/thermal_demo_finetune/viz/phase_field/full_trajectory_dumps \
  --manifest-path outputs/walrus_tusk/thermal_demo_finetune/walrus_tusk_manifest.yaml \
  --output outputs/walrus_tusk/thermal_demo_finetune/viz/phase_field/full_trajectory_dumps/damage_comparison.mp4 \
  --visualization-field damage \
  --image-output-dir outputs/walrus_tusk/thermal_demo_finetune/viz/phase_field/full_trajectory_dumps/damage_frames
```

When `--visualization-field` is used, `render-rollout-video` resolves the field
channel from `variable_field_names` in the manifest. `--manifest-path` may be
omitted when a `walrus_tusk_manifest.yaml` exists at or above the dump path.




## Sweep Generation

Hyperparameter sweeps are generated as concrete experiment configs plus a SLURM
array script. See [sweeps.md](sweeps.md) for the sweep YAML format and CLI usage.
