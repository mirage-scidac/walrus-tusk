# Python workflow API

Run rollouts and sample-level inference from Python. For the command-line
equivalents, see [rollout.md](rollout.md).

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
