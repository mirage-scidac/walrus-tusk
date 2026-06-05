# Well Dataset Structure

This note describes the dataset structure expected by Walrus and Walrus-Tusk
when fine-tuning or running inference on data in The Well format. It is meant
for domain packages that convert raw simulation output into a reusable local
cache, then point a Walrus-Tusk experiment config at that cache.

Walrus-Tusk is intentionally domain-agnostic. It does not define physics
fields, losses, derived quantities, or dataset-specific conversion rules. A
specialization package should own those choices and produce a Well-compatible
dataset directory plus a field schema file.

## Three Related Layers

There are three related, but different, dataset representations:

1. Raw or canonical Well HDF5 files. These store trajectories, coordinates,
   boundary conditions, scalars, and metadata using The Well specification.
2. Converted Walrus cache. This is the directory that Walrus training reads. In
   Walrus-Tusk configs it is addressed as
   `${dataset.local_cache_dir}/${dataset.dataset_id}`.
3. Walrus-Tusk channel schema. This YAML or JSON file tells Walrus-Tusk which
   fields are predicted variables, which fields are constants, and how field
   names map to stable Walrus field indices.

Keep these layers explicit. Most frustrating dataset failures come from
mixing them together: for example, a field exists in HDF5 but not in the schema,
or a schema lists a constant channel whose HDF5 dataset is marked time-varying.

## Converted Cache Layout

Walrus-Tusk training expects an already-converted dataset root:

```text
<local_cache_dir>/
  <dataset_id>/
    data/
      train/
        *.hdf5
      valid/
        *.hdf5
      test/
        *.hdf5        # optional; Walrus-Tusk links/copies valid if missing
    stats.yaml        # recommended when normalization is used
    <dataset_id>.yaml # recommended dataset metadata summary
```

In the experiment YAML:

```yaml
dataset:
  dataset_id: shear_flow_subset_v1
  local_cache_dir: data/shear_flow/cache
  channel_metadata:
    schema_path: configs/schema/shear_flow_schema.yaml
```

The path passed to Walrus becomes:

```text
data/shear_flow/cache/shear_flow_subset_v1
```

Required by Walrus-Tusk:

- `dataset.dataset_id` must be a non-empty string.
- `dataset.local_cache_dir` must be a string path.
- `${local_cache_dir}/${dataset_id}/data/train` must contain readable HDF5
  files.
- `${local_cache_dir}/${dataset_id}/data/valid` should exist for validation and
  rollout. If `data/test` is absent but `data/valid` exists, Walrus-Tusk creates
  a `test` symlink or copy for Walrus compatibility.
- `dataset.channel_metadata.schema_path` must point to an explicit schema file.

Recommended:

- Keep train, valid, and test splits at directory level, not inside a single
  mixed file.
- Include a dataset metadata YAML beside `data/` with the same structure as The
  Well metadata: `dataset_name`, `n_spatial_dims`, `spatial_resolution`,
  `field_names`, `constant_field_names`, `scalar_names`,
  `constant_scalar_names`, `boundary_condition_types`,
  `n_trajectories_per_file`, `n_steps_per_trajectory`, and `grid_type`.
- Include `stats.yaml` when normalization is enabled or when downstream tooling
  expects dataset statistics.
- Treat `dataset_id` as a stable data product name, not a run name. If the
  fields, resolution, splits, time stride, normalization convention, or derived
  channels change, use a new id.

## Canonical Well HDF5 Structure

The Well stores each HDF5 file as a self-describing trajectory bundle. Arrays
are generally `float32`, generated on uniform grids, and sampled at constant
time intervals.

For a 2D dataset with `B` trajectories, `T` time steps, and spatial resolution
`W x H`, the main structure is:

```text
root
  attrs:
    dataset_name: str
    grid_type: str                  # usually cartesian
    n_spatial_dims: int
    n_trajectories: int
    simulation_parameters: list[str]

  dimensions/
    attrs:
      spatial_dims: list[str]       # e.g. ["x", "y"]
    time: float32[T]
      attrs:
        sample_varying: bool
    x: float32[W]
      attrs:
        sample_varying: bool
        time_varying: bool
    y: float32[H]
      attrs:
        sample_varying: bool
        time_varying: bool

  boundary_conditions/
    <boundary_name>/
      attrs:
        associated_dims: list[str]
        associated_fields: list[str]
        bc_type: str                # periodic, wall, or open
        sample_varying: bool
        time_varying: bool
      mask: bool[...]
      values: float32[...]

  scalars/
    attrs:
      field_names: list[str]
    <scalar_name>: float32[...]     # non-spatial quantities
      attrs:
        sample_varying: bool
        time_varying: bool

  t0_fields/
    attrs:
      field_names: list[str]
    <scalar_field>: float32[B, T, W, H]
      attrs:
        dim_varying: list[bool]
        sample_varying: bool
        time_varying: bool

  t1_fields/
    attrs:
      field_names: list[str]
    <vector_field>: float32[B, T, W, H, D]
      attrs:
        dim_varying: list[bool]
        sample_varying: bool
        time_varying: bool

  t2_fields/
    attrs:
      field_names: list[str]
    <tensor_field>: float32[B, T, W, H, D^2]
      attrs:
        dim_varying: list[bool]
        sample_varying: bool
        time_varying: bool
        symmetric: bool
        antisymmetric: bool
```

The groups `t0_fields`, `t1_fields`, and `t2_fields` distinguish scalar,
vector, and tensor-valued spatial fields. Walrus commonly flattens vector and
tensor components into channels, so be deliberate about the names that appear
in the schema. For example, a vector field may become `velocity_x` and
`velocity_y` rather than a single `velocity` channel.

## Field Categories

Use field categories consistently:

- Variable fields are time-varying spatial fields predicted by the model. They
  appear in `variable_field_names` and are used as rollout output channels.
- Constant fields are spatial fields supplied as fixed context. They appear in
  `constant_field_names` and are not predicted.
- Variable scalars are non-spatial quantities that vary over time. They belong
  in `scalars/` in raw Well data, but they are not automatically part of
  Walrus-Tusk channel metadata.
- Constant scalars are non-spatial, non-time-varying parameters. They are useful
  metadata and model inputs in The Well tooling, but do not replace spatial
  constant fields unless the converter explicitly broadcasts or encodes them.

Walrus-Tusk core currently validates field names and channel order. It does not
infer physics semantics. A domain converter must decide whether a quantity is a
predicted variable, a constant context channel, a scalar parameter, or derived
metadata.

## Field Schema

Every Walrus-Tusk experiment must provide a schema:

```yaml
schema_version: 1
appended_fields:
  thermal_marker: 67
  source_scalar: 68
variable_field_names:
  - thermal_marker
constant_field_names:
  - density
  - source_scalar
```

Alternatively, the schema may provide a complete `field_to_index_map`:

```yaml
schema_version: 1
field_to_index_map:
  tracer: 0
  pressure: 1
  velocity_x: 2
  velocity_y: 3
  Rayleigh: 4
  Schmidt: 5
variable_field_names:
  - tracer
  - pressure
  - velocity_x
  - velocity_y
constant_field_names: []
```

Schema requirements:

- `schema_version` must be a positive integer. It defaults to `1` when omitted.
- `variable_field_names` is required and must contain at least one field.
- `constant_field_names` may be empty.
- Field names must be non-empty strings.
- Variable and constant names must be disjoint.
- Every variable or constant field must exist in `field_to_index_map`.
- Field indices must be non-negative integers and unique.

When using `appended_fields`, Walrus-Tusk starts from Walrus's base Well field
map and adds the listed custom fields. Do not reuse an existing field name or
field index. When using a full `field_to_index_map`, the schema is completely
explicit and should be treated as a compatibility contract for checkpoints.

## Experiment Config Linkage

The dataset section of an experiment config binds the converted cache and the
schema:

```yaml
dataset:
  dataset_id: shear_flow_subset_v1
  local_cache_dir: data/shear_flow/cache
  channel_metadata:
    schema_path: configs/schema/shear_flow_schema.yaml
    variable_field_names: null
    constant_field_names: null
```

If `channel_metadata.variable_field_names` or
`channel_metadata.constant_field_names` is `null`, Walrus-Tusk uses the lists in
the schema. If either list is provided in the experiment config, it overrides
the corresponding schema list after validation against the same field map.

Walrus-Tusk renders these values into the effective Walrus config:

- `data.wandb_data_name`: the `dataset_id`.
- `data.well_base_path`: set to an empty string because the converted root is
  passed directly.
- `data.module_parameters.well_dataset_info`: maps the `dataset_id` to the
  converted root path.
- `data.field_index_map_override`: the resolved schema field map.
- `data.variable_field_names`, `data.constant_field_names`, and
  `data.ordered_field_names`: channel order used by training, rollout, and
  visualization.
- `walrus_tusk.*`: provenance copied into the effective config and manifest.

## Inference HDF5 Layout

`DatasetSelector.from_hdf5(...)` can read simple HDF5 files and Well-style
`t0_fields` files for predictor inference.

Simple layout:

```text
sample_ids: bytes[N] or str[N]       # optional
fields/
  damage: float32[N, T, X, Y]
constants/
  density: float32[N, X, Y]
```

Well-style discovery:

```text
root attrs:
  dataset_name: str
t0_fields/
  attrs:
    field_names: list[str]
  damage:
    attrs:
      sample_varying: true
      time_varying: true
  density:
    attrs:
      sample_varying: false
      time_varying: false
```

Discovery rules:

- If `fields/` exists, datasets under it are variable fields.
- Else, if `t0_fields/` exists, datasets listed in its `field_names` attr with
  `time_varying: true` are variable fields.
- If `constants/` exists, datasets under it are constant fields.
- Else, non-time-varying datasets in `t0_fields/` are constants.
- Optional sample id datasets are discovered as `sample_ids`, `sample_id`, or
  `ids`.
- If no explicit reference paths are provided, references default to the
  variable field paths.

For nonstandard files, provide a layout mapping:

```yaml
hdf5:
  variable_field_paths:
    damage: /state/damage
  constant_field_paths:
    density: /material/density
  reference_field_paths:
    damage: /state/damage
  id_dataset: /sample_ids
  sample_axis: 0
  time_axis: 1
  dataset_name: fracture_validation
  boundary_condition_types: [OPEN, OPEN]
```

The selector normalizes selected variables to:

```text
[batch=1, time, *spatial_dims, channels]
```

Constants are normalized to:

```text
[batch=1, *spatial_dims, channels]
```

## Required Checks Before Training

Before launching a fine-tune, validate the converted dataset:

- The train split is not empty after Walrus time-windowing with
  `n_steps_input`, `n_steps_output`, `min_dt_stride`, and `max_dt_stride`.
- Each trajectory has enough time steps for the requested windows and rollout
  horizon.
- Field names in HDF5, dataset metadata, schema, and experiment config use the
  exact same spelling.
- The order of `variable_field_names` is the order expected for model outputs,
  rollout dumps, and visualizations.
- Constant fields are actually constant along time, or the converter has made a
  clear choice about which time slice or summary to use.
- Vector and tensor components are flattened and named consistently with the
  field index map.
- Boundary condition types are valid Well/Walrus names, typically `PERIODIC`,
  `WALL`, or `OPEN`.
- All arrays are `float32` unless the downstream reader explicitly supports
  another dtype.
- Spatial dimensions and coordinate arrays agree with the dataset metadata.
- Train, valid, and test splits do not leak trajectories unless that is
  intentional for a smoke test.

## Conversion Design Considerations

Version the data product. A cache is an artifact with semantics, not just a
folder of files. Include the source dataset, conversion script version, split
policy, resolution, time stride, selected fields, derived fields, and any
normalization assumptions in metadata or a manifest.

Preserve raw Well metadata when possible. Even if Walrus training only consumes
a subset of fields, metadata is valuable for debugging rollouts, validating
boundary conditions, and exporting models.

Be conservative with derived channels. If a derived quantity is predicted, put
it in `variable_field_names`. If it is fixed context, put it in
`constant_field_names`. If it is only for loss calculation or diagnostics,
document where it lives and do not silently insert it into model channel order.

Keep channel ids stable across runs. A checkpoint trained with one
`field_to_index_map` should not be reused with another map unless the field
alignment behavior is intentional and tested.

Prefer explicit layouts for unusual HDF5 files. Auto-discovery is useful for
standard `fields/`, `constants/`, and `t0_fields/` structures, but explicit
paths make inference scripts easier to audit.

Make smoke datasets small but structurally faithful. A one-sample cache should
still include the same groups, attrs, metadata, schema, and split structure as
the larger dataset. That catches interface bugs early.

## Minimal Checklist

For a new dataset integration, create or verify:

- Converted root at `${local_cache_dir}/${dataset_id}`.
- HDF5 files under `data/train` and `data/valid`.
- Optional but recommended HDF5 files under `data/test`.
- Dataset metadata YAML beside `data/`.
- `stats.yaml` if normalization or existing Well tooling needs it.
- Schema YAML with stable `field_to_index_map` or `appended_fields`.
- Experiment config pointing to `dataset_id`, `local_cache_dir`, and
  `channel_metadata.schema_path`.
- A smoke render with `python -m walrus_tusk.cli.render_config --config ...`.
- A smoke training run with a small sample limit or small cache.
- A predictor/inference sample selection test when exported models are expected
  to consume HDF5 files directly.
