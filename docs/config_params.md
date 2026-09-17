# walrus-tusk Config Parameters

This page explains the knobs that show up in a walrus-tusk experiment config and in the generated `effective_config.yaml`.

The short version:

```text
experiment config
  -> choose a package base Walrus config
  -> apply walrus_overrides
  -> inject dataset/schema/training/runtime/checkpoint values
  -> effective_config.yaml
  -> walrus.train instantiates data, model, optimizer, scheduler, checkpointing, and trainer
```

You usually edit the small experiment config. The `effective_config.yaml` is the rendered, reproducible Walrus config that the trainer actually consumed.

## User Experiment Config

Start here when creating or changing a run.

```yaml
base_config: extended_config
# Package base config under src/walrus_tusk/core/configs/base, or a path to a YAML file.
# Common values:
#   extended_config: production-size Walrus defaults.
#   walrus_local_tiny: CPU/local smoke-test defaults.

experiment:
  name: active_matter_latent_pretrained_seed00
  # Run name. walrus-tusk writes artifacts under output_dir/name.

  output_dir: ./experiments/260821_active_matter/runs/pretrained/seed_00/outputs/walrus_tusk
  # Parent output directory. The rendered run directory is output_dir/name.

dataset:
  dataset_id: active_matter_latent_v1
  # Logical dataset name. Also becomes data.wandb_data_name in the effective config.
  # It must match the converted Well dataset directory name.

  local_cache_dir: ./data/prepared_well
  # Parent directory containing the converted dataset.
  # walrus-tusk resolves the actual dataset root as local_cache_dir/dataset_id.

  channel_metadata:
    schema_path: ./configs/schema/active_matter_latent.yaml
    # Required field schema. Defines which channels exist and their Walrus field indices.

    variable_field_names: null
    # Optional override for schema variable fields. null means use schema defaults.

    constant_field_names: null
    # Optional override for schema constant fields. null means use schema defaults.

  derived_variable_channels: null
  # Optional compatibility hook for converter-generated channels. The core renderer only validates names.

  use_normalization: false
  # Legacy fallback. Prefer training.use_normalization.

model:
  walrus_checkpoint_path: ./checkpoints/walrus.pt
  # Optional source checkpoint for fine-tuning. In effective_config this becomes
  # checkpoint.coalesced_checkpoint_path when resume_checkpoint_path is not set.

  resume_checkpoint_path: null
  # Optional checkpoint to resume from. In effective_config this becomes
  # checkpoint.load_checkpoint_path and takes precedence over walrus_checkpoint_path.

  auto_resume: false
  # If true, Walrus may auto-detect an existing run/checkpoint in the output folder.

  prioritize_resume: true
  # Passed to CheckPointer. If a last checkpoint exists and this is true, it wins over an explicit
  # load_checkpoint_path.

training:
  batch_size: 1
  # Per-process microbatch size for one-step train/validation loaders.
  # Rollout loaders are hard-coded to batch size 1 in Walrus.

  n_steps_input: 8
  # Number of historical time steps supplied as input context.

  n_steps_output: 1
  # Number of target steps in one-step training samples. Walrus training currently expects one-step
  # targets for causal models; longer autoregressive rollouts are validation/inference behavior.

  min_dt_stride: 1
  # Minimum temporal stride between sampled input/output frames.

  max_dt_stride: 1
  # Maximum temporal stride for training samples. Validation/test use min_dt_stride as both min and max
  # in the walrus-tusk split-limited datamodule.

  use_normalization: false
  # Enables dataset-level normalization in the Well/Walrus dataset loader.
  # This is separate from model normalization layers and trainer RevIN normalization.

  max_training_samples: 512
  # Caps the number of train windows sampled per epoch. If omitted, walrus-tusk tries to infer the
  # full train dataset length and uses that.

  max_samples: null
  # Backward-compatible alias for max_training_samples.

  max_valid_samples: 64
  # Optional cap for one-step and rollout validation samples.

  max_test_samples: 64
  # Optional cap for one-step and rollout test samples.

  restrict_train_num_trajectories: null
  # Optional fraction in (0, 1) or integer count limiting train trajectories before sample windows are built.

  restrict_train_num_samples: null
  # Optional fraction in (0, 1) or integer count limiting train sample windows.

  restriction_seed: 0
  # Seed used when applying trajectory/sample restrictions.

  max_epochs: 10
  # Number of training epochs. One epoch means one pass through the datamodule train sampler,
  # whose length is controlled by max_training_samples/max_samples.

  learning_rate: 3.0e-4
  # Main optimizer learning rate. Overrides optimizer.lr from the base Walrus config.

  grad_acc_steps: 1
  # Number of backward passes to accumulate before optimizer.step().
  # Effective global batch size is batch_size * WORLD_SIZE * grad_acc_steps.

  checkpoint_frequency: 1
  # Optional. Save every N epochs/checkpoints according to Walrus CheckPointer behavior.

  val_frequency: 1
  # Run one-step validation every N epochs.

  rollout_val_frequency: 100
  # Run full-trajectory rollout validation every N epochs.

  max_rollout_steps: 1
  # Maximum rollout horizon for trainer rollouts and datamodule full-trajectory datasets.
  # walrus-tusk writes this to both trainer.max_rollout_steps and
  # data.module_parameters.max_rollout_steps.

runtime:
  distribution: hsdp
  # Distribution mode passed to Walrus. Common values: local, ddp, fsdp, hsdp.

  num_workers: 2
  # DataLoader worker processes per rank. Becomes top-level data_workers in effective_config.

  seed: 0
  # Experiment-level seed for scripts/sweeps. The renderer currently records user config provenance;
  # Walrus training itself mainly consumes rank/world environment and config values.

  wandb: false
  # Enable Weights & Biases logging.

  wandb_project_name: latent_dynamics
  # W&B project name when runtime.wandb is true.

  wandb_group: null
  # Optional W&B group.

  wandb_tags: null
  # Optional list of W&B tags.

pipeline:
  run_post_train_rollout: false
  # Pipeline-only flag. It controls a separate post-train rollout job, not trainer validation rollouts.

  generate_rollout_visuals_after_train: false
  # If true, walrus-tusk forces trainer.dump_prediction_to_disk=true so renderers can use validation dumps.

  rollout_visualization_format: mp4
  # Optional rendered movie format for pipeline/rollout helpers: none, gif, mp4, or both.

  visualization_field: damage
  # Field name used by rollout visualization helpers to pick a channel.

inference:
  max_rollout_steps: 32
  # Standalone rollout horizon. This is separate from training.max_rollout_steps because it is used
  # by the rollout command/API after training.

walrus_overrides:
  trainer:
    enable_amp: true
    # Raw deep-merge override applied to the base Walrus config before adapter-derived values.

    amp_type: bfloat16
    # Any Walrus key can be patched here if the adapter does not provide a friendlier top-level knob.

    short_validation_length: 1
    # Raw Walrus trainer key. Limits the number of batches in short validation paths.
```

Precedence is:

```text
1. package base_config
2. walrus_overrides, also accepted as walrus
3. adapter-derived dataset/model/training/runtime values
4. CLI flags such as --distribution and --max-train-steps
```

That means an adapter-derived value can overwrite the same key in `walrus_overrides`. For example, `training.learning_rate` wins over `walrus_overrides.optimizer.lr`.

## Field Schema

The schema is the bridge between your converted Well files and Walrus field embeddings.

```yaml
schema_version: 1
# Positive integer schema format version.

appended_fields:
  latent_000: 67
  latent_001: 68
  latent_002: 69
  L: 75
  alpha: 76
  zeta: 77
  # Adds custom fields after Walrus's built-in field map.
  # Indices must be unique and must not collide with the base Walrus map.

variable_field_names:
  - latent_000
  - latent_001
  # Time-varying channels predicted by the model.

constant_field_names:
  - L
  - alpha
  - zeta
  # Time-independent channels supplied as conditioning/context.
```

You can also provide a complete `field_to_index_map` instead of `appended_fields`. Every `variable_field_names` and `constant_field_names` entry must appear in the final map, and variable/constant names must be disjoint.

In your active-matter latent example, the effective config maps Walrus's original fields `closed_boundary` through `C_zz` to indices `0..66`, then appends `latent_000..latent_007` and constants `L`, `alpha`, `zeta` at indices `67..77`.

## Generated effective_config.yaml

The generated file is grouped by the objects Walrus instantiates.

```yaml
data_workers: 2
# Number of DataLoader workers per rank. Injected from runtime.num_workers.

name: active_matter_latent_pretrained_seed00
# Final Walrus experiment name. Injected from experiment.name.

automatic_setup: true
# Lets Walrus configure experiment folders/checkpoints from the provided config.

trainer:
  _target_: walrus.trainer.Trainer
  # Hydra class path instantiated by walrus.train.

  max_epoch: 10
  # Training epochs. From training.max_epochs.

  val_frequency: 1
  # One-step validation every N epochs.

  rollout_val_frequency: 100
  # Rollout validation every N epochs.

  short_validation_length: 1
  # Number of batches used in short validation loops.

  max_rollout_steps: 1
  # Maximum rollout horizon. Also duplicated in data.module_parameters.

  num_time_intervals: 5
  # Number of time bins for rollout loss logging.

  enable_amp: true
  # Enables autocast/mixed precision.

  amp_type: bfloat16
  # Mixed precision dtype. bfloat16 avoids GradScaler; float16 uses GradScaler.

  loss_fn:
    _target_: the_well.benchmark.metrics.MAE
    # Training loss metric. Hydra instantiates this callable.

  formatter:
    _target_: hydra.utils.get_class
    path: walrus.data.well_to_multi_transformer.ChannelsFirstWithTimeFormatter
    # Formatter class converting Well batches to model tensors and outputs back to fields.
    # walrus.train currently passes ChannelsFirstWithTimeFormatter directly.

  revin:
    _target_: walrus.trainer.normalization_strat.SamplewiseRevNormalization
    _partial_: true
    # Per-sample reversible normalization strategy used inside Trainer.rollout_model.

  prediction_type: delta
  # delta predicts change from the previous step; full predicts the next field value directly.

  grad_acc_steps: 1
  # Backward passes per optimizer step.

  image_validation: false
  # Save validation image summaries.

  video_validation: false
  # Save validation rollout videos.

  dump_prediction_to_disk: true
  # Optional. Save raw y_pred/y_ref numpy dumps for later visualization.

  num_detailed_logs: 3
  # Optional. Number of detailed examples to dump during validation.

  gradient_log_level: 0
  # 0 disables gradient logging; higher values add gradient diagnostics.

  clip_gradient: 10
  # Max gradient norm. 0 means no clipping.

  log_interval: 200
  # Train logging interval in steps. It can introduce GPU/CPU sync cost.

  loss_multiplier: 100.0
  # Multiplies loss before backward pass. Mostly useful for mixed-precision scale paranoia.

  lr_scheduler_per_step: false
  # false steps the LR scheduler per epoch; true steps per optimizer step with a scaled schedule.

  skip_spectral_metrics: true
  # Skips memory-heavy spectral validation metrics.

optimizer:
  _target_: torch.optim.AdamW
  # Optimizer class.

  lr: 0.0003
  # Learning rate after applying training.learning_rate.

  weight_decay: 0.0001
  # AdamW decoupled weight decay.

  eps: 1.0e-10
  # AdamW epsilon for numerical stability.

lr_scheduler:
  _target_: walrus.optim.schedulers.InverseSqrtLinearWarmupSqrtCooldown
  # LR schedule: linear warmup, inverse-square-root decay, square-root cooldown.

  warmup_epochs: 10
  # Warmup length. If trainer.lr_scheduler_per_step is true, Walrus scales this by step count.

  cooldown_epochs: 10
  # Cooldown length at the end of training.

  warmup_lr_factor: 0.1
  # Initial LR as a fraction of optimizer.lr at scheduler epoch 0.

  cooldown_lr_factor: 0.001
  # Historical parameter kept by the scheduler API. The current sqrt-cooldown path computes a
  # square-root ramp down from the end-of-decay LR.
```

## Model Section

The active-matter example uses `walrus.models.IsotropicModel`: convolutional encoder, repeated space/time processor blocks, and convolutional decoder.

```yaml
model:
  _target_: walrus.models.IsotropicModel
  # Hydra target. walrus.train passes n_states=max(field_index_map)+1 at runtime.

  hidden_dim: 1408
  # Width of the latent token representation processed by attention blocks.

  projection_dim: 48
  # Channel width used by patch jitter/padding helpers before or around the encoder.

  intermediate_dim: 352
  # Internal convolution width in encoder/decoder.

  processor_blocks: 40
  # Number of repeated spatiotemporal processor blocks.

  drop_path: 0.05
  # Maximum stochastic-depth probability, linearly ramped across processor_blocks.

  groups: 16
  # Group count passed into encoder/decoder/norm layers.

  max_d: 3
  # Internal maximum spatial dimensionality. Lower-dimensional data is padded to this many dims.

  include_d: [2, 3]
  # Which dimensionality-specific encoder/decoder modules to instantiate.

  override_dimensionality: 0
  # If >0, forces dimensionality choice to that value. 0 lets the model infer from data shape.

  static_axes: true
  # Present in the base config for compatibility with Walrus model variants. IsotropicModel accepts
  # unknown keyword args, so unused keys can pass through harmlessly here.

  weight_tied_axes: false
  # Compatibility/model-variant flag. Not consumed directly by IsotropicModel in this implementation.

  causal_in_time: true
  # Causal model returns predictions aligned over time. Training supports one-step targets; validation
  # can roll forward autoregressively.

  jitter_patches: true
  # Randomly shifts patches along periodic axes during processing and enables patch jitter helpers.

  use_periodic_fixed_jitter: true
  # Uses FixedPatchJittererBoundaryPad instead of PatchJittererBoundaryPad.

  input_field_drop: 0.0
  # Field dropout probability, scaled internally by the number of input fields.

  gradient_checkpointing_freq: 2
  # Checkpoint encoder/decoder and every Nth processor block to save memory. 0 disables.
```

Encoder and decoder:

```yaml
model:
  encoder:
    _partial_: true
    _target_: walrus.models.encoders.vstride_encoder.SpaceBagAdaptiveDVstrideEncoder
    # Partial constructor. IsotropicModel supplies spatial_dims, input_dim, inner_dim,
    # output_dim, groups, and norm_layer.

    learned_pad: true
    # Padding is handled by the patch jitterer instead of ordinary convolution padding.

    base_kernel_size1d: [[4, 4]]
    base_kernel_size2d: [[8, 4], [8, 4]]
    base_kernel_size3d: [[8, 4], [8, 4], [8, 4]]
    # Two-stage per-axis encoder kernels. Each [a, b] means first conv stride/kernel a,
    # second conv stride/kernel b for that spatial axis.

    groups: 12
    # Default group count on the partial. IsotropicModel may override this with model.groups.

    kernel_scales_seq:
      - [2, 2]
      - [4, 2]
      - [4, 4]
      - [8, 4]
    # Candidate two-stage kernels for random variable downsampling.

    variable_downsample: true
    # Choose the downsampling kernel dynamically from input shape or random choices.

    variable_deterministic_ds: true
    # Use deterministic kernel selection from input shape. If false, training samples random choices.

    activation:
      _partial_: true
      _target_: torch.nn.SiLU
      # Activation used inside the adaptive encoder.

  decoder:
    _partial_: true
    _target_: walrus.models.decoders.vstride_decoder.AdaptiveDVstrideDecoder
    # Mirrors the encoder with transposed convolutions.

    learned_pad: true
    base_kernel_size1d: [[4, 4]]
    base_kernel_size2d: [[8, 4], [8, 4]]
    base_kernel_size3d: [[8, 4], [8, 4], [8, 4]]
    groups: 12
    activation:
      _partial_: true
      _target_: torch.nn.SiLU
```

Processor blocks:

```yaml
model:
  processor:
    _partial_: true
    _target_: walrus.models.spatiotemporal_blocks.space_time_split.SpaceTimeSplitBlock
    # One repeated block that separates spatial mixing, temporal mixing, and channel mixing.

    space_mixing:
      _partial_: true
      _target_: walrus.models.spatial_blocks.full_attention.FullAttention
      num_heads: 16
      # Number of attention heads for spatial attention.
      mlp_dim: null
      # Optional hidden width for the attention block MLP. null lets the implementation choose/default.

    time_mixing:
      _partial_: true
      _target_: walrus.models.temporal_blocks.axial_time_attention.AxialTimeAttention
      num_heads: 16
      # Number of attention heads over the time axis.
      bias_type: rel
      # Relative positional bias in temporal attention.

    channel_mixing:
      _partial_: true
      _target_: torch.nn.Identity
      # No learned channel-mixing block in this config.

  norm_layer:
    _partial_: true
    _target_: walrus.models.shared_utils.normalization.RMSGroupNorm
    # Normalization factory passed into model components.
```

## Data Section

The effective `data` section is fully adapter-owned for walrus-tusk runs.

```yaml
data:
  wandb_data_name: active_matter_latent_v1
  # Dataset label used by Walrus logging/W&B.

  well_base_path: ''
  # Empty because walrus-tusk points each dataset_id directly at its converted path.

  field_index_map_override:
    closed_boundary: 0
    ...
    latent_000: 67
    ...
    zeta: 77
  # Complete field-name-to-embedding-index map. Walrus uses this to size field embeddings and to
  # align checkpoint field weights during fine-tuning.

  variable_field_names:
    - latent_000
    - latent_001
  # Time-varying fields from the schema or channel_metadata override.

  constant_field_names:
    - L
    - alpha
  # Time-independent fields from the schema or channel_metadata override.

  ordered_field_names:
    - latent_000
    - latent_001
    - L
    - alpha
  # variable_field_names followed by constant_field_names. Useful for provenance and visualization.

  module_parameters:
    _target_: walrus_tusk.core.split_limited_datamodule.SplitLimitedMixedWellDataModule
    _convert_: all
    # Hydra target and conversion mode for the datamodule.

    batch_size: 1
    n_steps_input: 8
    n_steps_output: 1
    min_dt_stride: 1
    max_dt_stride: 1
    max_rollout_steps: 1
    use_normalization: false
    prefetch_field_names: false
    # Same meanings as the training section. prefetch_field_names=false prevents Walrus from scanning
    # every built-in Well dataset; the schema supplies the full field map instead.

    well_dataset_info:
      active_matter_latent_v1:
        path: /global/cfs/.../data/prepared_well/active_matter_latent_v1
        # Direct path to the converted dataset root.

    dataset_kws:
      active_matter_latent_v1:
        batch_size: 1
        # Passed into the inner Well dataset. For BatchInflatedWellDataset this controls sample inflation.

    restrict_valid_num_samples: 64
    restrict_test_num_samples: 64
    # walrus-tusk additions that cap validation/test data.

    max_samples: 512
    # Train sampler length per epoch.
```

The datamodule builds five loaders/dataset lists:

| Split | Well split | Windowing | Batch size |
| --- | --- | --- | --- |
| train | `train` | one-step windows | `batch_size` |
| val | `valid` | one-step windows | `batch_size` |
| rollout_val | `valid` | full-trajectory mode | `1` |
| test | `test` | one-step windows | `batch_size` |
| rollout_test | `test` | full-trajectory mode | `1` |

If the converted dataset has `valid` but no `test`, walrus-tusk creates a `test` symlink or copy from `valid` before rendering/training.

## Runtime, Checkpoints, And Provenance

```yaml
auto_resume: false
# Walrus experiment auto-resume switch, injected from model.auto_resume.

folder_override: /global/cfs/.../active_matter_latent_pretrained_seed00
# Exact run directory. Walrus configure_experiment uses this instead of constructing a folder name.

checkpoint_override: ''
config_override: ''
# Walrus legacy override hooks. walrus-tusk leaves them empty.

validation_mode: false
# false means train. Standalone rollout/validation commands force this true.

frozen_components: []
# Components frozen by older Walrus workflows. walrus-tusk clears this for fine-tuning.

finetune: true
# Enables fine-tuning checkpoint-load behavior in walrus.train.

distribution:
  distribution_type: hsdp
  # local, ddp, fsdp, or hsdp.
  local_size: 4
  # Local mesh size from the base config. Used by distributed setup.

logger:
  wandb: false
  # W&B enabled flag.
  wandb_project_name: latent_dynamics
  # W&B project.
  wandb_group: active_matter_latent_v1
  # Optional W&B group when supplied.
  wandb_tags: [seed_00]
  # Optional W&B tags when supplied.

checkpoint:
  _target_: walrus.trainer.checkpoints.CheckPointer
  save_dir: /global/cfs/.../checkpoints
  # Checkpoint output directory.

  load_checkpoint_path: null
  # Resume checkpoint path. If set and present, Walrus loads model/optimizer state for resume or model
  # weights for fine-tuning depending on context.

  coalesced_checkpoint_path: /global/cfs/.../checkpoints/walrus.pt
  # Source full checkpoint used for fine-tuning when load_checkpoint_path is null.

  save_best: true
  # Save best checkpoint by validation loss.

  align_fields: true
  # Align checkpoint field embeddings from old field indices to the current field_index_map_override.

  load_chkpt_after_finetuning_expansion: false
  # If true, apply model finetuning_mods before loading coalesced checkpoint weights.

  prioritize_resume: true
  # If a last checkpoint exists, prefer it over the explicit load checkpoint.

  checkpoint_frequency: 1
  # Save frequency. From training.checkpoint_frequency when supplied, otherwise base config.

finetuning_mods: {}
# Optional Walrus model fine-tuning modifications, such as ape_shape or learnable_rope for models that support them.

experiment_dir: /global/cfs/.../outputs/walrus_tusk
# Parent folder used by Walrus configure_experiment.

walrus_tusk:
  adapter_version: 1
  # walrus-tusk metadata format version.

  base_config: extended_config
  base_config_path: /path/to/src/walrus_tusk/core/configs/base/extended_config.yaml
  user_config_path: /path/to/input_experiment_config.yaml
  source_experiment_config_path: /path/to/input_experiment_config.yaml
  base_walrus_config_path: /path/to/base_config.yaml
  effective_walrus_config_path: /path/to/effective_config.yaml
  # Provenance paths for reconstructing how this file was generated.

  config_generation_mode: walrus_tusk_adapter_v1
  effective_config_hash: c92f...
  # Render mode and hash of the final effective config.

  source_checkpoint_path: /path/to/walrus.pt
  # Original pretraining/fine-tuning source checkpoint, if any.

  schema_version: 1
  schema_path: /path/to/schema.yaml
  variable_field_names: [...]
  constant_field_names: [...]
  dataset_id: active_matter_latent_v1
  converted_root: /path/to/data/prepared_well/active_matter_latent_v1
  # Dataset and schema provenance copied from the adapter.

  data_workers: 2
  train_dataset_length: null
  resolved_max_samples: 512
  max_samples_source: training.max_training_samples
  max_valid_samples: 64
  max_test_samples: 64
  # Sampling provenance. train_dataset_length is null when max_training_samples or CLI max_train_steps
  # supplied the train sampler length directly.
```
