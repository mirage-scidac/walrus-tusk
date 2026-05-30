# walrus-tusk Sweep Workflow

walrus-tusk sweeps generate concrete experiment YAML files from a base
experiment config and a compact sweep spec. SLURM executes the generated configs;
Weights & Biases can still track scalar metrics, groups, and tags.

```bash
python -m walrus_tusk.cli.make_sweep \
  --base-config experiments/260529-1026/configs/iceflow_demo.yaml \
  --sweep-config experiments/260529-1026/configs/hparam_sweep.yaml \
  --output-dir experiments/260529-1026/sweeps/smoke_lr_accum \
  --working-dir "$PWD"

sbatch experiments/260529-1026/sweeps/smoke_lr_accum/submit_array.sh
```

`--working-dir` is the directory where each array task will run. Set it to the
project root when your experiment config uses project-relative paths.

## Sweep Spec

Only grid sweeps are supported in v1.

```yaml
name: lr_accum_context_v1
method: grid

parameters:
  training.learning_rate: [1.0e-4, 2.0e-4, 3.0e-4]
  training.grad_acc_steps: [1, 2, 4]
  training.n_steps_input: [8, 12]
  training.max_dt_stride: [2, 4]

fixed:
  training.batch_size: 1
  runtime.wandb: true
  runtime.wandb_project_name: iceflow-hparam

slurm:
  account: garikipa_1359
  partition: gpu
  time: "08:00:00"
  mem: 32G
  cpus_per_task: 8
  gpus_per_node: 1
  constraint: "a40|a100-40gb|a100-80gb"
  array_max_parallel: 8
  conda_env: walrus-tusk
  module_loads:
    - gcc
    - openmpi
  env:
    HDF5_USE_FILE_LOCKING: "FALSE"
    HYDRA_FULL_ERROR: "1"
    NCCL_DEBUG: WARN
```

Dotted keys in `parameters` and `fixed` are applied to the base experiment YAML.
Each generated trial gets a unique `experiment.name`, a unique
`experiment.output_dir`, and default W&B metadata:

```yaml
runtime:
  wandb_group: <sweep name>
  wandb_tags:
    - sweep
    - <sweep name>
    - <trial id>
```

## Generated Files

```text
sweeps/<name>/
  base_config.yaml
  sweep.yaml
  manifest.jsonl
  configs.txt
  configs/
    trial_000.yaml
    trial_001.yaml
  submit_array.sh
  logs/
```

`configs.txt` contains absolute paths to the generated trial configs so the
array script can be submitted from any directory.
