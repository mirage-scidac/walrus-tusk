# Training

Fine-tune Walrus from a compact experiment YAML. See [configs.md](configs.md)
for the config workflow, [config_params.md](config_params.md) for every
parameter, and [sweeps.md](sweeps.md) for hyperparameter sweeps.

## Running fine-tuning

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

Run the laptop-friendly demo on a small generated heat-diffusion dataset. The
first command writes the data to `examples/demo/data/`; `--dry-run` checks the
rendered config and data without training:

```bash
python examples/demo/make_demo_data.py
walrus-tusk finetune --config examples/demo/config.yaml --dry-run
examples/demo/main.sh   # full demo training (tiny model, CPU)
```

`examples/generic/experiment_config.yaml` is the template for fine-tuning the
pretrained Walrus checkpoint on your own converted dataset; it needs
`checkpoints/walrus.pt` (see [installation.md](installation.md#pretrained-checkpoints)).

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
[`walrus_tusk/core/pushforward_trainer.py`](../src/walrus_tusk/core/pushforward_trainer.py)
for the full design notes.

Run the unit tests for this feature with:

```bash
conda run -n walrus-tusk python -m pytest -q tests/core/test_pushforward_trainer.py
```
