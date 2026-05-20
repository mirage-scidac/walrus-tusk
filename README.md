# walrus-tusk

`walrus-tusk` is a domain-agnostic helper/adapter package that bridges researcher-friendly experiment YAML and Walrus training/runtime configuration.

It provides:

- config rendering utilities (render an effective Walrus YAML from a compact experiment spec),
- lightweight CLI entrypoints to run fine-tuning and rollout orchestration,
- a model adapter and `WalrusPredictor` export utilities for downstream inference,
- reusable helpers for packaging and exporting models.

The package is intentionally domain-agnostic — domain-specific data conversion, schemas, and task losses should live in separate packages that depend on `walrus-tusk`.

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

## Common CLI commands

Render an effective Walrus config from an experiment spec:

```bash
python -m walrus_tusk.cli.render_config --config path/to/experiment.yaml
```

Run the finetune orchestration (specialization packages commonly call into these entrypoints):

```bash
python -m walrus_tusk.cli.run_finetune --config path/to/experiment.yaml
```

Run a rollout from a saved checkpoint/manifest:

```bash
python -m walrus_tusk.cli.run_rollout --config path/to/experiment.yaml
```

Export a trained checkpoint bundle for downstream inference:

```bash
python -m walrus_tusk.cli.export_model --checkpoint-path <path> --manifest-path <manifest.yaml> --output-dir saved_models/my_model
```

## Pretrained checkpoints

If your workflow needs a pretrained Walrus checkpoint, obtain it from the source your project uses (a model registry, Hugging Face repo, or an internal store). This repository includes a convenience script to fetch a checkpoint from a remote repository; adapt it for your environment if needed:

```bash
python scripts/download_walrus_checkpoint.py \
  --repo-id polymathic-ai/walrus \
  --filename <checkpoint-file-in-repo> \
  --checkpoint-dir checkpoints \
  --output-name walrus.pt
```

## Design note

Keep domain-specific code (data converters, field schemas, derived loss/metric implementations, and example notebooks) in separate repositories or packages that depend on `walrus-tusk`. That separation keeps the adapter small and reusable across different research projects.

## Contributing

For local development across dependent checkouts, prefer editable installs (`pip install -e`) for rapid iteration. When writing a new specialization package:

1. Create a separate repository or package that depends on `walrus-tusk`.
2. Provide example configs and a small demo dataset to validate the end-to-end workflow.
3. Add tests that exercise both the conversion and the rendered Walrus config produced by `walrus-tusk`.

---

This README focuses on the adapter responsibilities and general developer guidance. Domain-specific usage and examples live in the corresponding specialization repositories.
```bash
python scripts/download_walrus_checkpoint.py \
  --repo-id polymathic-ai/walrus \
  --filename <checkpoint-file-in-repo> \
  --checkpoint-dir checkpoints \
  --output-name walrus.pt
```

## Design note

Keep domain-specific code (data converters, field schemas, derived loss/metric implementations, and example notebooks) in separate repositories or packages that depend on `walrus-tusk`. That separation keeps the adapter small and reusable across different research projects.

## Contributing

For local development across dependent checkouts, prefer editable installs (`pip install -e`) for rapid iteration. When writing a new specialization package:

1. Create a separate repository or package that depends on `walrus-tusk`.
2. Provide example configs and a small demo dataset to validate the end-to-end workflow.
3. Add tests that exercise both the conversion and the rendered Walrus config produced by `walrus-tusk`.

---

This README focuses on the adapter responsibilities and general developer guidance. Domain-specific usage and examples live in the corresponding specialization repositories.