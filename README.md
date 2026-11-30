# walrus-tusk

<div align="center">
    <img src="assets/walrus-tusk_cartoon.jpeg" alt="Walrus schematic" width="600">
    <br><sub>Image generated with Google Gemini.</sub>
</div>

`walrus-tusk` is a domain-agnostic helper/adapter package that bridges researcher-friendly experiment YAML and Walrus training/runtime configuration.

It provides:

- config rendering utilities (render an effective Walrus YAML from a compact experiment spec),
- lightweight CLI entrypoints to run fine-tuning, rollout, and visualization orchestration,
- checkpoint-first Python rollout and inference helpers for downstream use,
- reusable helpers for packaging and exporting models.

The package is intentionally domain-agnostic — domain-specific data conversion, schemas, and task losses should live in separate packages that depend on `walrus-tusk`.

## Citing
A manuscript describing `walrus-tusk` is in preparation; citation details will be added here and in
[CITATION.cff](CITATION.cff) once the preprint is available.

## Installation

```bash
conda create -n walrus-tusk python=3.11
conda activate walrus-tusk
conda install -c conda-forge numpy pandas scikit-learn umap-learn h5py matplotlib ffmpeg imageio-ffmpeg
pip install "walrus @ git+https://github.com/PolymathicAI/walrus.git@73f2cf6b4c5871c8f5434802725b55666c66b5ab"
pip install -e .
```

See [docs/installation.md](docs/installation.md) for details, troubleshooting, and
pretrained checkpoints.

## Quickstart

Generate the small heat-diffusion demo dataset and check that the pipeline is
wired up (seconds on a laptop, no checkpoint download needed):

```bash
python examples/demo/make_demo_data.py
walrus-tusk finetune --config examples/demo/config.yaml --dry-run
```

`examples/demo/main.sh` runs the full demo training on CPU.

Fine-tune, roll out, and analyze latents:

```bash
walrus-tusk finetune --config path/to/experiment.yaml
walrus-tusk rollout --checkpoint-path outputs/run/checkpoints/last --dataset-path data/eval.h5
walrus-tusk extract-latents --checkpoint-path outputs/run/checkpoints/last \
  --effective-config-path outputs/run/effective_config.yaml \
  --dataset-path data/valid --output-path latents/run.npz --config-id run
walrus-tusk plot-latent-projection latents/run.npz --output-dir latent_plots
```

Run `walrus-tusk <command> --help` for all options.

## Documentation

| Topic | Page |
|---|---|
| Environment setup, pinned Walrus, pretrained checkpoints | [docs/installation.md](docs/installation.md) |
| Experiment configs | [docs/configs.md](docs/configs.md) |
| Config parameter reference | [docs/config_params.md](docs/config_params.md) |
| Fine-tuning, resuming, pushforward training | [docs/training.md](docs/training.md) |
| Hyperparameter sweeps on SLURM | [docs/sweeps.md](docs/sweeps.md) |
| Rollout, videos, model export | [docs/rollout.md](docs/rollout.md) |
| Latent extraction, plots, probes, events | [docs/latent_analysis.md](docs/latent_analysis.md) |
| Python API | [docs/python_api.md](docs/python_api.md) |
| Dataset format (The Well) | [docs/well_data.md](docs/well_data.md) |
| Contributing, design, tests | [CONTRIBUTING.md](CONTRIBUTING.md) |

## License

`walrus-tusk` is released under the MIT License; see [LICENSE](LICENSE). The base
Walrus configuration in `src/walrus_tusk/core/configs/base/` is adapted from
[Walrus](https://github.com/PolymathicAI/walrus) (MIT License, Copyright (c) 2024
Polymathic AI).

## Acknowledgements
We thank Lohith Saradhi Kandukuri, Youssef Shoukry and Dangli Cao for their contributions.

The authors of this work are supported by the U.S. Department of Energy, Office of Science, Office of Advanced Scientific Computing Research and Office of Basic Energy Sciences, Scientific Discovery through Advanced Computing (SciDAC) program under the MIRAGE project, award DE-SCL0000066.

This research used resources of the National Energy Research Scientific Computing Center (NERSC), a Department of Energy User Facility using NERSC award BES-ERCAP0035465.

AI-assisted large language models (Claude and Claude Code, Anthropic; Codex, OpenAI) were used throughout the development of this code. 
