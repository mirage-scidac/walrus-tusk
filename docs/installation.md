# Installation

How to set up a `walrus-tusk` environment, install the pinned Walrus version,
and fetch a pretrained Walrus checkpoint.

1. Clone this repository.
2. Create and activate a development conda environment:

```bash
conda create -n walrus-tusk python=3.11 jupyterlab ipykernel
conda activate walrus-tusk
```

3. Install runtime and analysis packages from `conda-forge`.

Use conda for compiled scientific packages (`numpy`, `pandas`, `scikit-learn`,
`umap-learn`) so they are ABI-compatible. This avoids errors such as
`ValueError: numpy.dtype size changed` when UMAP imports scikit-learn/pandas.

```bash
conda install -n walrus-tusk -c conda-forge \
  numpy pandas scikit-learn umap-learn h5py matplotlib \
  ffmpeg imageio-ffmpeg
```

4. Install Walrus (the underlying model library) at the tested commit
   [`73f2cf6`](https://github.com/PolymathicAI/walrus/commit/73f2cf6b4c5871c8f5434802725b55666c66b5ab), then install
   walrus-tusk itself:

```bash
git clone https://github.com/PolymathicAI/walrus.git ../walrus
git -C ../walrus checkout 73f2cf6b4c5871c8f5434802725b55666c66b5ab
pip install -e ../walrus
pip install -e .
```

Or, without a local checkout:

```bash
pip install "walrus @ git+https://github.com/PolymathicAI/walrus.git@73f2cf6b4c5871c8f5434802725b55666c66b5ab"
pip install -e .
```

Other Walrus versions may work but are untested.

Use an editable install for iterative development across dependent repositories.

If you are not using conda for the analysis stack, the package also exposes a
pip extra:

```bash
pip install -e ".[latent]"
```

Avoid mixing pip-installed and conda-installed copies of `numpy`, `pandas`,
`scikit-learn`, and `umap-learn` in the same environment. If an existing
environment shows a NumPy/pandas/sklearn binary incompatibility, repair it with:

```bash
conda activate walrus-tusk
pip uninstall -y numpy pandas scikit-learn scikit-learn-intelex umap-learn numba pynndescent
conda install -c conda-forge --update-deps --force-reinstall \
  numpy pandas scikit-learn umap-learn numba pynndescent
```

Check the latent analysis imports with:

```bash
python - <<'PY'
import numpy
import pandas
import sklearn
from umap import UMAP

print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("UMAP import ok", UMAP)
PY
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

Notes:

- Current checkpoint filename: walrus.pt
- If `--filename` is omitted, auto-selection works only when exactly one
	checkpoint-like file exists in the repo.
- For gated/private repos, run `huggingface-cli login` first.
