"""Write a tiny heat-diffusion dataset in The Well format for the walrus-tusk demo.

Each trajectory is a Gaussian blob of heat spreading on a 2D grid. The exact
solution of the heat equation is used, so no solver is needed:

    T(r, t) = A * s0^2 / s(t)^2 * exp(-r^2 / s(t)^2),   s(t)^2 = s0^2 + 4 D t

Trajectories differ in blob position and diffusivity D, which is stored as a
constant field so latent plots can be colored by it.

Usage:
    python examples/demo/make_demo_data.py [--output-root examples/demo/data]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

DATASET_ID = "heat_diffusion_demo"
SPLITS = {"train": 6, "valid": 2, "test": 2}
GRID = 32
N_STEPS = 20
DT = 1.0
SIGMA0 = 0.06
AMPLITUDE = 1.0
DIFFUSIVITY_RANGE = (2.0e-5, 2.0e-4)


def heat_trajectory(center: np.ndarray, diffusivity: float) -> np.ndarray:
    coords = np.linspace(0.0, 1.0, GRID, dtype=np.float64)
    x, y = np.meshgrid(coords, coords, indexing="ij")
    r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
    t = np.arange(N_STEPS, dtype=np.float64)[:, None, None] * DT
    s2 = SIGMA0**2 + 4.0 * diffusivity * t
    return (AMPLITUDE * SIGMA0**2 / s2 * np.exp(-r2 / s2)).astype(np.float32)


def write_sample(path: Path, temperature: np.ndarray, diffusivity: float) -> None:
    spatial_dims = ["x", "y"]
    spatial_shape = temperature.shape[1:]
    with h5py.File(path, "w") as f:
        f.attrs["dataset_name"] = DATASET_ID
        f.attrs["grid_type"] = "cartesian"
        f.attrs["n_spatial_dims"] = 2
        f.attrs["n_trajectories"] = 1
        f.attrs["simulation_parameters"] = ["diffusivity"]
        f.attrs["diffusivity"] = diffusivity

        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = spatial_dims
        time = dims.create_dataset("time", data=np.arange(N_STEPS, dtype=np.float32) * DT)
        time.attrs["time_varying"] = True
        time.attrs["sample_varying"] = False
        for i, name in enumerate(spatial_dims):
            dim = dims.create_dataset(name, data=np.linspace(0.0, 1.0, spatial_shape[i], dtype=np.float32))
            dim.attrs["time_varying"] = False
            dim.attrs["sample_varying"] = False

        boundaries = f.create_group("boundary_conditions")
        for i, name in enumerate(spatial_dims):
            bc = boundaries.create_group(f"{name}_open")
            bc.create_dataset("mask", data=np.ones(spatial_shape[i], dtype=np.int8))
            bc.attrs["bc_type"] = "OPEN"
            bc.attrs["associated_dims"] = [name]
            bc.attrs["associated_fields"] = []
            bc.attrs["sample_varying"] = False
            bc.attrs["time_varying"] = False

        scalars = f.create_group("scalars")
        scalars.attrs["field_names"] = ["diffusivity"]
        scalar = scalars.create_dataset("diffusivity", data=np.float32(diffusivity))
        scalar.attrs["sample_varying"] = False
        scalar.attrs["time_varying"] = False

        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = ["temperature", "diffusivity"]
        temp = t0.create_dataset("temperature", data=temperature[None, ...])
        temp.attrs["dim_varying"] = np.ones(2, dtype=bool)
        temp.attrs["sample_varying"] = True
        temp.attrs["time_varying"] = True
        diff = t0.create_dataset("diffusivity", data=np.full(spatial_shape, diffusivity, dtype=np.float32))
        diff.attrs["dim_varying"] = np.ones(2, dtype=bool)
        diff.attrs["sample_varying"] = False
        diff.attrs["time_varying"] = False
        f.create_group("t1_fields").attrs["field_names"] = []
        f.create_group("t2_fields").attrs["field_names"] = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory that will contain <dataset_id>/data/{train,valid,test}/",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    dataset_root = args.output_root / DATASET_ID / "data"
    index = 0
    for split, count in SPLITS.items():
        split_dir = dataset_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(count):
            center = rng.uniform(0.3, 0.7, size=2)
            diffusivity = float(rng.uniform(*DIFFUSIVITY_RANGE))
            write_sample(split_dir / f"sample_{index:07d}.hdf5", heat_trajectory(center, diffusivity), diffusivity)
            index += 1
    print(f"Wrote {index} trajectories to {dataset_root}")


if __name__ == "__main__":
    main()
