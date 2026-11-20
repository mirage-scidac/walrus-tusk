"""Top-level walrus-tusk package."""

from walrus_tusk.api import RolloutVisualization, render_rollout_video, render_rollout_visuals
from walrus_tusk.cli.finetune import run_finetune
from walrus_tusk.cli.render_config import render_config
from walrus_tusk.core.dataset_selector import DatasetSelector, HDF5Layout, PredictionSample
from walrus_tusk.core.latent_events import EventSpec, load_event_spec
from walrus_tusk.core.latent_extraction import extract_latents
from walrus_tusk.core.latent_probe import probe_latent_decodability
from walrus_tusk.core.latent_projection import plot_latent_projection
from walrus_tusk.core.latent_teacher_drift import plot_latent_teacher_drift
from walrus_tusk.core.latent_velocity import plot_latent_velocity
from walrus_tusk.core.predictor import WalrusPredictor, export_model_bundle
from walrus_tusk.core.rendering import render_walrus_config
from walrus_tusk.core.rollout import RolloutResult
from walrus_tusk.core.rollout_runner import rollout, run_rollout_from_checkpoint

__all__ = [
    "DatasetSelector",
    "EventSpec",
    "HDF5Layout",
    "PredictionSample",
    "RolloutResult",
    "RolloutVisualization",
    "WalrusPredictor",
    "core",
    "export_model_bundle",
    "extract_latents",
    "load_event_spec",
    "plot_latent_projection",
    "plot_latent_teacher_drift",
    "plot_latent_velocity",
    "probe_latent_decodability",
    "render_config",
    "render_rollout_video",
    "render_rollout_visuals",
    "render_walrus_config",
    "rollout",
    "run_finetune",
    "run_rollout_from_checkpoint",
]
