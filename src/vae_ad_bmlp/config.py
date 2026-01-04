from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a dict."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class RegionConfig:
    """Spatial subset configuration.

    Defaults match the region used in your research scripts.
    """

    lon_min: float = -22.0
    lon_max: float = 45.0
    lat_min: float = 27.0
    lat_max: float = 72.0
    border_window: float = 5.0
    lon_correction: float = 2.0

    # for pressure-level variables; ignored for surface variables.
    plev: Optional[float] = 50000.0


@dataclass
class GridConfig:
    """Grid/patch assumptions used across the pipeline."""

    # patch size used by the stage-1 VAE.
    patch_shape: Tuple[int, int] = (2, 2)

    # expected full spatial grid size (lat x lon) for stage-2 (BMLP) inputs/targets.
    lat_points: int = 28
    lon_points: int = 40


@dataclass
class DataConfig:
    """Data preparation settings."""

    variable: str = "t2m"

    # convert Kelvin -> Celsius when using ERA5 temperature fields.
    to_celsius: bool = True

    # months to keep (1-12). Default matches May-Sep inclusive.
    months: List[int] = [5, 6, 7, 8, 9]

    # base / "natural" / counterfactual period used to standardize and to define the reference distribution.
    train_years: Tuple[int, int] = (1940, 1980)

    # factual period used for PoE and downstream training.
    hist_years: Tuple[int, int] = (1981, 2022)

    # daily aggregation
    resample: str = "1D"
    daily_agg: str = "max"  # "max" is what you use for daily Tmax

    region: RegionConfig = RegionConfig()


@dataclass
class Paths:
    """I/O paths used by the CLI pipelines."""

    # e.g. "/data/era5/t2m_*.nc"
    data_glob: str

    # base output directory for all artifacts.
    out_dir: str = "outputs"

    # stage-1 VAE checkpoint (.ckpt) used for prediction/gradients.
    vae_checkpoint: Optional[str] = None

    # saved standardization parameters (npz with keys: mean, std).
    vae_scaler: str = "vae_scaler.npz"

    # stage outputs (relative to out_dir unless absolute)
    vae_stats_out: str = "vae_stats.nc"
    poe_out: str = "probability_of_exceedance.nc"
    gradients_out: str = "loss_gradients.nc"

    # stage-2 artifacts
    bmlp_param_store_out: str = "bmlp_params.pt"
    bmlp_predictions_out: str = "bmlp_predictions.nc"

    # optional explicit inputs (otherwise inferred from previous outputs)
    bmlp_metrics_in: Optional[str] = None
    bmlp_target_in: Optional[str] = None


@dataclass
class VAEConfig:
    # allow running a sensitivity study over multiple latent dimensions.
    latent_dims: List[int] = [100]

    num_channels: int = 1
    lr: float = 1e-4
    batch_size: int = 128
    vae_beta: float = 1.0
    rec_lambda: float = 1.0
    adam_beta1: float = 0.7
    adam_beta2: float = 0.5
    weight_decay: float = 1e-5
    kl_anneal: bool = True
    max_epochs: int = 100

    # if true, you can still call the internal `hp_search()` from your legacy module.
    hp_search_mode: bool = False


@dataclass
class MetricsConfig:
    """Stage-2 feature/target computation."""

    # how many time steps to process per chunk when computing gradients.
    grad_chunk_size: int = 16


@dataclass
class BMLPConfig:
    """Bayesian MLP (Pyro) hyperparams."""

    hidden_dim: int = 50
    lr: float = 1e-3
    num_iterations: int = 5000

    # posterior predictive samples.
    num_samples: int = 200

    # we export both (q25, q75) and optionally a wider interval.
    alpha: float = 0.05

    # which gradient/metric variable to use from `gradients_out`.
    metric_var: str = "total_hist_grad"


@dataclass
class RunConfig:
    paths: Paths
    data: DataConfig = DataConfig()
    grid: GridConfig = GridConfig()
    vae: VAEConfig = VAEConfig()
    metrics: MetricsConfig = MetricsConfig()
    bmlp: BMLPConfig = BMLPConfig()

    # when true, the CLI will run your original scripts via `runpy`.
    legacy_mode: bool = False

    @staticmethod
    def from_yaml(path: str | Path) -> "RunConfig":
        cfg = load_yaml(path)

        paths = Paths(**cfg.get("paths", {}))

        # nested dataclasses
        region = RegionConfig(**(cfg.get("data", {}).get("region", {}) or {}))
        data_dict = dict(cfg.get("data", {}) or {})
        data_dict["region"] = region
        data = DataConfig(**data_dict)

        grid = GridConfig(**(cfg.get("grid", {}) or {}))
        vae = VAEConfig(**(cfg.get("vae", {}) or {}))
        metrics = MetricsConfig(**(cfg.get("metrics", {}) or {}))
        bmlp = BMLPConfig(**(cfg.get("bmlp", {}) or {}))

        legacy_mode = bool(cfg.get("legacy_mode", False))
        return RunConfig(paths=paths, data=data, grid=grid, vae=vae, metrics=metrics, bmlp=bmlp, legacy_mode=legacy_mode)


def resolve_out_path(out_dir: str | Path, maybe_relative: str) -> Path:
    """Resolve `maybe_relative` inside `out_dir` unless it's already absolute."""
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return Path(out_dir) / p
