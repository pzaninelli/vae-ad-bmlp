from __future__ import annotations

from pathlib import Path

import typer

from vae_ad_bmlp import __version__
from vae_ad_bmlp.config import RunConfig
from vae_ad_bmlp.pipelines.stage1_vae import predict_vae, train_vae
from vae_ad_bmlp.pipelines.stage2_metrics import compute_exceedance, compute_gradients
from vae_ad_bmlp.pipelines.stage2_bmlp import train_bmlp, predict_bmlp

app = typer.Typer(add_completion=False, help="VAE-AD-BMLP: VAE -> loss/PoE metrics -> Bayesian MLP (Beta)")


def _load_cfg(config: Path) -> RunConfig:
    return RunConfig.from_yaml(config)


@app.command("version")
def version() -> None:
    """Print package version."""
    typer.echo(__version__)


@app.command("train-vae")
def cmd_train_vae(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Train the stage-1 VAE."""
    train_vae(_load_cfg(config))


@app.command("predict-vae")
def cmd_predict_vae(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Run VAE prediction / uncertainty quantification and save VAE reconstruction statistics."""
    predict_vae(_load_cfg(config))


@app.command("compute-poe")
def cmd_compute_poe(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Compute probability of exceedance (PoE)."""
    compute_exceedance(_load_cfg(config))


@app.command("compute-gradients")
def cmd_compute_gradients(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Compute spatial gradients of VAE loss metrics (KLD/MSE/total)."""
    compute_gradients(_load_cfg(config))


@app.command("train-bmlp")
def cmd_train_bmlp(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Train the Bayesian MLP (Beta) models (one per gradient metric)."""
    train_bmlp(_load_cfg(config))


@app.command("predict-bmlp")
def cmd_predict_bmlp(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Predict exceedance probabilities + uncertainty with trained Bayesian MLP models."""
    predict_bmlp(_load_cfg(config))


@app.command("run-all")
def cmd_run_all(config: Path = typer.Argument(..., exists=True, readable=True, help="Path to YAML config.")) -> None:
    """Run the full pipeline end-to-end."""
    cfg = _load_cfg(config)
    train_vae(cfg)
    predict_vae(cfg)
    compute_exceedance(cfg)
    compute_gradients(cfg)
    train_bmlp(cfg)
    predict_bmlp(cfg)
