from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import xarray as xr
import pyro
import pyro.distributions as dist
import torch.nn.functional as F
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.infer.autoguide import AutoDiagonalNormal
from tqdm import tqdm

from vae_ad_bmlp.config import RunConfig
from vae_ad_bmlp.legacy.BayesNN_Beta import BayesianBetaNN


def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _standardize_x(x: torch.Tensor) -> torch.Tensor:
    # standardize over time (batch) dimension
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True)
    std = torch.where(std == 0, torch.ones_like(std), std)
    return (x - mean) / std


def _make_beta_model(hidden_dim: int, lat_dim: int, lon_dim: int):
    bnn = BayesianBetaNN(
        input_dim=lat_dim * lon_dim,
        hidden_dim=hidden_dim,
        lat_dim=lat_dim,
        lon_dim=lon_dim,
    )

    def model(x, y=None):
        alpha, beta = bnn(x)
        with pyro.plate("data", x.shape[0]):
            pyro.sample("obs", dist.Beta(alpha, beta).to_event(2), obs=y)

    return model


def _predict_samples(model, guide, x: torch.Tensor, num_samples: int) -> torch.Tensor:
    predictive = Predictive(model=model, guide=guide, num_samples=num_samples, return_sites=["obs"])
    return predictive(x)["obs"]  # (S, T, lat, lon)


def _summarize_samples(samples: torch.Tensor, alpha: float):
    mean = samples.mean(dim=0)
    q25 = torch.quantile(samples, q=0.25, dim=0)
    q75 = torch.quantile(samples, q=0.75, dim=0)
    lo = torch.quantile(samples, q=alpha / 2.0, dim=0)
    hi = torch.quantile(samples, q=1.0 - alpha / 2.0, dim=0)
    return mean, q25, q75, lo, hi


def train_bmlp(cfg: RunConfig) -> None:
    """Train one Bayesian Beta MLP per gradient metric and save Pyro ParamStore files."""
    out_dir = _ensure_dir(cfg.paths.bmlp_dir)

    prob = xr.load_dataset(Path(cfg.paths.poe_nc))["prob_exceed"]
    metrics = xr.load_dataset(Path(cfg.paths.grads_nc))
    prob, metrics = xr.align(prob, metrics, join="inner")

    time = prob.time
    lat = prob.lat
    lon = prob.lon

    for name in list(metrics.data_vars):
        print(f"[bmlp] training metric: {name}")
        X = torch.from_numpy(metrics[name].to_numpy().astype(np.float32))
        Y = torch.from_numpy(prob.to_numpy().astype(np.float32))

        # ensure [0,1] for Beta obs
        Y = torch.clamp(Y, 1e-6, 1.0 - 1e-6)

        X_st = _standardize_x(X)

        model = _make_beta_model(cfg.bmlp.hidden_dim, int(lat.size), int(lon.size))
        guide = AutoDiagonalNormal(model)

        pyro.clear_param_store()
        optimizer = pyro.optim.Adam({"lr": float(cfg.bmlp.lr)})
        svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

        for i in tqdm(range(int(cfg.bmlp.num_iterations)), desc=f"SVI({name})"):
            loss = svi.step(X_st, Y)
            if (i + 1) % 500 == 0:
                print(f"  iter={i+1} loss={loss:.3f}")

        model_path = out_dir / f"model_{name}_beta.pt"
        pyro.get_param_store().save(str(model_path))
        print(f"[bmlp] saved model -> {model_path}")


def predict_bmlp(cfg: RunConfig) -> None:
    """Generate predictive mean + uncertainty from saved BMLP ParamStore files."""
    out_dir = _ensure_dir(cfg.paths.bmlp_dir)

    prob = xr.load_dataset(Path(cfg.paths.poe_nc))["prob_exceed"]
    metrics = xr.load_dataset(Path(cfg.paths.grads_nc))
    prob, metrics = xr.align(prob, metrics, join="inner")

    time = prob.time
    lat = prob.lat
    lon = prob.lon

    for name in list(metrics.data_vars):
        model_path = out_dir / f"model_{name}_beta.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model for {name}: {model_path}. Run `train-bmlp` first.")

        X = torch.from_numpy(metrics[name].to_numpy().astype(np.float32))
        X_st = _standardize_x(X)

        model = _make_beta_model(cfg.bmlp.hidden_dim, int(lat.size), int(lon.size))
        guide = AutoDiagonalNormal(model)

        pyro.clear_param_store()
        pyro.get_param_store().load(str(model_path))

        samples = _predict_samples(model, guide, X_st, num_samples=int(cfg.bmlp.num_samples))
        mean, q25, q75, lo, hi = _summarize_samples(samples, alpha=float(cfg.bmlp.alpha))

        ds = xr.Dataset(
            {
                "mean_pred": (["time", "lat", "lon"], mean.detach().numpy()),
                "q25": (["time", "lat", "lon"], q25.detach().numpy()),
                "q75": (["time", "lat", "lon"], q75.detach().numpy()),
                "ci_low": (["time", "lat", "lon"], lo.detach().numpy()),
                "ci_high": (["time", "lat", "lon"], hi.detach().numpy()),
            },
            coords={"time": time.values, "lat": lat.values, "lon": lon.values},
        )

        out_nc = out_dir / f"predictions_{name}_beta.nc"
        ds.to_netcdf(out_nc)
        print(f"[bmlp] wrote predictions -> {out_nc}")
