from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from tqdm import tqdm

from vae_ad_bmlp.config import RunConfig, resolve_out_path
from vae_ad_bmlp.data.era5 import daily_aggregate, open_era5_variable, select_months_years


def _prob_exceed_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Probability that x is less than y (as in the original implementation).

    For a single day x (shape 1) vs a reference sample y (shape N), this becomes:
        P(x < y)
    """
    x = x.reshape(-1)
    y = y.reshape(-1)
    return float(np.mean(x[:, None] < y[None, :]))


def compute_exceedance(cfg: RunConfig) -> None:
    """Compute probability of exceedance (PoE) over a reference/base period.

    Output is a DataArray named 'prob_exceed' with dims (time, lat, lon)
    for the historical period defined in cfg.data.hist_years.

    Reference distribution is cfg.data.train_years.
    """
    out_dir = Path(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    da = open_era5_variable(cfg.paths.data_glob, cfg.data)
    da = daily_aggregate(da, resample=cfg.data.resample, how=cfg.data.daily_agg)

    # reference sample (factual / counterfactual)
    ref = select_months_years(da, months=cfg.data.months, years=cfg.data.train_years).compute()

    # days to score (factual)
    hist = select_months_years(da, months=cfg.data.months, years=cfg.data.hist_years).compute()

    ref_np = ref.to_numpy().astype(np.float64)
    hist_np = hist.to_numpy().astype(np.float64)

    out = np.empty((hist_np.shape[0], hist_np.shape[1], hist_np.shape[2]), dtype=np.float32)

    for it in tqdm(range(hist_np.shape[0]), desc="PoE days"):
        # hist_np[it] is (lat, lon)
        # for each grid point, compare scalar x to ref distribution y
        x = hist_np[it]
        # vectorized compute: for each pixel p, P(x_p < y_p over time)
        out[it] = (x[None, :, :] < ref_np).mean(axis=0)

    ds_out = xr.Dataset(
        {"prob_exceed": (("time", "lat", "lon"), out)},
        coords={"time": hist.time.values, "lat": hist.lat.values, "lon": hist.lon.values},
    )

    out_path = resolve_out_path(out_dir, cfg.paths.poe_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds_out.to_netcdf(out_path)
    print(f"[vae-ad-bmlp] Wrote PoE -> {out_path}")


# ---------
# Loss gradients
# ---------


def compute_gradients(cfg: RunConfig) -> None:
    """Compute spatial gradients of loss components w.r.t. input fields.

    This uses:
    - standardized historical fields X(t, lat, lon)
    - VAE reconstruction mean mu_hat(t, lat, lon) from `paths.vae_stats_out`

    and computes gradients for:
    - KLD term in the VAE latent space
    - MSE between (X*std) and (mu_hat*std) in physical units
    - total = KLD + MSE

    Output variables:
      kld_hist_grad, mle_hist_grad, total_hist_grad  (dims: time, lat, lon)
    """
    if not cfg.paths.vae_checkpoint:
        raise ValueError("paths.vae_checkpoint is required for compute-gradients")

    out_dir = Path(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load scaler
    scaler_path = resolve_out_path(out_dir, cfg.paths.vae_scaler)
    scaler = np.load(scaler_path)
    mean = torch.from_numpy(scaler["mean"]).float()
    std = torch.from_numpy(scaler["std"]).float()

    da = open_era5_variable(cfg.paths.data_glob, cfg.data)
    da = daily_aggregate(da, resample=cfg.data.resample, how=cfg.data.daily_agg)
    hist = select_months_years(da, months=cfg.data.months, years=cfg.data.hist_years)

    # standardize
    hist_np = hist.to_numpy().astype(np.float32)
    hist_t = torch.from_numpy(hist_np)
    hist_st = (hist_t - mean) / std  # (time, lat, lon)

    # load VAE reconstruction statistics
    stats_path = resolve_out_path(out_dir, cfg.paths.vae_stats_out)
    stats = xr.load_dataset(stats_path)
    recons_mean = stats["mean"]

    # align by time if needed
    if "time" in recons_mean.dims and recons_mean.sizes["time"] != hist.sizes["time"]:
        # Try aligning on time coordinate intersection
        recons_mean, hist = xr.align(recons_mean, hist, join="inner")
        hist_np = hist.to_numpy().astype(np.float32)
        hist_t = torch.from_numpy(hist_np)
        hist_st = (hist_t - mean) / std

    recons_np = recons_mean.to_numpy().astype(np.float32)
    recons_t = torch.from_numpy(recons_np)

    # load the VAE model once
    from vae_ad_bmlp.legacy.VAE import VAE as VAEModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VAEModel.load_from_checkpoint(str(cfg.paths.vae_checkpoint)).to(device)
    model.eval()

    mse = torch.nn.MSELoss(reduction="mean")

    T = hist_st.shape[0]
    chunk = int(cfg.metrics.grad_chunk_size)

    kld_grads = []
    mle_grads = []
    total_grads = []

    for t0 in tqdm(range(0, T, chunk), desc="Gradient chunks"):
        t1 = min(T, t0 + chunk)
        x = hist_st[t0:t1].to(device).requires_grad_(True)  # (chunk, lat, lon)
        x_in = x.unsqueeze(1)  # (chunk, 1, lat, lon)

        # forward -> mu/logvar to compute KLD
        mu, logvar, _ = model.forward(x_in)
        kld = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum()
        kld.backward(retain_graph=True)
        kld_grads.append(x.grad.detach().cpu().clone())
        x.grad.zero_()

        # MSE in physical units
        y = recons_t[t0:t1].to(device)
        mle_loss = mse(x * std.to(device), y * std.to(device))
        mle_loss.backward(retain_graph=True)
        mle_grads.append(x.grad.detach().cpu().clone())
        x.grad.zero_()

        # total
        mu2, logvar2, _ = model.forward(x_in)
        kld2 = (-0.5 * (1 + logvar2 - mu2.pow(2) - logvar2.exp())).sum()
        total_loss = kld2 + mse(x * std.to(device), y * std.to(device))
        total_loss.backward()
        total_grads.append(x.grad.detach().cpu().clone())

    kld_grad = torch.cat(kld_grads, dim=0).numpy()
    mle_grad = torch.cat(mle_grads, dim=0).numpy()
    total_grad = torch.cat(total_grads, dim=0).numpy()

    ds_out = xr.Dataset(
        {
            "kld_hist_grad": (("time", "lat", "lon"), kld_grad),
            "mle_hist_grad": (("time", "lat", "lon"), mle_grad),
            "total_hist_grad": (("time", "lat", "lon"), total_grad),
        },
        coords={"time": hist.time.values, "lat": hist.lat.values, "lon": hist.lon.values},
    )

    out_path = resolve_out_path(out_dir, cfg.paths.gradients_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds_out.to_netcdf(out_path)

    print(f"[vae-ad-bmlp] Wrote gradients: {out_path}")
