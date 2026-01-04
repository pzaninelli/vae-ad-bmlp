from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import xarray as xr

from vae_ad_bmlp.config import RunConfig, resolve_out_path
from vae_ad_bmlp.data.era5 import daily_aggregate, open_era5_variable, select_months_years

# Import core functions from the original research code (packaged under legacy)
from VAE import train_vae_model, perform_uncertainty_quantification_field


def _split_data(dataset: np.ndarray, per_train_data: float = 0.85, seed: int = 98999):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(dataset.shape[0])
    length_train = int(dataset.shape[0] * per_train_data)
    train_data = dataset[indices[:length_train], :, :]
    val_data = dataset[indices[length_train:], :, :]
    return train_data, val_data


def _fit_scaler(train_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_tensor.mean(dim=0, keepdim=True)
    std = train_tensor.std(dim=0, keepdim=True)
    # avoid zeros
    std = torch.where(std == 0, torch.ones_like(std), std)
    return mean, std


def _save_scaler(path: Path, mean: torch.Tensor, std: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=mean.cpu().numpy(), std=std.cpu().numpy())


def _load_scaler(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    data = np.load(path)
    return torch.from_numpy(data["mean"]).float(), torch.from_numpy(data["std"]).float()


def train_vae(cfg: RunConfig) -> None:
    """Train the stage-1 VAE from a YAML config."""
    out_dir = Path(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) load and prepare ERA5
    da = open_era5_variable(cfg.paths.data_glob, cfg.data)
    da = select_months_years(da, months=cfg.data.months, years=cfg.data.train_years)
    da = daily_aggregate(da, resample=cfg.data.resample, how=cfg.data.daily_agg)

    # 2) convert to numpy (time, lat, lon)
    arr = da.to_numpy().astype(np.float32)

    # 3) split and standardize
    train_data, val_data = _split_data(arr)
    train_t = torch.from_numpy(train_data)
    val_t = torch.from_numpy(val_data)

    mean, std = _fit_scaler(train_t)
    scaler_path = resolve_out_path(out_dir, cfg.paths.vae_scaler)
    _save_scaler(scaler_path, mean, std)

    train_st = ((train_t - mean) / std).unsqueeze(1)
    val_st = ((val_t - mean) / std).unsqueeze(1)

    # 4) train for each latent dim
    config = {
        "lr": cfg.vae.lr,
        "batch_size": cfg.vae.batch_size,
        "vae_beta": cfg.vae.vae_beta,
        "rec_lambda": cfg.vae.rec_lambda,
        "adam_beta1": cfg.vae.adam_beta1,
        "adam_beta2": cfg.vae.adam_beta2,
        "weight_decay": cfg.vae.weight_decay,
        "kl_anneal": cfg.vae.kl_anneal,
        "max_epochs": cfg.vae.max_epochs,
        "hp_search_mode": cfg.vae.hp_search_mode,
    }

    for ld in cfg.vae.latent_dims:
        print(f"[vae-ad-bmlp] Training VAE with latent_dim={ld} ...")
        train_vae_model(
            train_dataset=train_st,
            test_dataset=val_st,
            latent_dim=int(ld),
            num_channels=cfg.vae.num_channels,
            config=config,
            num_workers=4,
        )

    print(f"[vae-ad-bmlp] Saved scaler -> {scaler_path}")


def predict_vae(cfg: RunConfig) -> None:
    """Run VAE uncertainty-quantification and write summary stats to NetCDF.

    This produces a dataset with variables: max/min/mean/std/q5/q25/q50/q75/q95
    with dims (time, lat, lon), in *standardized units*.

    Requirements:
    - cfg.paths.vae_checkpoint must point to a trained Lightning checkpoint
    - cfg.paths.vae_scaler must exist (produced by `train-vae`)
    """
    if not cfg.paths.vae_checkpoint:
        raise ValueError("paths.vae_checkpoint is required for predict-vae")

    out_dir = Path(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load scaler
    scaler_path = resolve_out_path(out_dir, cfg.paths.vae_scaler)
    mean, std = _load_scaler(scaler_path)

    # Load and standardize full historical (or any) period you want to summarize
    da = open_era5_variable(cfg.paths.data_glob, cfg.data)
    da = select_months_years(da, months=cfg.data.months, years=cfg.data.train_years)
    da = daily_aggregate(da, resample=cfg.data.resample, how=cfg.data.daily_agg)

    arr = da.to_numpy().astype(np.float32)
    hist_t = torch.from_numpy(arr)
    hist_st = (hist_t - mean) / std

    time = da.time
    lat = da.lat
    lon = da.lon

    field_target = hist_st.unsqueeze(1)

    # compute summary stats day-by-day (keeps memory manageable)
    max_list, min_list, mean_list, std_list = [], [], [], []
    q5_list, q25_list, q50_list, q75_list, q95_list = [], [], [], [], []

    for iday in range(field_target.shape[0]):
        out = perform_uncertainty_quantification_field(
            fields=field_target[iday][None, ...],
            checkpoint_path=str(cfg.paths.vae_checkpoint),
            num_rep=cfg.bmlp.num_samples,
        )
        out = out.cpu().squeeze(0)  # (samples, lat, lon)

        max_list.append(out.max(dim=0).values)
        min_list.append(out.min(dim=0).values)
        mean_list.append(out.mean(dim=0))
        std_list.append(out.std(dim=0))
        q5_list.append(out.quantile(q=0.05, dim=0))
        q25_list.append(out.quantile(q=0.25, dim=0))
        q50_list.append(out.quantile(q=0.50, dim=0))
        q75_list.append(out.quantile(q=0.75, dim=0))
        q95_list.append(out.quantile(q=0.95, dim=0))

        if (iday + 1) % 50 == 0:
            print(f"[vae-ad-bmlp] predict-vae: {iday+1}/{field_target.shape[0]} days")

    def _stack(xs):
        return torch.stack(xs).cpu().numpy()

    ds = xr.Dataset(
        {
            "max": (("time", "lat", "lon"), _stack(max_list)),
            "min": (("time", "lat", "lon"), _stack(min_list)),
            "mean": (("time", "lat", "lon"), _stack(mean_list)),
            "std": (("time", "lat", "lon"), _stack(std_list)),
            "q5": (("time", "lat", "lon"), _stack(q5_list)),
            "q25": (("time", "lat", "lon"), _stack(q25_list)),
            "q50": (("time", "lat", "lon"), _stack(q50_list)),
            "q75": (("time", "lat", "lon"), _stack(q75_list)),
            "q95": (("time", "lat", "lon"), _stack(q95_list)),
        },
        coords={"time": time.values, "lat": lat.values, "lon": lon.values},
    )

    out_path = resolve_out_path(out_dir, cfg.paths.vae_stats_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path)

    print(f"[vae-ad-bmlp] Wrote VAE stats -> {out_path}")
