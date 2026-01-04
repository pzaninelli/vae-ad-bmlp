from __future__ import annotations

from typing import Optional

import xarray as xr

from vae_ad_bmlp.config import DataConfig


def _subset_region(ds: xr.Dataset, data_cfg: DataConfig) -> xr.Dataset:
    """Normalize longitudes and select a region.

    The defaults replicate the Euro-centric selection used in the original scripts.
    """
    r = data_cfg.region

    # normalize to [-180, 180)
    ds = ds.assign_coords({"lon": (((ds.lon + 180) % 360) - 180)})
    ds = ds.sortby("lon")

    lon_limits = ds.sel(lon=[r.lon_min, r.lon_max], method="nearest").lon.values
    lat_limits = ds.sel(lat=[r.lat_min, r.lat_max], method="nearest").lat.values

    ds = ds.sel(
        lon=slice(lon_limits[0] - r.border_window, lon_limits[1] + r.lon_correction + r.border_window),
        lat=slice(lat_limits[0] - r.border_window, lat_limits[1] + r.border_window),
    )

    # optional pressure level selection (for plev datasets)
    if r.plev is not None and "plev" in ds.dims:
        try:
            ds = ds.sel(plev=float(r.plev))
        except Exception:
            pass

    return ds


def open_era5_variable(data_glob: str, data_cfg: DataConfig) -> xr.DataArray:
    """Open ERA5 files and return a processed DataArray."""

    def _preprocess(ds: xr.Dataset) -> xr.Dataset:
        return _subset_region(ds, data_cfg)

    ds = xr.open_mfdataset(data_glob, preprocess=_preprocess)

    if data_cfg.variable not in ds:
        raise KeyError(
            f"Variable '{data_cfg.variable}' not found in dataset. Available: {list(ds.data_vars)}"
        )

    da = ds[data_cfg.variable]

    # ERA5 t2m is Kelvin; convert to Celsius.
    if data_cfg.to_celsius:
        da = da - 273.15

    # expver dimension
    if "expver" in da.dims:
        try:
            da = da.isel(expver=0)
        except Exception:
            pass

    return da


def daily_aggregate(da: xr.DataArray, resample: str = "1D", how: str = "max") -> xr.DataArray:
    """Aggregate to daily statistics."""
    if how == "max":
        return da.resample(time=resample).max()
    if how == "mean":
        return da.resample(time=resample).mean()
    raise ValueError(f"Unsupported daily aggregation: {how}")


def select_months_years(
    da: xr.DataArray,
    months: Optional[list[int]] = None,
    years: Optional[tuple[int, int]] = None,
) -> xr.DataArray:
    if years is not None:
        y0, y1 = years
        da = da.sel(time=da.time.dt.year.isin(range(int(y0), int(y1) + 1)))
    if months is not None:
        da = da.sel(time=da.time.dt.month.isin([int(m) for m in months]))
    return da
