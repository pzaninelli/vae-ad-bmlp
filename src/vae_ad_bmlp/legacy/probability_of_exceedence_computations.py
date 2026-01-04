import xarray as xr
import numpy as np
from numba import float64, guvectorize
import pandas as pd
from tqdm import tqdm

# preprocessing functions for GCM
def prepros_gcm(ds: xr.Dataset) -> xr.Dataset:
    ds=ds.assign_coords({"lon": (((ds.lon + 180) % 360) - 180)})
    ds=ds.sortby("lon")
    lon_correction=2
    border_window=5
    lon_limits=ds.sel(lon=[-22, 45], method="nearest").lon.values
    lat_limits=ds.sel(lat=[27, 72], method="nearest").lat.values
    lon_correction=2
    border_window=5
    ds_europe=ds.sel(lon=slice(lon_limits[0]-border_window, lon_limits[1]+lon_correction+border_window), 
                     lat=slice(lat_limits[0]-border_window, lat_limits[1]+border_window))
    return ds_europe

def open_ds_gcm(path_data: str) -> xr.DataArray:
    ds = xr.open_mfdataset(path_data, preprocess=prepros_gcm)
    tas = ds.tas-273.15
    tas = tas.sel(time=tas.time.dt.month.isin(range(5,9)))
    tas = tas.sel(time=tas.time.dt.year.isin(range(1850,2021)))
    return tas.chunk({'lon': 5, 'lat':10, 'time':-1})

# preprocessing functions for ERA5
def prepros_era(ds: xr.Dataset) -> xr.Dataset:
    ds=ds.assign_coords({"lon": (((ds.lon + 180) % 360) - 180)})
    ds=ds.sortby("lon")
    lon_correction=2
    border_window=5
    lon_limits=ds.sel(lon=[-22, 45], method="nearest").lon.values
    lat_limits=ds.sel(lat=[27, 72], method="nearest").lat.values
    lon_correction=2
    border_window=5
    try:
        ds = ds.sel(plev=50000.0)
    except:
        pass
    ds_europe=ds.sel(lon=slice(lon_limits[0]-border_window, lon_limits[1]+lon_correction+border_window), 
                     lat=slice(lat_limits[0]-border_window, lat_limits[1]+border_window))
    # ds_europe = ds_europe.sel(time=ds_europe.time.dt.month.isin(range(5,10)))
    
    return ds_europe

def open_ds_era(path_data: str) -> xr.DataArray:
    ds = xr.open_mfdataset(path_data, preprocess=prepros_era)
    tas = ds["t2m"]-273.15
    try:
        tas = tas.isel(expver=0)
    except:
        pass
    # tmax = tas.resample(time="1D").max(skipna=True)
    return tas

def postprocess_era(da: xr.DataArray) -> dict:
    """Postprocess the data array to get the historical and natural historical maximas for ERA5

    Args:
        da (xr.DataArray): Data array to postprocess

    Returns:
        dict: Dataset with the historical and natural historical maximas
    """
    ds_max = da.resample(time="1D").max()
    ds_hist_nat_max = ds_max.sel(time=ds_max.time.dt.year.isin(range(1940,1981)))
    ds_hist_nat_max = ds_hist_nat_max.sel(time=ds_hist_nat_max.time.dt.month.isin(range(5,10)))
    ds_hist_max = ds_max.sel(time=ds_max.time.dt.year.isin(range(1981,2023)))
    ds_hist_max = ds_hist_max.sel(time=ds_hist_max.time.dt.month.isin(range(5,10)))
    return {"hist": ds_hist_max, "hist_nat": ds_hist_nat_max}

@guvectorize([(float64[:], float64[:], float64[:])], '(n),(m)->()', nopython=True)
def prob_exceed_1d_nb(x: np.array, y:np.array, out)->None:
    """Computes the probability of exceedance of x over y.

    Args:
        x (np.array): array to contrast
        y (np.array): array of reference
        out (_type_): output array
    """
    nx = x.shape[0]
    ny = y.shape[0]
    Sum = 0
    for j in range(ny):
        for i in range(nx):
            if x[i] < y[j]:
                Sum += 1
    out[0] = Sum / (nx * ny)
    
def prob_exceed(da_x: xr.DataArray, da_y: xr.DataArray) -> xr.DataArray:
    """Computes the probability of exceedance of da_x over da_y.

    Args:
        da_x (xr.DataArray): set to contrast
        da_y (xr.DataArray): Reference set

    Returns:
        xr.DataArray: Map with the probability of exceedance
    """
    return xr.apply_ufunc(
        prob_exceed_1d_nb,
        da_x,
        da_y.rename({"time": "time1"}),
        input_core_dims=[["time"], ["time1"]],
        output_core_dims=[[]],
        vectorize=True
    )
    

if __name__ == "__main__":
    import argparse
    from vae_ad_bmlp.config import RunConfig
    from vae_ad_bmlp.pipelines.stage2_metrics import compute_exceedance

    parser = argparse.ArgumentParser(description="Compute probability of exceedance (config-driven).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = RunConfig.from_yaml(args.config)
    compute_exceedance(cfg)
