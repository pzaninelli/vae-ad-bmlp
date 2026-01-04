import torch
import torch.nn as nn
import numpy as np
import xarray as xr
from tqdm import tqdm
import os
import time
from typing import Union
import dask
from VAE import perform_uncertainty_quantification_field

def save_intermediate_results(filename, **kwargs):
    np.savez(filename, **kwargs)

def load_intermediate_results(filename):
    if os.path.exists(filename):
        data = np.load(filename)
        return {key: data[key] for key in data.files}
    return None

def prepros(ds: xr.Dataset) -> xr.Dataset:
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

def open_ds(path_data: str) -> xr.DataArray:
    ds = xr.open_mfdataset(path_data, preprocess=prepros)
    tas = ds["t2m"]-273.15
    try:
        tas = tas.isel(expver=0)
    except:
        pass
    # tmax = tas.resample(time="1D").max(skipna=True)
    return tas

def split_data(dataset: np.ndarray, per_train_data: float = 0.85, seed: int = 98999)-> Union[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    indices = np.random.permutation(dataset.shape[0])
    length_train = int(dataset.shape[0]*per_train_data) # take the 85% for train and the remainder 15% for evaluation
    train_data, val_data = dataset[indices[:length_train], :, :], dataset[indices[length_train:], :, :]
    return train_data, val_data

def VAE_recons_statistics(da: xr.DataArray, model_path: str, longitude_name: str = 'lon', latitude_name: str = "lat", time_name: str = "time",
               num_rep: int = 10000, checkpoint_file: str = "checkpoint_stats_vae_era5.npz") -> xr.Dataset:
    """Function to compute the statistics of the VAE reconstruction

    Args:
        da (xr.DataArray): data array
        model_path (str): model path
        longitude_name (str, optional): Longitude variable name. Defaults to 'lon'.
        latitude_name (str, optional): Latitude variable name. Defaults to "lat".
        time_name (str, optional): Time variable name. Defaults to "time".
        num_rep (int, optional): Number of samples. Defaults to 10000.
        checkpoint_file (str, optional): File to save intermediate results. Defaults to "checkpoint_stats_vae.npz".

    Returns:
        xr.Dataset: Dataset with the statistics
    """
    lon = da[longitude_name]
    lat = da[latitude_name]
    time = da[time_name]
    field_target = torch.from_numpy(da.to_numpy()).unsqueeze(1)
    # Load intermediate results if they exist
    intermediate_results = load_intermediate_results(checkpoint_file)
    if intermediate_results:
        max_t = [torch.tensor(x) for x in intermediate_results['max_t']]
        min_t = [torch.tensor(x) for x in intermediate_results['min_t']]
        mean_t = [torch.tensor(x) for x in intermediate_results['mean_t']]
        std_t = [torch.tensor(x) for x in intermediate_results['std_t']]
        q5_t = [torch.tensor(x) for x in intermediate_results['q5_t']]
        q25_t = [torch.tensor(x) for x in intermediate_results['q25_t']]
        q50_t = [torch.tensor(x) for x in intermediate_results['q50_t']]
        q75_t = [torch.tensor(x) for x in intermediate_results['q75_t']]
        q95_t = [torch.tensor(x) for x in intermediate_results['q95_t']]
        start_day = len(max_t)
    else:
        max_t = []
        min_t = []
        mean_t = []
        std_t = []
        q5_t = []
        q25_t = []
        q50_t = []
        q75_t = []
        q95_t = []
        start_day = 0
    try:    
        for iday in tqdm(range(start_day, len(time)), desc="Processing days"):
            out = perform_uncertainty_quantification_field(fields=field_target[iday][None,...],
                                                        checkpoint_path= model_path, 
                                                        num_rep = num_rep)
            print(f"Day {iday} of {len(time)} done!")
            out = out.cpu() # move tensor to CPU to save GPU memory   
            max_t.append(out.squeeze().max(dim=0).values)
            min_t.append(out.squeeze().min(dim=0).values)
            mean_t.append(out.squeeze().mean(dim=0))
            std_t.append(out.squeeze().std(dim=0))
            q5_t.append(out.squeeze().quantile(q=0.05, dim=0))
            q25_t.append(out.squeeze().quantile(q=0.25, dim=0))
            q50_t.append(out.squeeze().quantile(q=0.50, dim=0))
            q75_t.append(out.squeeze().quantile(q=0.75, dim=0))
            q95_t.append(out.squeeze().quantile(q=0.95, dim=0))

            # Clear CUDA cache
            torch.cuda.empty_cache()
            
    except Exception as e:
        # Save intermediate results if an exception occurs
        save_intermediate_results(checkpoint_file, max_t=np.array(max_t), min_t=np.array(min_t), mean_t=np.array(mean_t),
                                  std_t=np.array(std_t), q5_t=np.array(q5_t), q25_t=np.array(q25_t), q50_t=np.array(q50_t),
                                  q75_t=np.array(q75_t), q95_t=np.array(q95_t))
        raise e  # Re-raise the exception after saving
        
    # stack the results in time dimension
    max_t = torch.stack(max_t)
    min_t = torch.stack(min_t)
    mean_t = torch.stack(mean_t)
    std_t = torch.stack(std_t)
    q5_t = torch.stack(q5_t)
    q25_t = torch.stack(q25_t)
    q50_t = torch.stack(q50_t)
    q75_t = torch.stack(q75_t)
    q95_t = torch.stack(q95_t)
    # convert to numpy
    max_t = max_t.cpu().numpy()
    min_t = min_t.cpu().numpy()
    mean_t = mean_t.cpu().numpy()
    std_t = std_t.cpu().numpy()
    q5_t = q5_t.cpu().numpy()
    q25_t = q25_t.cpu().numpy()
    q50_t = q50_t.cpu().numpy()
    q75_t = q75_t.cpu().numpy()
    q95_t = q95_t.cpu().numpy()
    
    field_stats = xr.Dataset(
        {
            "max": (["time", "lat", "lon"], max_t),
            "min": (["time", "lat", "lon"], min_t),
            "mean": (["time", "lat", "lon"], mean_t),
            "std": (["time", "lat", "lon"], std_t),
            "q5": (["time", "lat", "lon"], q5_t),
            "q25": (["time", "lat", "lon"], q25_t),
            "q50": (["time", "lat", "lon"], q50_t),
            "q75": (["time", "lat", "lon"], q75_t),
            "q95": (["time", "lat", "lon"], q95_t)
        },
        coords={
        'time': ('time',time.values),
        'lat': ('lat',lat.values),
        'lon': ('lon',lon.values)
    }
    )
    # Adding attributes
    field_stats['max'].attrs['description'] = 'Maximum values'
    field_stats['min'].attrs['description'] = 'Minimum values'
    field_stats['mean'].attrs['description'] = 'Mean values'
    field_stats['std'].attrs['description'] = 'Standard deviation'
    field_stats['q5'].attrs['description'] = '5th percentile'
    field_stats['q25'].attrs['description'] = '25th percentile'
    field_stats['q50'].attrs['description'] = 'Median (50th percentile)'
    field_stats['q75'].attrs['description'] = '75th percentile'
    field_stats['q95'].attrs['description'] = '95th percentile'
    return field_stats

def prepare_data(path_data: str)-> xr.DataArray:
    """Function to prepare the data for the VAE reconstruction statistics

    Args:
        path_data (str): Path of the data

    Returns:
        xr.DataArray: DataArray with the standarized data
    """
    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        ds=open_ds(path_data)
    ds_nat = ds.sel(time=ds.time.dt.year.isin(range(1940,1981))).resample(time="1D").max()
    tmax_cf = ds_nat.sel(time=ds_nat.time.dt.month.isin(range(5,10)))
    t2max_n = tmax_cf.to_numpy()
    t2max_n = t2max_n.astype(np.float32)
    train_data, _ = split_data(t2max_n)
    tas_tensor_train=torch.from_numpy(train_data)
    means=tas_tensor_train.mean(dim=0, keepdim=True)
    stds=tas_tensor_train.std(dim=0, keepdim=True)
    ds_hist = ds.sel(time=ds.time.dt.year.isin(range(1940,1981))).resample(time="1D").max()
    tmax_hist = ds_hist.sel(time=ds_hist.time.dt.month.isin(range(5,10)))
    t2max_hist = tmax_hist.to_numpy().astype(np.float32)
    tas_tensor_hist = torch.from_numpy(t2max_hist)
    tas_tensor_hist_st = (tas_tensor_hist-means)/stds
    tas_hist_st = xr.DataArray(
    data=tas_tensor_hist_st.numpy(),
    dims=["time","lat", "lon"],
    coords={
        'time': (['time'], tmax_hist.time.values),
        'lat': (['lat'], tmax_hist.lat.values),
        'lon': (['lon'], tmax_hist.lon.values) 
    },
    name="tas_st_hist",
    attrs={
        'short_name': "tas_hist_st",
        'long_name': "Standarized Temperature at surface for Historical run",
        'model': "ERA5"
    }
    )
    return tas_hist_st


if __name__ == "__main__":
    import argparse
    from vae_ad_bmlp.config import RunConfig
    from vae_ad_bmlp.pipelines.stage1_vae import predict_vae

    parser = argparse.ArgumentParser(description="VAE prediction/UQ (config-driven).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = RunConfig.from_yaml(args.config)
    predict_vae(cfg)
