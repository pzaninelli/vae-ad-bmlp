import torch
import torch.nn as nn
import numpy as np
import xarray as xr
import math
import pandas as pd
from scipy.stats import t, f
from VAE import get_latent_space_kld_v2, perform_uncertainty_quantification_field
mle = nn.MSELoss(reduction='mean')

from typing import Union
# from scipy.stats import gaussian_kde

from numba import float32,float64, int64, bool_, guvectorize
import numba as nb

def VAE_recons(da: xr.DataArray, model_path: str, longitude_name: str = 'lon', latitude_name: str = "lat", time_name: str = "time",
               num_rep: int = 10000) -> xr.DataArray:
    lon = da[longitude_name]
    lat = da[latitude_name]
    time = da[time_name]
    field_target = torch.from_numpy(da.to_numpy()).unsqueeze(1)
    field_sampling = []
    for iday in range(len(time)):
        out = perform_uncertainty_quantification_field(fields=field_target[iday][None,...],
                                                       checkpoint_path= model_path, 
                                                       num_rep = num_rep)
        field_sampling.append(out.squeeze())
    
    field_sampling = torch.stack(field_sampling)
    field_sampling = field_sampling.cpu().numpy()
    field_sampling = xr.DataArray(
        data = field_sampling,
        dims=["time", "sample", "lat", "lon"],
        coords={
        'time': time.values,
        'sample': np.arange(num_rep),
        'lat': lat.values,
        'lon': lon.values
    }
    )
    return field_sampling

def loss_gradient_computation(hist: xr.DataArray, recons_hist: xr.DataArray, stds: torch.Tensor ,checkpoint_path: str)-> xr.Dataset:
    """Compute the gradients of the KLD and MLE losses with respect to the input field.

    Args:
        hist (xr.DataArray): Historical field
        recons_hist (xr.DataArray): Reconstructed historical field
        stds (torch.Tensor): Standard deviations of the training field
        checkpoint_path (str): Path to the VAE model checkpoint.

    Returns:
        xr.Dataset: Dataset containing the gradients of the KLD and MLE losses with respect to the input field.
    """
    hist_tensor = torch.from_numpy(hist.to_numpy())
    recons_hist_tensor = torch.from_numpy(recons_hist.to_numpy())
    hist_tensor.requires_grad_(True)
    kld_loss = get_latent_space_kld_v2(hist_tensor.unsqueeze(1), 
                                                             checkpoint_path = checkpoint_path)
    kld_loss.cpu().backward()
    kld_hist_grad = hist_tensor.grad.clone()
    hist_tensor.grad.zero_()
    mle_loss = mle(hist_tensor*stds, recons_hist_tensor*stds)
    mle_loss.backward()
    mle_hist_grad = hist_tensor.grad.clone()
    hist_tensor.grad.zero_()
    total_loss = get_latent_space_kld_v2(hist_tensor.unsqueeze(1), 
                                                             checkpoint_path = checkpoint_path) + mle(hist_tensor*stds, recons_hist_tensor*stds)    
    total_loss.backward()
    total_hist_grad = hist_tensor.grad.clone()
    hist_tensor.grad.zero_()
    return xr.Dataset(
        {
            "kld_hist_grad": (["time", "lat", "lon"], kld_hist_grad.detach().numpy()),
            "mle_hist_grad": (["time", "lat", "lon"], mle_hist_grad.detach().numpy()),
            "total_hist_grad": (["time", "lat", "lon"], total_hist_grad.detach().numpy())
        },
        coords={
            'time': hist.time.values,
            'lat': hist.lat.values,
            'lon': hist.lon.values
        }
    )