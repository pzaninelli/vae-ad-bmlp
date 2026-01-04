import torch
import pyro
import pyro.distributions as dist
import torch.nn as nn
from pyro.nn import PyroModule, PyroSample
# import pyro.optim as optim
from pyro.infer import SVI, Trace_ELBO
import xarray as xr
from pyro.infer.autoguide import AutoDiagonalNormal
# import pyro.poutine as poutine
import torch.nn.functional as F
from pyro.infer import Predictive
import time
import pandas as pd
import numpy as np

class BayesianBetaNN(PyroModule):
    def __init__(self, input_dim, hidden_dim, lat_dim=28, lon_dim=40):
        super().__init__()
        self.flatten = nn.Flatten()
        
        # It produces (2 x lat_dim x lon_dim) outputs -> alpha, beta for each pixel
        self.output_dim = 2 * lat_dim * lon_dim
        
        # Bayesian Linear Layer 1
        self.fc1 = PyroModule[nn.Linear](input_dim, hidden_dim)
        self.fc1.weight = PyroSample(
            dist.Normal(0., 0.1).expand([hidden_dim, input_dim]).to_event(2)
        )
        self.fc1.bias = PyroSample(
            dist.Normal(0., 0.1).expand([hidden_dim]).to_event(1)
        )

        # Bayesian Linear Layer 2
        self.fc2 = PyroModule[nn.Linear](hidden_dim, self.output_dim)
        self.fc2.weight = PyroSample(
            dist.Normal(0., 0.1).expand([self.output_dim, hidden_dim]).to_event(2)
        )
        self.fc2.bias = PyroSample(
            dist.Normal(0., 0.1).expand([self.output_dim]).to_event(1)
        )
        
        # Reshaping the final 2240 outputs back to (2, 28, 40)
        self.unflatten = nn.Unflatten(1, (2, lat_dim, lon_dim))

    def forward(self, x):
        # x: (batch, 28, 40)
        # Flatten to (batch, 1120)
        x = self.flatten(x)
        
        # Hidden Layer
        x = torch.relu(self.fc1(x))  
        
        # Final layer => (batch, 2240)
        x = self.fc2(x)
        
        # (batch, 2, 28, 40)
        x = self.unflatten(x)
        
        # Split into alpha, beta
        alpha_raw = x[:, 0, :, :]  
        beta_raw  = x[:, 1, :, :]  # shape (batch,2, 28, 40)
        
        # Transform to ensure positivity
        alpha = F.softplus(alpha_raw) + 1e-5
        beta  = F.softplus(beta_raw) + 1e-5
        
        return alpha, beta
    
def model(x, y=None):
    """
    :param x: shape (batch=6426, 28, 40), your input features (scaled if needed).
    :param y: shape (batch=6426, 28, 40), in [0,1].
    """
    batch_size, lat_dim, lon_dim = x.shape

    # Build Bayesian Beta Neural Net
    bnn = BayesianBetaNN(
        input_dim=lat_dim * lon_dim,   # 1120
        hidden_dim=50,
        lat_dim=lat_dim,
        lon_dim=lon_dim
    )
    
    # Forward pass -> alpha, beta each (batch, 28, 40)
    alpha, beta = bnn(x)
    
    # Observations plate
    with pyro.plate("data", batch_size):
        # Beta distribution over (28,40) -> to_event(2)
        pyro.sample("obs", dist.Beta(alpha, beta).to_event(2), obs=y)

# ----- Example Usage -----
# Assume X and Y are tensors of shape (batch=400, 1, 28, 40)
# X = torch.randn(400, 1, 28, 40)  # Predictor variable
# Y = torch.sigmoid(X)  # Target variable (using sigmoid function)

def save_model(filename="my_pyro_params.pt"):
    """
    Saves the current Pyro ParamStore to a file.
    
    :param filename: Filepath where parameters will be saved.
    """
    pyro.get_param_store().save(filename)
    print(f"Pyro model parameters saved to '{filename}'!")

def predict_beta_samples(x, model, guide, num_samples=100):
    # Return sites from "obs" (the Beta)
    predictive = Predictive(
        model=model,
        guide=guide,
        num_samples=num_samples,
        return_sites=["obs"]
    )
    return predictive(x)["obs"]  # shape: (num_samples, batch, 28, 40)

def predict_mean_and_percentile(x, model, guide, alpha= 0.05, num_samples=100):
    obs_samples = predict_beta_samples(x, model, guide, num_samples)
    mean_pred = obs_samples.mean(dim=0)
    pct_pred_max  = torch.quantile(obs_samples, q=(1-alpha/2), dim=0)
    pct_pred_min  = torch.quantile(obs_samples, q=(alpha/2), dim=0)
    return mean_pred, pct_pred_min, pct_pred_max  

def main():
    bnn_guide = AutoDiagonalNormal(model)

    # 1) Clear param store
    pyro.clear_param_store()

    # 2) Create an optimizer & SVI
    optimizer = pyro.optim.Adam({"lr": 1e-3})
    svi = SVI(model, bnn_guide, optimizer, loss=Trace_ELBO())

    # 3) Load your data
    probability_file = "/home/pabloz/Uncertainty-quantification-VAE/data/prob_exceedance_historical_ERA5.nc"
    metrics_file = "/home/pabloz/Uncertainty-quantification-VAE/data/metrics_grads_ERA5.nc"
    probability = xr.load_dataset(probability_file)
    metrics = xr.load_dataset(metrics_file)
    lon = metrics.lon
    lat = metrics.lat
    time_val = metrics.time
    metrics_name = list(metrics.data_vars)
    metrics_title = [item.split('_')[0].upper() for item in metrics_name]
    num_iterations = 5000
    Y = torch.from_numpy(probability['prob_exceed'].to_numpy())  # shape (6426, 28, 40)
    for im in range(1):
        loss_l = []
        print(f"Training model for {metrics_title[im]}")
        X = torch.from_numpy(metrics[metrics_name[im]].to_numpy())  # shape (6426, 28, 40)
        model_path=f"/home/pabloz/Uncertainty-quantification-VAE/bayesnn_model_beta/model_NN_{metrics_name[im]}_beta.pt"
        output_path=f"/home/pabloz/Uncertainty-quantification-VAE/bayesnn_model_beta/predictions_NN_{metrics_name[im]}_beta.nc"
        output_error=f"/home/pabloz/Uncertainty-quantification-VAE/bayesnn_model_beta/error_{metrics_name[im]}_beta.csv"
    # Make sure Y is in [0,1]. If it's not, scale it accordingly.

        # Possibly standardize X:
        X_st = (X - X.mean(dim=0, keepdim=True)) / X.std(dim=0, keepdim=True)
        Y = Y.clamp(1e-5, 1. - 1e-5)

    
        for i in range(num_iterations):
            loss = svi.step(X_st, Y)  # X_st, Y both shape (6426, 28, 40)
            if i % 100 == 0:
                loss_l.append(loss)
                print(f"Iteration {i}: Loss = {loss:.2f}")
        
        try:
            df = pd.DataFrame(loss_l, columns=["loss"])
            df.to_csv(output_error)
            print(f"Loss saved to '{output_error}'!")
        except:
            print("Problem saving the loss to a csv file")
        
        # 5) Save model
        save_model(model_path)
        #6) Predict
        pyro.clear_param_store()  # reset
        pyro.get_param_store().load(model_path)
        mean_pred, pct_pred_min, pct_pred_max = predict_mean_and_percentile(X_st, model, bnn_guide, alpha=0.05, num_samples=100)
        ds = xr.Dataset({
            "mean_pred": (["time","lat", "lon"], mean_pred.detach().numpy()), 
            "pct_pred_min": (["time","lat", "lon"], pct_pred_min.detach().numpy()),
            "pct_pred_max": (["time","lat", "lon"], pct_pred_max.detach().numpy())
                        },
                        coords={"time":time_val.values,"lat": lat.values, "lon": lon.values})
        ds.to_netcdf(output_path)
        print(f"Predictions saved to '{output_path}'!")
        time.sleep(60)
    # print("mean_pred:", mean_pred.shape)  # (batch, 28, 40)
    # print("pct_pred:", pct_pred_min.shape)  
    
if __name__ == "__main__":
    start_time = time.time()
    main()
    print("--- %s seconds ---" % (time.time() - start_time))

