# VAE-AD-BMLP (vae-ad-bmlp)

This repository packages the **VAE-AD-BMLP** workflow (see @fig-graphical-abstract):

1.  **Stage 1 — VAE (2×2 patch VAE)**\
    Train a variational autoencoder on gridded fields (ERA5 subset) using a **2×2 patch** setup.

2.  **Stage 2 — Anomaly/diagnostic (AD) metrics**

    -   **Probability of Exceedance (**$p_{ex}$**)** computed from a baseline (“natural / reference”) period.\
    -   **Spatial gradients of VAE loss functions** (KLD, MSE, total) computed w.r.t. the input field.

3.  **Stage 2 — Bayesian MLP (Beta likelihood)**\
    Train a Bayesian neural network that maps *loss gradients* $\longrightarrow p_{ex}$, and produce uncertainty via posterior predictive sampling.

![Workflow of VAE-AD-BMLP](figures/Graphical_Abstract_v5.png){#fig-graphical-abstract fig-align="center"}

-   Input data must be on a domain that, after the crop used in the config, results in a grid of **28×40 points** (`lat×lon`).
-   The Stage-1 VAE is designed for **2×2 patches**.\
    The app currently enforces `patch_size: [2, 2]`.

The default `config` targets ERA5 **2m temperature** (`t2m`) stored as hourly NetCDF files, and uses **daily maxima**.

## Installation (beta)

``` bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -e .
```

## Quickstart (CLI)

All commands take a YAML *config* file.

``` bash
# Stage 1
vae-ad-bmlp train-vae configs/example.yaml
vae-ad-bmlp predict-vae configs/example.yaml

# Stage 2 metrics
vae-ad-bmlp compute-poe configs/example.yaml
vae-ad-bmlp compute-gradients configs/example.yaml

# Stage 2 Bayesian MLP
vae-ad-bmlp train-bmlp configs/example.yaml
vae-ad-bmlp predict-bmlp configs/example.yaml
```

Or run everything end-to-end:

``` bash
vae-ad-bmlp run-all configs/example.yaml
```

Outputs are written under `paths.out_dir` (and `paths.bmlp_dir` for the BMLP).

## Configuration

See `configs/example.yaml`. Key sections:

-   `data`: ERA5 input glob, variable name, time windows (train vs predict), region crop, months, and geometry constraints.
-   `paths`: output locations (normalization stats, VAE stats, PoE, gradients, BMLP outputs) and VAE checkpoint options.
-   `vae_train`: latent dimensions and training hyperparameters passed to the legacy Lightning training function.
-   `vae_predict`: number of posterior samples (`num_rep`) for VAE reconstruction statistics.
-   `poe`: baseline and historical periods for $p_{ex}$.
-   `bmlp`: VI hyperparameters (iterations, LR, hidden dimension) and posterior sampling settings.

### VAE checkpoints

After `train-vae`, Lightning checkpoints are stored under:

```         
{paths.out_dir}/vae_latent{latent_dim}/lightning_logs/**/checkpoints/*.ckpt
```

`predict-vae` auto-discovers the latest checkpoint unless you specify one explicitly:

-   `paths.vae_checkpoint` (single checkpoint), or
-   `paths.vae_checkpoint_template` (e.g. `"outputs/vae_latent{latent_dim}/.../epoch=...ckpt"`)

## Repository layout

-   `src/VAE.py`\
    VAE architecture + training/UQ utilities.

-   `src/vae_ad_bmlp/data/`\
    ERA5 loading, cropping, daily aggregation, splitting, and standardization.

-   `src/vae_ad_bmlp/pipelines/`\
    Config-driven pipeline steps wired to the CLI:

    -   `stage1_vae.py`: train and predict VAE statistics
    -   `stage2_metrics.py`: compute PoE and loss gradients
    -   `stage2_bmlp.py`: train and predict BMLP models

-   `src/vae_ad_bmlp/legacy/`\
    The original research scripts, kept for reference, but their `__main__` blocks now accept `--config` and call the pipeline.