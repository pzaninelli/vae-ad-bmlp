import glob
import numpy as np
import torch.nn as nn
import torch
import json
import sys
import numpy as np
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, utils, datasets
import pandas as pd
import argparse
import copy
import random

# Pytorch lightning
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import Trainer

# Raytune
from ray import air, tune
from ray.tune.integration.pytorch_lightning import TuneReportCallback
from ray.tune.schedulers import ASHAScheduler
import csv

# class MetricsCSVLogger(Callback):
#     # ALGO ESTA MAL
#     def __init__(self, filename):
#         self.filename = filename

#     def on_validation_epoch_end(self, trainer, pl_module):
#         metrics = trainer.callback_metrics
#         # Assuming 'loss' is the key for your loss value
#         epoch = pl_module.current_epoch
#         print('\n')
#         for key, value in metrics.items():
#             print(f"metric {key} value {value}")
#         for key, value in trainer.logged_metrics.items():
#             print(f"metric in logged {key} value {value}")
#         rec_loss = metrics['train/rec_loss']
#         kl_loss = metrics['train/kl_loss']
#         tot_loss = metrics['train/tot_loss']

#         # Write to CSV file
#         with open(self.filename, 'a', newline='') as csvfile:
#             writer = csv.writer(csvfile)
#             writer.writerow([epoch, rec_loss, kl_loss, tot_loss])


class VAE(pl.LightningModule):
    def __init__(self, dataloader, config, latent_dim=100, num_channels=1):
        super().__init__()

        self.lr = config["lr"]
        self.vae_beta = config["vae_beta"]
        self.num_batches = len(dataloader)
        self.adam_beta1 = config["adam_beta1"]
        self.adam_beta2 = config["adam_beta2"]
        self.max_epochs = config["max_epochs"]
        self.hp_search_mode = config["hp_search_mode"]
        self.weight_decay = config["weight_decay"]
        self.kl_anneal = config["kl_anneal"]
        self.latent_dim = latent_dim

        num_kl_anneal_cycle = max(4, 4*(int(self.max_epochs/100)))
        if self.kl_anneal:
            self.kl_anneal_schedule = self.frange_cycle_linear(0.0, self.vae_beta, self.max_epochs*self.num_batches, num_kl_anneal_cycle, 0.5)

        # starts with 28x40
        self.encoder = nn.Sequential(
            nn.Conv2d(num_channels, 8, kernel_size=3, padding=1, stride=2), # 14x20
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, padding=1, stride=2), # 7x10
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Flatten() # 7x10x16=1120
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16*7*10),
            nn.BatchNorm1d(16*7*10),
            nn.ReLU(),
            nn.Dropout1d(p=0.05),
            nn.Unflatten(1, (16,7,10)),
            nn.ConvTranspose2d(16, 8, kernel_size=3, stride=2, padding=1, output_padding=1), # 14x20
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Dropout2d(p=0.05),
            nn.ConvTranspose2d(8, num_channels, kernel_size=3, stride=2, padding=1, output_padding=1), # 28x40
            # nn.BatchNorm2d(8),
            # nn.ReLU(),
            # nn.Dropout2d(p=0.05),
            # nn.ConvTranspose2d(8, num_channels, kernel_size=3, stride=1, padding=1, output_padding=1), # 28x40
        )

        self.linear_mu = nn.Linear(16*7*10, latent_dim)
        self.linear_logvar = nn.Linear(16*7*10, latent_dim)
        self.train_rec_loss = []
        self.train_kl_loss = []
        self.train_spec_loss = []
        self.train_tot_loss = []
        self.train_org_field = []
        self.train_rec_field = []

        self.val_rec_loss = []
        self.val_kl_loss = []
        self.val_spec_loss = []
        self.val_tot_loss = []
        self.val_org_field = []
        self.val_rec_field = []

        self.save_hyperparameters()

    def encode(self, x):
        hidden = self.encoder(x.float())
        mu = self.linear_mu(hidden)
        log_var = self.linear_logvar(hidden)
        return mu, log_var

    def decode(self, x):
        x = self.decoder(x.float())
        return x

    def reparametrize(self, mu, log_var):
        sigma = torch.exp(0.5*log_var)
        z = torch.randn_like(sigma)
        return mu + sigma*z

    def compute_loss(self, inp_field, out_field, mu, log_var, kl_weight):
        
        batch_size = inp_field.shape[0]
        
        kl_loss = ((-0.5*(1+log_var - mu**2 - torch.exp(log_var))).sum())/batch_size
        recon_loss_criterion = nn.MSELoss(reduction="sum")
        recon_loss = recon_loss_criterion(out_field, inp_field.float())/batch_size

        total_loss = recon_loss + kl_weight*kl_loss

        return recon_loss, kl_loss, total_loss

    def forward(self, x):
        mu, log_var = self.encode(x)
        hidden = self.reparametrize(mu, log_var)
        output = self.decode(hidden)
        return mu, log_var, output

    def training_step(self, batch, batch_idx):
        fields = batch
        mu, log_var, output = self.forward(fields.float())

        if self.kl_anneal:
            kl_weight = self.kl_anneal_schedule[self.current_epoch*self.num_batches + batch_idx]
        else:
            kl_weight=self.vae_beta
    
        recon_loss, kl_loss, total_loss = self.compute_loss(fields, output, mu, log_var, kl_weight)
       
        ###########
        # Logging
        ###########
        
        self.train_rec_loss.append(recon_loss)
        self.train_kl_loss.append(kl_loss)
        self.train_tot_loss.append(total_loss)

        if batch_idx == 0:
            self.train_org_field.append(fields)
            self.train_rec_field.append(output)

        return total_loss

    def on_train_epoch_end(self):

        avg_rec_loss = torch.stack(self.train_rec_loss).mean()
        avg_kl_loss = torch.stack(self.train_kl_loss).mean()
        avg_tot_loss = torch.stack(self.train_tot_loss).mean()

        avg_rec_loss = 1e10 if torch.isnan(avg_rec_loss) else avg_rec_loss
        avg_kl_loss = 1e10 if torch.isnan(avg_kl_loss) else avg_kl_loss
        avg_tot_loss = 1e10 if torch.isnan(avg_tot_loss) else avg_tot_loss
        
        ##############
        # Log scalars
        ##############
        self.log('train/rec_loss', avg_rec_loss, on_step=False,
                 on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/kl_loss', avg_kl_loss, on_step=False,
                 on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/tot_loss', avg_tot_loss, on_step=False,
                 on_epoch=True, prog_bar=True, sync_dist=True)


        self.train_rec_loss.clear()
        self.train_kl_loss.clear()
        self.train_tot_loss.clear()

        self.train_org_field.clear()
        self.train_rec_field.clear()

    def validation_step(self, batch, batch_idx):
        
        self.eval()

        # with torch.no_grad():
        fields = batch
        mu, log_var, output = self.forward(fields.float())

        recon_loss, kl_loss, total_loss = self.compute_loss(fields, output, mu, log_var, kl_weight=self.vae_beta)

        self.val_rec_loss.append(recon_loss)
        self.val_kl_loss.append(kl_loss)
        self.val_tot_loss.append(total_loss)

        if batch_idx == 0:
            self.val_org_field.append(fields)
            self.val_rec_field.append(output)

        self.train()
        
        return total_loss

    def on_validation_epoch_end(self):

        avg_rec_loss = torch.stack(self.val_rec_loss).mean()
        avg_kl_loss = torch.stack(self.val_kl_loss).mean()
        avg_tot_loss = torch.stack(self.val_tot_loss).mean()
        
        avg_rec_loss = 1e10 if torch.isnan(avg_rec_loss) else avg_rec_loss
        avg_kl_loss = 1e10 if torch.isnan(avg_kl_loss) else avg_kl_loss
        avg_tot_loss = 1e10 if torch.isnan(avg_tot_loss) else avg_tot_loss

        ##############
        # Log scalars
        ##############
        self.log('val/rec_loss', avg_rec_loss, on_step=False,
                 on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/kl_loss', avg_kl_loss, on_step=False,
                 on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/tot_loss', avg_tot_loss, on_step=False,
                 on_epoch=True, prog_bar=True, sync_dist=True)

        self.val_rec_loss.clear()
        self.val_kl_loss.clear()
        self.val_tot_loss.clear()
        self.val_org_field.clear()
        self.val_rec_field.clear()

    def configure_optimizers(self):
        
        params = list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.linear_mu.parameters()) + list(self.linear_logvar.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, betas=(self.adam_beta1, self.adam_beta2), weight_decay=self.weight_decay)

        return [opt], []

    @staticmethod
    def frange_cycle_linear(start, stop, n_epoch, n_cycle=4, ratio=0.5):
        L = np.ones(n_epoch)*stop
        
        period = n_epoch/n_cycle
        step = (stop-start)/(period*ratio) # linear schedule

        for c in range(n_cycle):

            v , i = start , 0
            while v <= stop and (int(i+c*period) < n_epoch):
                L[int(i+c*period)] = v
                v += step
                i += 1
        return L



########################
# Hyperparameter Search
########################

def hp_search(train_dataset: torch.Tensor, test_dataset: torch.Tensor, latent_dim: int, 
              num_channels: int, num_hpsearch_samples: int=100,
              num_hpsearch_epochs: int =20, hp_search_loss: str = "val/tot_loss", num_workers: int = 4):
    
    print("Performing hyperparameter search")
    root_dir = "ray_results_vae"

    num_hpsearch_samples = num_hpsearch_samples
    num_hpsearch_epochs = num_hpsearch_epochs
    gpus_per_trial = 1

    def train_model_asha(config, num_hpsearch_epochs=50, num_gpus=0):
        train_dataloader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=num_workers)
        test_dataloader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False, num_workers=num_workers)

        model = VAE(dataloader=train_dataloader, config=config, latent_dim=latent_dim, num_channels=num_channels)
        logger = TensorBoardLogger(save_dir=f"tensorboard_logs")
        
        metrics = {"loss": hp_search_loss}
        trainer = Trainer(max_epochs=num_hpsearch_epochs, default_root_dir="./", devices=num_gpus, log_every_n_steps=len(train_dataloader), logger=logger, callbacks=[TuneReportCallback(metrics, on="validation_end")])
        trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=test_dataloader)

    def tune_model_asha(num_hpsearch_samples=100, num_hpsearch_epochs=50, gpus_per_trial=1):

        config = {
                "lr": tune.loguniform(1e-5, 1e-2),
                "batch_size": 128,
                "vae_beta": 1.,# tune.loguniform(1e-2, 1),
                "rec_lambda": 1., # tune.loguniform(1e-4, 1), #tune.choice([0.1, 1, 64, 128, 256, 512, 1024]),
                "adam_beta1": tune.uniform(0.5, 0.99),
                "adam_beta2": tune.uniform(0.5, 0.99),
                "weight_decay": tune.loguniform(1e-5, 1e-1),
                "kl_anneal": True,
                "max_epochs": num_hpsearch_epochs,
                "hp_search_mode": True
                }

        scheduler = ASHAScheduler(
                        max_t=num_hpsearch_epochs,
                        grace_period=1,
                        reduction_factor=2)

        trainable = tune.with_parameters(train_model_asha, num_gpus=gpus_per_trial)
        resources_per_trial = {"cpu": 8, "gpu": gpus_per_trial}

        tuner = tune.Tuner(
                tune.with_resources(
                    trainable,
                    resources=resources_per_trial
                ),
                tune_config=tune.TuneConfig(
                    metric="loss",
                    mode="min",
                    scheduler=scheduler,
                    num_samples=num_hpsearch_samples,
                ),
                run_config=air.RunConfig(
                    name="tune_vae_asha",
                    local_dir=root_dir
                ),
                param_space=config,
            )

        results = tuner.fit()

        print("Best hyperparameters found were: ", results.get_best_result().config)

        return
    
    _ = tune_model_asha(num_hpsearch_samples, num_hpsearch_epochs, gpus_per_trial)

###################
# Train VAE
###################

def train_vae_model(train_dataset: np.ndarray, test_dataset: np.ndarray, latent_dim: int, num_channels: int, config: dict = None, num_workers: int = 4,
                    checkpoint_path: str = None, VAE = VAE):

    root_dir = f"ray_results_vae_lm{latent_dim}"

    if config is None:
        print("Loading HP search results ... ")
        restored_tuner = tune.Tuner.restore(f"{root_dir}/tune_vae_asha/", resume_unfinished=False, resume_errored=False)
        result_grid = restored_tuner.get_results()
        config = result_grid.get_best_result(metric="loss").config
        config["kl_anneal"] = False
        config["max_epochs"] = 100
        config["hp_search_mode"] = False

    train_dataloader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=num_workers)
    test_dataloader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False, num_workers=num_workers)

    if not checkpoint_path is None:
        model = VAE.load_from_checkpoint(checkpoint_path)
    else:
        model = VAE(dataloader=train_dataloader, config=config, latent_dim=latent_dim, num_channels=num_channels)
    logger = TensorBoardLogger(save_dir=f"tensorboard_logs_{root_dir}")

    print("Training VAE ... ")
    # csv_logger = MetricsCSVLogger(metric_path)
    trainer = Trainer(max_epochs=config["max_epochs"], accelerator="auto", devices="auto", strategy="auto", default_root_dir="./", log_every_n_steps=len(train_dataloader), logger=logger,)
                    #   callbacks=[csv_logger])
    trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=test_dataloader)

############################
# Display HP search results
############################

def load_and_display_hp_search_results(dir: str): # TODO: adapt this function after hyperparametrization tuning

    print("Loading and displaying HP search results ...")
    root_dir = f"ray_results_vae"

    restored_tuner = tune.Tuner.restore(f"{dir}/", resume_unfinished=False, resume_errored=False)
    result_grid = restored_tuner.get_results()

    print(result_grid.get_dataframe(filter_metric="loss"))
    print(result_grid.get_best_result(metric="loss").config)

############################
# Get Reconstruction errors
############################

def get_only_reconstruction_errors(dataset: np.ndarray, checkpoint_path: str, batch_size: int= 1, mean: np.ndarray = None, 
                                             std: np.ndarray = None, num_rep: int = 10000):

    # root_dir = f"ray_results_vae"
    # ckpt_path = glob.glob(f"./tensorboard_logs_{root_dir}/lightning_logs/version_0/checkpoints/*.ckpt")[0]
    ckpt_path=checkpoint_path
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = VAE.load_from_checkpoint(ckpt_path).to(device)
    model.eval()
    print("Loaded model successfully")

    crit1 = nn.L1Loss(reduction='none')
    crit2 = nn.MSELoss(reduction='none')

    rec_loss_l2_list = []
    rec_loss_l1_list = []
    
    test_dataloader = DataLoader(dataset.to(device), batch_size=batch_size, shuffle=False, drop_last=False)

    for idx, field in enumerate(test_dataloader):
        print(f"Time: {idx}")
        with torch.no_grad():
            # _, _, output = model.forward(field.to(device))
            mu, logvar, _ = model.forward(field.to(device))
        z = model.reparametrize(mu, logvar)
        model.eval() # we want dropout to be activated
        for m in model.modules(): # But we want to disable batchnorm
            if isinstance(m, nn.Dropout1d) or isinstance(m, nn.Dropout2d):
                m.train()
        n_output = []
        with torch.no_grad():
            n_output = torch.cat([model.decode(z) for _ in range(num_rep)])
        output = n_output.mean(axis=0, keepdim=True)
        if not mean is None and not std is None:
            rec_loss_l1_list.append(crit1((output*std.to(device).unsqueeze(0))+mean.to(device).unsqueeze(0), (field*std.to(device).unsqueeze(0)+mean.to(device).unsqueeze(0))).cpu().numpy())
            rec_loss_l2_list.append(crit2((output*std.to(device).unsqueeze(0))+mean.to(device).unsqueeze(0), (field*std.to(device).unsqueeze(0)+mean.to(device).unsqueeze(0))).cpu().numpy())
        else:
            rec_loss_l1_list.append(crit1(output, field).cpu().numpy())
            rec_loss_l2_list.append(crit2(output, field).cpu().numpy())
        

    rec_loss_l1_list = np.concatenate(rec_loss_l1_list)
    rec_loss_l2_list = np.concatenate(rec_loss_l2_list)

    print(f"Reconstruction loss L1: {np.mean(rec_loss_l1_list)}")
    print(f"Reconstruction loss L2: {np.mean(rec_loss_l2_list)}")
    return rec_loss_l1_list, rec_loss_l2_list

#####################################
# Perform Uncertainty Quantification
#####################################

def perform_uncertainty_quantification(train_dataset: np.ndarray, test_dataset: np.ndarray, latent_dim: int, checkpoint_path: str,
                                       num_rep: int = 5000):

    print("Performing uncertainty quantification ...")
    # root_dir = f"ray_results_vae"
    # ckpt_path = glob.glob(f"./tensorboard_logs_{root_dir}/lightning_logs/version_0/checkpoints/*.ckpt")[0]
    
    ckpt_path=checkpoint_path
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = VAE.load_from_checkpoint(ckpt_path).to(device)

    ################################################
    # Uncertainty Quantification on train samples
    ################################################

    model.eval()
    z_train = []
    for idx, field in enumerate(train_dataset):
        with torch.no_grad():
            mu, logvar, _ = model.forward(field[None,...].to(device))

        z1 = model.reparametrize(mu, logvar)
        z_train.append(z1)

    z_train = torch.cat(z_train).to(device)
    print(z_train.shape)

    ################################################
    # Uncertainty Quantification on test samples
    ################################################

    model.eval()
    z_test = []
    for idx, field in enumerate(test_dataset):
        with torch.no_grad():
            mu, logvar, _ = model.forward(field[None,...].to(device))

        z1 = model.reparametrize(mu, logvar)
        z_test.append(z1)

    z_test = torch.cat(z_test).to(device)
    print(z_test.shape)

    ################################################
    # Uncertainty Quantification on random samples
    ################################################
    num_zs = z_train.shape[0]
    z_rand = torch.randn(num_zs,latent_dim).to(device)

    list_of_zs = [z_rand, z_train[0:num_zs], z_test[0:num_zs]]
    list_of_znames = ["z_rand", "z_train", "z_test"]

    for z, z_name in zip(list_of_zs, list_of_znames):

        save_df = pd.DataFrame({'variance':np.full(shape=(num_zs,), fill_value=np.nan)})

        variances = []
        save_field = []

        for idx in range(num_zs):
            z_curr = z[idx,:][None,...].to(device)

            model.eval() # we want dropout to be activated
            for m in model.modules(): # But we want to disable batchnorm
                if isinstance(m, nn.Dropout1d) or isinstance(m, nn.Dropout2d):
                    m.train()

            decoder_outputs = []
            num_dec_samples = num_rep
            with torch.no_grad():
                decoder_outputs = torch.cat([model.decode(z_curr) for _ in range(num_dec_samples)])

            model.eval()
            mu, _, outputs = model.forward(decoder_outputs)
            
            variances.append(outputs.var(0).mean().item())
            save_field.append(model.decode(z_curr)) # ESTO HAY QUE CORREGIRLO

            # print(idx, variances[-1])

        save_df["variance"] = variances
        save_df.to_csv(f"{z_name}.csv")

        save_fields = torch.cat(save_field).cpu().detach().numpy()
        np.savez(f"{z_name}_images.npz", save_fields)
        
def perform_uncertainty_quantification_field(fields: np.ndarray, checkpoint_path: str, mean: np.ndarray = None, 
                                             std: np.ndarray = None, num_rep: int = 500, seed: int = 17):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.

    # Ensure that the dropout is deterministic
    torch.backends.cudnn.deterministic = True
    assert fields.ndim == 4, "Dimensions must be 4 (samples, channel, latitude, longitude)"
    ckpt_path=checkpoint_path
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = VAE.load_from_checkpoint(ckpt_path).to(device)
    z = []
    model.eval()
    for field in fields:
        with torch.no_grad():
            mu, logvar, _ = model.forward(field[None,...].to(device))

        z1 = model.reparametrize(mu, logvar)
        z.append(z1)

    z = torch.cat(z).to(device)
    
    model.eval() # we want dropout to be activated
    for m in model.modules(): # But we want to disable batchnorm
        if isinstance(m, nn.Dropout1d) or isinstance(m, nn.Dropout2d):
            m.train()

    decoder_outputs = []
    num_dec_samples = num_rep
    with torch.no_grad():
        decoder_outputs = torch.cat([model.decode(z) for _ in range(num_dec_samples)])

    # model.eval()
    # _, _, outputs = model.forward(decoder_outputs)
    if not mean is None and not std is None:
        return (decoder_outputs*std.unsqueeze(0).to(device)) + mean.unsqueeze(0).to(device)
    else:
        return decoder_outputs
      


def get_latent_space_kld(dataset: np.ndarray, latent_dim: int, checkpoint_path: str):

    # root_dir = f"ray_results_vae"
    # ckpt_path = glob.glob(f"./tensorboard_logs_{root_dir}/lightning_logs/version_0/checkpoints/*.ckpt")[0]
    ckpt_path=checkpoint_path
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = VAE.load_from_checkpoint(ckpt_path).to(device)
    model.eval()
    print("Loaded model successfully")
    test_dataloader = DataLoader(dataset.to(device), batch_size=1, shuffle=False, drop_last=False)
    out_mu = torch.zeros(size=(dataset.shape[0], latent_dim))
    out_logvar = torch.zeros(size=(dataset.shape[0], latent_dim))
    out_kld = torch.zeros(size=(dataset.shape[0],))
    for idx, field in enumerate(test_dataloader):
        print(f"Time: {idx}")
        with torch.no_grad():
            # _, _, output = model.forward(field.to(device))
            mu, logvar, _ = model.forward(field.to(device))
        kld = (-0.5*(1+logvar - mu.pow(2) - logvar.exp())).sum()    
        out_mu[idx] = mu.cpu()
        out_logvar[idx] = logvar.cpu()
        out_kld[idx] = kld.cpu() 
        
    return out_mu, out_logvar, out_kld

def get_latent_space_kld_v2(dataset: np.ndarray, checkpoint_path: str):

    # root_dir = f"ray_results_vae"
    # ckpt_path = glob.glob(f"./tensorboard_logs_{root_dir}/lightning_logs/version_0/checkpoints/*.ckpt")[0]
    ckpt_path=checkpoint_path
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = VAE.load_from_checkpoint(ckpt_path).to(device)
    model.eval()
    print("Loaded model successfully")
    # test_dataloader = DataLoader(dataset.to(device), batch_size=1, shuffle=False, drop_last=False)
            # _, _, output = model.forward(field.to(device))
    mu, logvar, _ = model.forward(dataset.to(device))
    kld = (-0.5*(1+logvar - mu.pow(2) - logvar.exp())).sum()    
    return kld