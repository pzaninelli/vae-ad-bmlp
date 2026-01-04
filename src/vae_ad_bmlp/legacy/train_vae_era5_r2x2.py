def main():
    """Legacy wrapper kept for backwards compatibility.

    Prefer using the CLI:
      vae-ad-bmlp train-vae <config.yaml>
    """
    from vae_ad_bmlp.config import RunConfig
    from vae_ad_bmlp.pipelines.stage1_vae import train_vae
    import os
    cfg_path = os.environ.get("VAE_AD_BMLP_CONFIG")
    if not cfg_path:
        raise RuntimeError("Set VAE_AD_BMLP_CONFIG or run via `vae-ad-bmlp train-vae <config.yaml>`")
    cfg = RunConfig.from_yaml(cfg_path)
    train_vae(cfg)
if __name__ == "__main__":
    import argparse
    from vae_ad_bmlp.config import RunConfig
    from vae_ad_bmlp.pipelines.stage1_vae import train_vae

    parser = argparse.ArgumentParser(description="Train VAE stage (config-driven).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = RunConfig.from_yaml(args.config)
    train_vae(cfg)
