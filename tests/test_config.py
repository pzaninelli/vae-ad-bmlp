from vae_ad_bmlp.config import RunConfig


def test_config_load(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(
        """
legacy_mode: true
paths:
  data_glob: "/tmp/*.nc"
vae:
  latent_dim: 32
bmlp:
  hidden_dim: 16
""".strip(),
        encoding="utf-8",
    )
    cfg = RunConfig.from_yaml(p)
    assert cfg.legacy_mode is True
    assert cfg.paths.data_glob == "/tmp/*.nc"
    assert cfg.vae.latent_dim == 32
    assert cfg.bmlp.hidden_dim == 16
