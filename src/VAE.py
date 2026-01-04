"""Compatibility shim.

The original research code imported helpers from a module named `VAE`.
In this packaged project, the original file lives under:

    vae_ad_bmlp.legacy.VAE

This top-level module keeps old imports working:

    from VAE import train_vae_model

"""

from vae_ad_bmlp.legacy.VAE import *  # noqa: F401,F403
