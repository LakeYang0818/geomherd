"""Smoke tests: environment and critical third-party imports."""

from __future__ import annotations

import geom_herd


def test_package_version() -> None:
    assert geom_herd.__version__ == "0.1.0"


def test_import_numpy_scipy_networkx() -> None:
    import networkx as nx
    import numpy as np
    import scipy

    g = nx.Graph()
    g.add_edge(0, 1, weight=1.0)
    assert g.number_of_edges() == 1
    assert np.array([1, 2]).sum() == 3
    assert scipy.__version__


def test_import_torch_jax() -> None:
    import jax
    import jax.numpy as jnp
    import torch

    assert torch.tensor([1.0]).item() == 1.0
    assert jnp.asarray(1.0) == 1.0
    assert jax.__version__


def test_import_geometry_ml_stack() -> None:
    import deepxde as dde  # noqa: PLC0415
    import gymnasium  # noqa: PLC0415
    import hydra  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import sklearn  # noqa: PLC0415
    import stable_baselines3  # noqa: PLC0415
    import torchdiffeq  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    import wandb  # noqa: PLC0415
    from GraphRicciCurvature.OllivierRicci import OllivierRicci  # noqa: PLC0415
    from vector_quantize_pytorch import VectorQuantize  # noqa: PLC0415

    assert OllivierRicci is not None
    assert VectorQuantize is not None
    assert dde.__version__
    assert gymnasium.__version__
    assert hydra.__version__
    assert pd.__version__
    assert sklearn.__version__
    assert stable_baselines3.__version__
    assert torchdiffeq.__version__
    assert transformers.__version__
    assert wandb.__version__
