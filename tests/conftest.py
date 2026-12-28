import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

TYPES = ("B cell", "Hepatocyte", "T cell")
torch.set_num_threads(4)


def make_cells(n, seed, depth=1.0, capture=None, ambient=0.0, n_genes=300):
    """Cells of three types: 20 marker genes per type, the other genes are shared. Library sizes vary between cells."""
    base = np.random.default_rng(0).lognormal(0, 1, n_genes)
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    rate = np.tile(base, (n, 1))
    for c in range(3):
        rate[:, 20 * c:20 * (c + 1)] = np.where((y == c)[:, None], 20.0, 0.02)
    share = rate / rate.sum(1, keepdims=True)
    pool = share.mean(0)
    f = np.ones(n_genes) if capture is None else np.exp(capture)
    L = rng.lognormal(np.log(4000), 0.3, n)[:, None] * depth
    x = rng.poisson(L * share * f + ambient * L * pool)
    genes = [f"G{i:03d}" for i in range(n_genes)]
    return ad.AnnData(sparse.csr_matrix(x.astype(np.float32)),
                      obs=pd.DataFrame(dict(cell_type=np.array(TYPES)[y], donor=np.where(np.arange(n) % 2, "D1", "D2")),
                                       index=[f"cell{i}" for i in range(n)]), var=pd.DataFrame(index=genes))


PANEL = {t: [f"G{i:03d}" for i in range(20 * c, 20 * (c + 1))] + [f"G{i:03d}" for i in range(60 + 40 * c, 100 + 40 * c)]
         for c, t in enumerate(TYPES)}


@pytest.fixture(scope="session")
def reference():
    return make_cells(900, 1)


@pytest.fixture(scope="session")
def model(reference):
    from reacq import ReAcq
    return ReAcq(PANEL, device="cpu", steps=150, match_steps=100).fit(reference, "cell_type")
