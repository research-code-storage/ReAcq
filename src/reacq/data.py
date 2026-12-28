"""Reading raw counts from AnnData objects, data frames or matrices."""
import warnings

import numpy as np
import pandas as pd
from scipy import sparse


def is_anndata(data):
    return hasattr(data, "obs") and hasattr(data, "var_names") and hasattr(data, "layers")


def _table(data, genes, layer, gene_column):
    """(matrix, gene names, cell names) of the supported inputs."""
    if is_anndata(data):
        if layer is None:
            x = data.X
        elif layer in data.layers:
            x = data.layers[layer]
        else:
            raise KeyError(f"layer {layer!r} not found; available: {list(data.layers) or 'none'}")
        if gene_column is None:
            names = data.var_names
        elif gene_column in data.var:
            names = data.var[gene_column]
        else:
            raise KeyError(f"gene column {gene_column!r} not found in var; available: {list(data.var.columns)}")
        return x, names, data.obs_names
    if isinstance(data, pd.DataFrame):
        return data.to_numpy(), data.columns, data.index
    if genes is None:
        raise ValueError("a plain matrix needs the names of its genes: genes=[...]")
    return data, genes, pd.RangeIndex(data.shape[0])


def obs_values(data, values, what):
    """Values per cell: the name of an obs column of an AnnData object, or an array."""
    if isinstance(values, str):
        if not is_anndata(data):
            raise ValueError(f"{what} can be given by name only for AnnData input")
        if values not in data.obs:
            raise KeyError(f"{what} column {values!r} not found in obs; available: {list(data.obs.columns)}")
        values = data.obs[values]
    values = pd.Series(np.asarray(values))
    if len(values) != data.shape[0]:
        raise ValueError(f"{what} has {len(values)} values for {data.shape[0]} cells")
    if values.isna().any():
        raise ValueError(f"{what} is missing for {int(values.isna().sum())} cells; remove these cells first")
    return values.to_numpy()


def read_counts(data, genes=None, layer=None, library=None, gene_column=None, name="data"):
    """Raw counts (sparse, cells x genes), gene names, library sizes and cell names, with checks of the input."""
    x, names, cells = _table(data, genes, layer, gene_column)
    names = pd.Index(np.asarray(names).astype(str))
    x = sparse.csr_matrix(x)
    if x.shape[1] != len(names):
        raise ValueError(f"{name}: {x.shape[1]} columns but {len(names)} gene names")
    if x.shape[0] == 0:
        raise ValueError(f"{name}: no cells")
    v = x.data
    if len(v) and (not np.isfinite(v).all() or v.min() < 0 or np.any(v != np.floor(v))):
        raise ValueError(f"{name}: the matrix does not hold raw counts (non-negative integers). ReAcq models the counts, so "
                         "normalized or log-transformed values cannot be used. If the counts are stored in a layer, pass its "
                         'name, for example layer="counts"')
    total = np.asarray(x.sum(1)).ravel().astype(np.float64)
    if library is None:
        if len(names) < 5000:
            warnings.warn(f"{name}: library sizes were computed from only {len(names)} genes. If the matrix is a subset of the "
                          "measured genes, pass the library sizes over all genes with library=...", stacklevel=3)
        lib = total
    else:
        lib = obs_values(data, library, "library").astype(np.float64)
        if np.any(lib < total - 1e-6):
            raise ValueError(f"{name}: some library sizes are smaller than the sum of the counts")
    if np.any(lib <= 0):
        raise ValueError(f"{name}: {int((lib <= 0).sum())} cells have no counts; remove them first")
    return x, names, lib, pd.Index(cells)


def to_panel(x, names, panel):
    """Counts of the panel genes in panel order (columns with the same gene name are summed, missing genes are 0) and a mask
    of the panel genes that the data contain."""
    target = pd.Index(panel).get_indexer(names)
    use = np.flatnonzero(target >= 0)
    mapping = sparse.csr_matrix((np.ones(len(use), np.float32), (use, target[use])), shape=(len(names), len(panel)))
    counts = sparse.csr_matrix(x.astype(np.float32) @ mapping)
    counts.sort_indices()
    measured = np.zeros(len(panel), bool)
    measured[target[use]] = True
    return counts, measured
