"""Gene panels: user-defined panels, automatic marker selection and the four panels of the paper."""
import hashlib
import io
import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .data import obs_values, read_counts


# The panels of the paper consist of marker genes of the scMapNet marker database (Yu et al., J Adv Res 2026; CC BY-NC 4.0). The
# database is not part of this package: users download its two files, and panel_rows.json holds the row numbers of the marker
# genes in marker_location.csv (first row below the header = 0).
SCMAPNET = "https://raw.githubusercontent.com/Yuz7/scMapNet/831e18db7fb3a1a17c627954cfb8ba731395345b/treemap/"
SCMAPNET_FILES = {"marker_location.csv": "980bdf53a9e06c424082b5dbd6df379da575160a4266cf6e50231df35be3477a",
                  "ensemble_ID_transfer_new.csv": "08719e9929548b00a7c0946004345894b6da16117e3a4d95a61a85098a409145"}


def build_panels(folder):
    """The four panels of the paper, {"liver": {cell type: marker genes}, "lung": ..., "pancreas": ..., "pbmc": ...}.

    folder: folder with marker_location.csv and ensemble_ID_transfer_new.csv of the scMapNet marker database. "reacq panels"
    shows where to download them."""
    tables = []
    for name, digest in SCMAPNET_FILES.items():
        path = Path(folder) / name
        if not path.is_file():
            raise ValueError(f"{path} does not exist. Download it from {SCMAPNET}{name}")
        text = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(text).hexdigest() != digest:
            raise ValueError(f"{path} is not the version used in the paper. Download it from {SCMAPNET}{name}")
        tables.append(pd.read_csv(io.BytesIO(text)))
    markers, ids = tables
    ids = ids.dropna(subset=["NCBI_Gene_ID", "SYMBOL"]).drop_duplicates("NCBI_Gene_ID")
    genes = markers["id"].map(ids.set_index("NCBI_Gene_ID").SYMBOL)
    rows = json.loads(resources.files("reacq").joinpath("panel_rows.json").read_text(encoding="utf8"))
    return {panel: {t: sorted(genes.iloc[r]) for t, r in types.items()} for panel, types in rows.items()}


def load_panel(panel):
    """(genes, markers) of a panel. markers: marker genes of each cell type, or None.

    panel: a list of genes, a dictionary {cell type: marker genes}, a .txt file with one gene per line, or a .json file with
    such a dictionary."""
    if isinstance(panel, (str, Path)):
        path = Path(panel)
        if not path.is_file():
            raise ValueError(f"the panel file {str(panel)!r} does not exist (\"reacq panels\" shows how to create the panels of the paper)")
        text = path.read_text(encoding="utf8")
        panel = json.loads(text) if path.suffix.lower() == ".json" else [g.strip() for g in text.splitlines() if g.strip()]
    if isinstance(panel, dict):
        markers = {str(t): sorted({str(g) for g in genes}) for t, genes in panel.items() if len(genes)}
        genes = sorted(set().union(*markers.values())) if markers else []
    else:
        markers, genes = None, list(dict.fromkeys(str(g) for g in panel))
    if len(genes) < 2:
        raise ValueError("the panel holds fewer than two genes")
    return genes, markers


def select_markers(reference, labels, n_genes=100, *, genes=None, layer=None, library=None, gene_column=None):
    """Marker genes of each cell type, selected from the labeled reference alone: the genes with the largest difference
    between the mean log expression in the cell type and in all other cells. Returns {cell type: genes}, which can be used as
    a panel. A convenience for tissues without a curated panel; the paper used curated marker genes throughout."""
    x, names, lib, _ = read_counts(reference, genes, layer, library, gene_column, "reference")
    y = obs_values(reference, labels, "labels").astype(str)
    x = x.astype(np.float64).multiply(1e4 / lib[:, None]).tocsr()
    x.data = np.log1p(x.data)
    types, code = np.unique(y, return_inverse=True)
    if len(types) < 2:
        raise ValueError("the reference needs at least two cell types")
    one_hot = sparse.csr_matrix((np.ones(len(y)), (code, np.arange(len(y)))), shape=(len(types), len(y)))
    total = np.asarray((one_hot @ x).todense())
    n = np.bincount(code).astype(float)
    markers = {}
    for c, t in enumerate(types):
        inside = total[c] / n[c]
        outside = (total.sum(0) - total[c]) / (n.sum() - n[c])
        diff = pd.Series(inside - outside).groupby(np.asarray(names)).max()
        diff = diff[diff > 0].sort_values(ascending=False, kind="stable")
        markers[str(t)] = sorted(diff.index[:n_genes])
    return markers


def read_gene_sets(path, genes, min_genes=3, max_genes=80, max_size=500):
    """Panel gene x gene set matrix from a GMT file: sets of at most max_size genes with min_genes to max_genes genes on the
    panel; sets that are identical on the panel are kept once."""
    index = pd.Index(genes)
    sets, seen = [], set()
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        members = set(line.split("\t")[2:])
        members.discard("")
        ids = tuple(sorted(members.intersection(index)))
        if len(members) <= max_size and min_genes <= len(ids) <= max_genes and ids not in seen:
            sets.append(ids)
            seen.add(ids)
    if not sets:
        raise ValueError(f"no gene set in {path} has {min_genes} to {max_genes} genes on the panel")
    m = np.zeros((len(index), len(sets)), np.float32)
    for j, ids in enumerate(sets):
        m[index.get_indexer(ids), j] = 1
    return m
