"""Marker hierarchy of a gene panel and its 64 x 64 marker image: every marker gene of a cell type is one leaf (a gene that
marks several cell types has one leaf per type), and the leaves are laid out along a Hilbert curve."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(3)


class MarkerTree:
    def __init__(self, ref):
        """ref: folder with panel.csv (gene symbols) and prior.json (marker genes of each cell type)."""
        ref = Path(ref)
        self.genes = pd.Index(pd.read_csv(ref / 'panel.csv').SYMBOL)
        sets = json.loads((ref / 'prior.json').read_text())
        leaves = [self.genes.get_loc(g) for name in sorted(sets) for g in sorted(sets[name])]
        self.gene = np.asarray(leaves, dtype=np.int64)                # leaf -> gene
        # position of the d-th pixel of a Hilbert curve over the 64 x 64 image
        d = np.arange(4096); tmp = d.copy(); x = np.zeros_like(d); y = np.zeros_like(d)
        for s in [1, 2, 4, 8, 16, 32]:
            rx = (tmp // 2) & 1; ry = (tmp ^ rx) & 1; flip = (ry == 0) & (rx == 1)
            x[flip] = s - 1 - x[flip]; y[flip] = s - 1 - y[flip]
            rot = (ry == 0); x[rot], y[rot] = y[rot].copy(), x[rot].copy()
            x += s * rx; y += s * ry; tmp //= 4
        self.layout = np.empty((64, 64), dtype='int64')               # pixel -> leaf
        self.layout[y, x] = d * len(leaves) // 4096
        assert len(np.unique(self.layout)) == len(leaves)
