"""Reactome gene sets of the gene-set transformer (MSigDB 2025.1.Hs, C2 canonical pathways; see DATA.md)."""
from pathlib import Path
import numpy as np

GMT = Path(__file__).resolve().parents[1] / 'ext/msigdb/c2.cp.reactome.v2025.1.Hs.symbols.gmt'


def membership(genes):
    """Panel gene x gene set matrix: sets of at most 500 genes with 3 to 80 panel genes; duplicates on the panel removed."""
    sets, seen = [], set()
    for line in GMT.read_text(encoding='utf8').splitlines():
        name, _, *members = line.split('\t')
        g = set(members); ids = tuple(sorted(g.intersection(genes)))
        if len(g) <= 500 and 3 <= len(ids) <= 80 and ids not in seen:
            sets.append(ids); seen.add(ids)
    m = np.zeros((len(genes), len(sets)), np.float32)
    for j, s in enumerate(sets):
        m[genes.get_indexer(s), j] = 1
    return m
