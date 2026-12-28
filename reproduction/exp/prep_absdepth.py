"""1,000-count depth of the liver and pancreas data: each cell is binomially thinned to an expected library size of 1,000
(cells with fewer counts are kept as observed). Stored as draws/<group>-a1000.npz (run after prep_liver.py, prep_hlica.py,
prep_paired.py and prep_pancreas.py)."""
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT = Path(__file__).resolve().parents[1]
TARGET = 1000.0
for data in (ROOT / 'data', ROOT / 'data' / 'pancreas'):
    for f in sorted(data.glob('*.npz')):
        z = np.load(f, allow_pickle=True)
        c = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape'])).astype(np.int64)
        L = z['library'].astype(np.float64)
        p = np.minimum(1.0, TARGET / L)
        rng = np.random.default_rng(31337 + len(f.stem))
        k = c.copy(); k.data = rng.binomial(k.data, np.repeat(p, np.diff(k.indptr))); k.eliminate_zeros()
        tail = np.maximum(L - np.asarray(c.sum(1)).ravel(), 0).astype(np.int64)
        lt = np.maximum(np.asarray(k.sum(1)).ravel() + rng.binomial(tail, p), 1).astype(np.float64)
        k = k.astype(np.float32)
        np.savez_compressed(data / 'draws' / f'{f.stem}-a1000.npz', data=k.data, indices=k.indices, indptr=k.indptr,
                            shape=k.shape, library=lt)
        print(f.stem, 'median depth', np.median(L), '->', np.median(lt), flush=True)
