"""Build a uniform count cache for every liver group: integer panel counts, whole-library size,
labels, donors and binomial draws (counts and library size) at one-half, one-quarter and one-eighth depth."""
import sys, json, gzip, csv
from pathlib import Path
import numpy as np
from scipy import sparse

PKG = Path(__file__).resolve().parents[1] / 'pkg'
OUT = Path(__file__).resolve().parents[1] / 'data'
sys.path.insert(0, str(PKG / 'code'))
NAMES = json.loads((PKG / 'data/classes.json').read_text())


def obs_rows(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt', newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def lattice_library(full):
    """Whole-library size from a log1p(CP10K) matrix built from integer counts."""
    full = full.tocsr().astype(np.float64)
    full.data = np.expm1(full.data)
    unit = np.minimum.reduceat(full.data, full.indptr[:-1])
    lib = np.rint(1e4 / unit)
    tot = np.asarray(full.sum(1)).ravel()
    assert np.allclose(tot, 1e4, rtol=1e-3), 'not CP10K'
    return lib


def to_counts(logpanel, lib):
    x = logpanel.tocsr().astype(np.float64)
    x.data = np.expm1(x.data) * np.repeat(lib / 1e4, np.diff(x.indptr))
    err = np.abs(x.data - np.rint(x.data)).max() if x.nnz else 0
    assert err < 0.02, err
    x.data = np.rint(x.data)
    x.eliminate_zeros()
    return x.astype(np.float32)


def thin(counts, lib, p, rng):
    c = counts.tocsr().astype(np.int64)
    k = c.copy(); k.data = rng.binomial(c.data, p)
    k.eliminate_zeros()
    tail = np.maximum(lib - np.asarray(c.sum(1)).ravel(), 0).astype(np.int64)
    lt = np.asarray(k.sum(1)).ravel() + rng.binomial(tail, p)
    return k.astype(np.float32), np.maximum(lt, 1).astype(np.float64)


def save(name, counts, lib, labels, donors, extra=None):
    y = np.array([NAMES.index(l) for l in labels], dtype=np.int64)
    dnames, d = np.unique(np.asarray(donors), return_inverse=True)
    counts = sparse.csr_matrix(counts, dtype=np.float32)
    assert counts.shape[0] == len(lib) == len(y)
    assert np.all(np.asarray(counts.sum(1)).ravel() <= lib + 1e-6)
    np.savez_compressed(OUT / f'{name}.npz', data=counts.data, indices=counts.indices, indptr=counts.indptr,
                        shape=counts.shape, library=lib, y=y, donor=d, donors=dnames, **(extra or {}))
    seed = {'MacParland': 52131}.get(name, 91213) + 7
    rng = np.random.default_rng(seed)
    for den in (2, 4, 8):
        k, lt = thin(counts, lib, 1 / den, rng)
        np.savez_compressed(OUT / 'draws' / f'{name}-{den}.npz', data=k.data, indices=k.indices, indptr=k.indptr,
                            shape=k.shape, library=lt)
    print(name, counts.shape, 'median lib', np.median(lib), np.bincount(y, minlength=10).tolist(), flush=True)


def count_source():
    """MacParland reference: integer counts on the panel and whole-library sizes, recovered from the released
    log-normalized matrices (log1p(1e4 k / L)); the smallest non-zero value of a cell corresponds to one count."""
    full = sparse.load_npz(PKG / 'data/MacParland/MacParland_full.npz')
    full.data = np.expm1(full.data.astype('float64'))
    unit = np.minimum.reduceat(full.data, full.indptr[:-1])
    library = np.rint(10000 / unit)
    raw = np.load(PKG / 'data/MacParland/MacParland_panel.npy')
    counts = np.rint(np.expm1(raw.astype('float64')) / unit[:, None])
    assert (library >= counts.sum(1)).all()
    assert np.max(abs(np.log1p(counts * 1e4 / library[:, None]) - raw)) < 1e-5
    return counts, library


def main():
    (OUT / 'draws').mkdir(parents=True, exist_ok=True)
    cnt, lib = count_source()
    obs = obs_rows(PKG / 'data/MacParland/MacParland_obs.csv')
    save('MacParland', sparse.csr_matrix(cnt), lib, [r['label'] for r in obs], [r['donor'] for r in obs])
    for g in ('Han', 'Immune'):      # development data only (Supplementary Section S2): liver cells of Han et al., Nature 2020 and Dominguez Conde et al., Science 2022
        obs = [r for r in obs_rows(PKG / f'data/{g}/obs.csv.gz') if r['label'] in NAMES]
        c = sparse.load_npz(PKG / f'data/{g}/int.npz')
        lib = np.load(PKG / f'data/{g}/library.npy').astype(np.float64)
        save(g, c, lib, [r['label'] for r in obs], [r['donor'] for r in obs])
    for g in ('AdultT0', 'AdultT1', 'Child'):
        allobs = obs_rows(PKG / f'data/{g}/obs.csv.gz')
        keep = np.array([r['label'] in NAMES for r in allobs])
        obs = [r for r in allobs if r['label'] in NAMES]
        lib = lattice_library(sparse.load_npz(PKG / f'data/{g}/full.npz'))
        panel = sparse.load_npz(PKG / f'data/{g}/panel.npz').tocsr()[np.flatnonzero(keep)]
        save(g, to_counts(panel, lib), lib, [r['label'] for r in obs], [r['donor'] for r in obs])
    for g in ('Narmada_2024', 'Watson_2025'):
        obs = obs_rows(PKG / f'data/shared_transfer/{g}/obs.csv.gz')
        z = np.load(PKG / f'data/shared_transfer/{g}/counts.npz')
        c = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        lib = np.array([float(r['library']) for r in obs])
        save(g.split('_')[0], c, lib, [r['label'] for r in obs], [r['donor'] for r in obs])


if __name__ == '__main__':
    main()
