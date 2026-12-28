"""SingleR baseline (BiocPy port of the Bioconductor method) on the same gene panel, reference cells and downsampled counts as
the other methods. Runs in its own environment (environment/requirements_singler.txt); needs only NumPy/SciPy and singler.
Liver: MacParland -> query groups; pancreas: leave one dataset out; PBMC: 10x -> other technologies; lung: leave one study out
(reference capped at --cap cells per study and type, once per seed, as in rmap.holdout_split).
Output: runs/base_singler[_<tissue>][<tag>]/preds/<group>-<seed>.npz (pred columns: observed, 1/4, 1/8, ~1,000); SingleR is
deterministic, so that the files outside the lung carry the seed label 0."""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy import sparse
import singler

ROOT = Path(__file__).resolve().parents[1]
LIVER = ['Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child']
PANCREAS = ['Baron', 'Segerstolpe', 'Lawlor']
PBMC = ['DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2']
LUNG_TEST = ['Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020']


def mat(path):
    z = np.load(path, allow_pickle=True)
    return z, sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))


def lognorm(c, lib):
    x = c.tocsr().astype(np.float64)
    x.data = np.log1p(x.data * np.repeat(1e4 / np.maximum(lib, 1), np.diff(x.indptr)))
    return x


def holdout_split(sets, test, seed, cap, ALL):
    """Same cells as rmap.holdout_split."""
    rng = np.random.default_rng(seed * 1000 + ALL.index(test))
    banned = set(sets[test][0]['donors'].tolist())
    parts = []
    for d in ALL:
        if d == test:
            continue
        z, c = sets[d]
        ok = ~np.isin(z['donors'][z['donor']], list(banned))
        rows = []
        for k in np.unique(z['y'][ok]):
            idx = np.flatnonzero(ok & (z['y'] == k))
            rows.append(rng.choice(idx, min(cap, len(idx)), replace=False))
        rows = np.sort(np.concatenate(rows))
        parts.append((c[rows], z['library'][rows], z['y'][rows]))
    return sparse.vstack([p[0] for p in parts]).tocsr(), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])


def predict(data, group, built):
    """Labels of the query at the four depths."""
    z, c = mat(data / f'{group}.npz')
    views = [(c, z['library'])]
    for d in (4, 8, 'a1000'):
        zd, cd = mat(data / 'draws' / f'{group}-{d}.npz'); views.append((cd, zd['library']))
    P = [np.array([int(v) for v in singler.classify_single(lognorm(cv, lv).T.tocsc(), built, num_threads=16).column('best')])
         for cv, lv in views]
    return z, np.stack(P, 1).astype(np.int8)


def train(ref, y, genes):
    return singler.train_single(ref.T.tocsc(), [str(v) for v in y], genes, test_features=genes, num_threads=16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tissue', default='liver', choices=['liver', 'pancreas', 'pbmc', 'lung'])
    ap.add_argument('--groups', nargs='*', default=None, help='liver/pbmc: query groups (default: all)')
    ap.add_argument('--tag', default='', help='suffix of the output run name')
    ap.add_argument('--cap', type=int, default=800)
    a = ap.parse_args()
    data = ROOT / 'data' / ('' if a.tissue == 'liver' else a.tissue)
    panel = ROOT / 'pkg/data/MacParland/panel.csv' if a.tissue == 'liver' else data / 'panel.csv'
    genes = [l.strip() for l in panel.read_text().split()[1:]]
    out = ROOT / 'runs' / ('base_singler' + ('' if a.tissue == 'liver' else '_' + a.tissue) + a.tag)
    (out / 'preds').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tissue == 'lung':
        ALL = list(json.loads((data / 'qc.json').read_text()))
        sets = {d: mat(data / f'{d}.npz') for d in ALL}
        for seed in (17, 37, 71):
            for test in LUNG_TEST:
                c, L, y = holdout_split(sets, test, seed, a.cap, ALL)
                z, P = predict(data, test, train(lognorm(c, L), y, genes))
                np.savez_compressed(out / 'preds' / f'{test}-{seed}.npz', pred=P, y=z['y'], donor=z['donor'],
                                    trained=np.bincount(y, minlength=64) > 0)
                print('singler', test, seed, f'{time.time() - t0:.0f}s', flush=True)
        return
    if a.tissue == 'pancreas':
        jobs = [([d for d in PANCREAS if d != t], [t]) for t in PANCREAS]
    elif a.tissue == 'pbmc':
        jobs = [(['Ref10x'], a.groups or PBMC)]
    else:
        jobs = [(['MacParland'], a.groups or LIVER)]
    for refs, queries in jobs:
        zs = [mat(data / f'{d}.npz') for d in refs]
        built = train(sparse.vstack([lognorm(c, z['library']) for z, c in zs]).tocsr(), np.concatenate([z['y'] for z, _ in zs]), genes)
        for g in queries:
            z, P = predict(data, g, built)
            np.savez_compressed(out / 'preds' / f'{g}-0.npz', pred=P, y=z['y'], donor=z['donor'])
            print('singler', g, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
