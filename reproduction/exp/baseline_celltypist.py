"""CellTypist baseline on the same gene panel, reference cells and downsampled counts as the other methods.
Logistic regression (celltypist.train, 500 iterations, no SGD) on log1p(1e4 k / L); prediction without majority voting.
Liver: MacParland -> query groups; pancreas: leave one dataset out; PBMC: 10x -> other technologies;
lung: leave one study out (training capped at --cap cells per study and type, as for every other method).
Output: runs/base_celltypist[_<tissue>][<tag>]/preds/<group>-<seed>.npz (pred columns: observed, 1/4, 1/8, ~1,000).
Run on CPU: CUDA_VISIBLE_DEVICES= python exp/baseline_celltypist.py [--tissue T] [--groups ...] [--tag ...]"""
import argparse, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm  # noqa: E402


def lognorm(c, lib):
    x = c.tocsr().astype(np.float64)
    x.data = np.log1p(x.data * np.repeat(1e4 / np.maximum(lib, 1), np.diff(x.indptr)))
    return x.astype(np.float32)


def views(g):
    e = rm.load_group(g)
    return e, [(e['counts'], e['library'])] + [rm.load_draw(g, d) for d in (4, 8, 'a1000')]


def celltypist_fit(c, lib, y, genes, seed):
    import anndata as ad, celltypist
    a = ad.AnnData(lognorm(c, lib)); a.var_names = list(genes); a.obs['label'] = [str(v) for v in y]
    np.random.seed(seed)
    return celltypist.train(a, labels='label', check_expression=False, n_jobs=8, max_iter=500, use_SGD=False)


def celltypist_predict(model, c, lib, genes):
    import anndata as ad, celltypist
    a = ad.AnnData(lognorm(c, lib)); a.var_names = list(genes)
    r = celltypist.annotate(a, model=model, majority_voting=False)
    return r.predicted_labels['predicted_labels'].astype(int).to_numpy()


def run_lung(a, genes):
    out = rm.RUNS / f'base_celltypist_{a.tissue}{a.tag}'; (out / 'preds').mkdir(parents=True, exist_ok=True)
    ALL, TEST = rm.TISSUE['all'], rm.TISSUE['test']
    sets = {d: rm.load_group(d) for d in ALL}
    t0 = time.time()
    for seed in a.seeds:
        for test in TEST:
            src = rm.holdout_split(sets, test, seed, a.cap)
            e = sets[test]
            vs = [(e['counts'], e['library'])] + [rm.load_draw(test, d) for d in (4, 8, 'a1000')]
            m = celltypist_fit(src['counts'], src['library'], src['y'], genes, seed)
            P = np.stack([celltypist_predict(m, c, l, genes) for c, l in vs], 1).astype(np.int16)
            trained = np.bincount(src['y'], minlength=rm.K) > 0
            np.savez_compressed(out / 'preds' / f'{test}-{seed}.npz', pred=P, y=e['y'], donor=e['donor'], trained=trained)
            print('celltypist', test, seed, f'{time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tissue', default='liver', choices=['liver', 'pancreas', 'lung', 'pbmc'])
    ap.add_argument('--groups', nargs='*', default=None, help='liver/pbmc: query groups (default: all)')
    ap.add_argument('--tag', default='', help='suffix of the output run name')
    ap.add_argument('--cap', type=int, default=800)
    ap.add_argument('--seeds', nargs='+', type=int, default=[17, 37, 71])
    a = ap.parse_args()
    if a.tissue != 'liver':
        rm.set_tissue(a.tissue)
    import pandas as pd
    genes = list(pd.read_csv(rm.TISSUE['ref'] / 'panel.csv').SYMBOL)
    if a.tissue == 'lung':
        return run_lung(a, genes)
    out = rm.RUNS / f'base_celltypist{"" if a.tissue == "liver" else "_" + a.tissue}{a.tag}'
    (out / 'preds').mkdir(parents=True, exist_ok=True)
    if a.tissue == 'pancreas':
        jobs = [(t, [d for d in rm.PANCREAS if d != t], [t]) for t in rm.PANCREAS]
    elif a.tissue == 'pbmc':
        jobs = [('all', [rm.SOURCE], a.groups or rm.PBMC)]
    else:
        jobs = [('all', [rm.SOURCE], a.groups or rm.LIVER)]
    t0 = time.time()
    for seed in a.seeds:
        for _, trs, tests in jobs:
            tr = [rm.load_group(d) for d in trs]
            c = sparse.vstack([t['counts'] for t in tr]).tocsr(); lib = np.concatenate([t['library'] for t in tr])
            y = np.concatenate([t['y'] for t in tr])
            qs, meta = [], []
            for g in tests:
                e, vs = views(g); qs += vs; meta.append((g, e))
            m = celltypist_fit(c, lib, y, genes, seed)
            preds = [celltypist_predict(m, qc, ql, genes) for qc, ql in qs]
            for i, (g, e) in enumerate(meta):
                P = np.stack(preds[4 * i:4 * i + 4], 1).astype(np.int8)
                np.savez_compressed(out / 'preds' / f'{g}-{seed}.npz', pred=P, y=e['y'], donor=e['donor'])
                print('celltypist', g, seed, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
