"""scNym baseline (Kimmel & Kelley, Genome Res 2021) on the same gene panel, reference cells, downsampled counts and seeds as
the other methods. scNym also uses the unlabeled query cells: it is trained transductively on the labeled
reference and one unlabeled query (MixMatch semi-supervision plus a domain adversary), one model per query, depth and
seed, with the package's configuration for queries without new cell types ('no_new_identity'). Input: log1p(CPM) of the
panel, CPM over the cell's full library (scNym requires log1p(CPM)). Environment: exp/setup_scnym_env.sh (scnym 0.3.2 on
current PyTorch, two patches described in the header of that script).
Liver: MacParland -> query groups; pancreas: leave one dataset out; PBMC: 10x -> other technologies;
lung: leave one study out (training capped at --cap cells per study and type, as for every other method).
Output: runs/base_scnym[_<tissue>][<tag>]/preds/<group>-<seed>.npz (pred columns: observed, 1/4, 1/8, ~1,000).
Run: env_scnym/bin/python exp/baseline_scnym.py [--tissue T] [--groups ...] [--tag ...]"""
import argparse, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm  # noqa: E402


def log1p_cpm(c, lib):
    x = sparse.csr_matrix(c).astype(np.float64)
    x.data = np.log1p(x.data * np.repeat(1e6 / np.maximum(lib, 1), np.diff(x.indptr)))
    return x.astype(np.float32)


def scnym_one(ref_c, ref_lib, ref_y, q_c, q_lib, genes, seed, config='no_new_identity'):
    """Train scNym on the labeled reference + one unlabeled query view; return the query labels."""
    import tempfile, anndata as ad, torch
    from scnym import api
    np.random.seed(seed); torch.manual_seed(seed)
    X = sparse.vstack([log1p_cpm(ref_c, ref_lib), log1p_cpm(q_c, q_lib)]).tocsr()
    a = ad.AnnData(X); a.var_names = list(genes)
    a.obs['label'] = [str(v) for v in ref_y] + [api.UNLABELED_TOKEN] * q_c.shape[0]
    with tempfile.TemporaryDirectory() as td:
        api.scnym_api(adata=a, task='train', groupby='label', out_path=td, config=config)
        q = a[ref_c.shape[0]:].copy()
        api.scnym_api(adata=q, task='predict', trained_model=td, config=config)
    return np.array([int(v) for v in q.obs['scNym']])


def scnym(ref_c, ref_lib, ref_y, queries, genes, seed):
    """One scNym model per query view (queries: list of (counts, library))."""
    return [scnym_one(ref_c, ref_lib, ref_y, c, l, genes, seed) for c, l in queries]


def views(g):
    e = rm.load_group(g)
    return e, [(e['counts'], e['library'])] + [rm.load_draw(g, d) for d in (4, 8, 'a1000')]


def run_lung(a, genes):
    out = rm.RUNS / f'base_scnym_{a.tissue}{a.tag}'; (out / 'preds').mkdir(parents=True, exist_ok=True)
    ALL, TEST = rm.TISSUE['all'], rm.TISSUE['test']
    sets = {d: rm.load_group(d) for d in ALL}
    t0 = time.time()
    for seed in a.seeds:
        for test in TEST:
            src = rm.holdout_split(sets, test, seed, a.cap)
            e = sets[test]
            vs = [(e['counts'], e['library'])] + [rm.load_draw(test, d) for d in (4, 8, 'a1000')]
            P = np.stack(scnym(src['counts'], src['library'], src['y'], vs, genes, seed), 1).astype(np.int16)
            trained = np.bincount(src['y'], minlength=rm.K) > 0
            np.savez_compressed(out / 'preds' / f'{test}-{seed}.npz', pred=P, y=e['y'], donor=e['donor'], trained=trained)
            print('scnym', test, seed, f'{time.time() - t0:.0f}s', flush=True)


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
    out = rm.RUNS / f'base_scnym{"" if a.tissue == "liver" else "_" + a.tissue}{a.tag}'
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
            preds = scnym(c, lib, y, qs, genes, seed)
            for i, (g, e) in enumerate(meta):
                P = np.stack(preds[4 * i:4 * i + 4], 1).astype(np.int8)
                np.savez_compressed(out / 'preds' / f'{g}-{seed}.npz', pred=P, y=e['y'], donor=e['donor'])
                print('scnym', g, seed, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
