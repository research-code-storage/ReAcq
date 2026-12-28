"""Lung task: Human Lung Cell Atlas core, 16 harmonized classes on a marker panel. Five studies are held out in turn; the
markers are ranked in the six studies that are never held out."""
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'ext/hlca/hlca_core.h5ad'
PKG = ROOT / 'pkg'
TEST = ('Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020')
CLASSES = {'AT1': ['AT1'], 'AT2': ['AT2'], 'Basal': ['Basal'], 'Secretory': ['Secretory'], 'Multiciliated': ['Multiciliated lineage'],
          'Macrophage': ['Macrophages'], 'Monocyte': ['Monocytes'], 'Dendritic': ['Dendritic cells'], 'Mast': ['Mast cells'],
          'T': ['T cell lineage'], 'NK': ['Innate lymphoid cell NK'], 'B': ['B cell lineage'],
          'Blood vessel EC': ['EC capillary', 'EC venous', 'EC arterial'],
          'Lymphatic EC': ['Lymphatic EC mature', 'Lymphatic EC differentiating', 'Lymphatic EC proliferating'],
          'Fibroblast': ['Fibroblasts', 'Myofibroblasts'], 'Smooth muscle': ['Smooth muscle FAM83D+', 'SM activated stress response']}
MARKERS = {'AT1': ['alveolar cell type 1', 'pneumocyte'], 'AT2': ['alveolar cell type 2', 'type ii pneumocyte'],
           'Basal': ['basal cell', 'basal epithelial cell'], 'Secretory': ['secretory cell', 'goblet cell'],
           'Multiciliated': ['ciliated cell'], 'Macrophage': ['alveolar macrophage', 'macrophage'],
           'Monocyte': ['monocyte', 'classical monocyte', 'cd14+ monocyte', 'cd16+ monocyte', 'non-classical monocyte'],
           'Dendritic': ['dendritic cell', 'plasmacytoid dendritic cell', 'conventional dendritic cell', 'myeloid dendritic cell'],
           'Mast': ['mast cell'], 'T': ['cd4+ t cell', 'cd8+ t cell', 'naive t cell', 'memory t cell', 'effector t cell'],
           'NK': ['natural killer cell'], 'B': ['b cell', 'plasma cell', 'naive b cell', 'memory b cell'],
           'Blood vessel EC': ['endothelial cell', 'endothelial cell of vascular tree'], 'Lymphatic EC': ['lymphatic endothelial cell'],
           'Fibroblast': ['fibroblast', 'myofibroblast cell'], 'Smooth muscle': ['smooth muscle cell', 'vascular smooth muscle cell(vsmc)']}
CAP = 150


def col(o, k):
    a = o[k]
    if isinstance(a, h5py.Group):
        c = a['categories']; c = c.asstr()[:] if c.dtype.kind in 'OS' else c[:]
        return c[a['codes'][:]]
    a = a[:]
    return a.astype(str) if a.dtype.kind in 'OS' else a


def read_rows(f, rows, cols, B=8192):
    X = f['X'] if 'raw' not in f else f['raw/X']
    ptr = X['indptr'][:]; ng = X.attrs['shape'][1] if 'shape' in X.attrs else None
    parts, libs = [], []
    n = len(ptr) - 1
    for start in range(0, n, B):
        end = min(start + B, n); sel = rows[(rows >= start) & (rows < end)]
        if not len(sel):
            continue
        a, b = ptr[start], ptr[end]
        v = sparse.csr_matrix((X['data'][a:b].astype(np.float32), X['indices'][a:b], ptr[start:end + 1] - a), shape=(end - start, ng))
        v = v[sel - start].tocsr()
        libs.append(np.asarray(v.sum(1)).ravel())
        parts.append(v[:, cols].tocsr())
    return sparse.vstack(parts, format='csr'), np.concatenate(libs)


def save_task(out, sub, counts, lib, classes):
    out.mkdir(parents=True, exist_ok=True); (out / 'draws').mkdir(exist_ok=True)
    qc = {}
    for i, s in enumerate(sorted(sub.study.unique())):
        ix = np.flatnonzero(sub.study.eq(s).values)
        c = counts[ix]; L = lib[ix]
        y = np.array([classes.index(v) for v in sub.label.iloc[ix]], dtype=np.int64)
        dn, dd = np.unique(sub.donor_id.iloc[ix].astype(str).values, return_inverse=True)
        np.savez_compressed(out / f'{s}.npz', data=c.data, indices=c.indices, indptr=c.indptr, shape=c.shape, library=L, y=y, donor=dd, donors=dn)
        r = np.random.default_rng(77000 + i)
        for den in (4, 8, 'a1000'):
            p = np.minimum(1.0, 1000.0 / L) if den == 'a1000' else np.full(len(L), 1.0 / den)
            k = c.copy().astype(np.int64); k.data = r.binomial(k.data, np.repeat(p, np.diff(k.indptr))); k.eliminate_zeros()
            tail = np.maximum(L - np.asarray(c.sum(1)).ravel(), 0).astype(np.int64)
            lt = np.maximum(np.asarray(k.sum(1)).ravel() + r.binomial(tail, p), 1).astype(np.float64)
            k = k.astype(np.float32)
            np.savez_compressed(out / 'draws' / f'{s}-{den}.npz', data=k.data, indices=k.indices, indptr=k.indptr, shape=k.shape, library=lt)
        qc[s] = dict(cells=len(ix), donors=len(dn), median_library=float(np.median(L)),
                     assays=sub.assay.iloc[ix].value_counts().to_dict(), classes=int((np.bincount(y, minlength=len(classes)) > 0).sum()))
        print(out.name, s, qc[s], flush=True)
    (out / 'qc.json').write_text(json.dumps(qc, indent=1, default=str))


def main():
    with h5py.File(ASSET) as f:
        o = f['obs']
        df = pd.DataFrame({k: col(o, k) for k in ['study', 'donor_id', 'assay', 'ann_level_3']})
        var = f['raw/var'] if 'raw' in f else f['var']
        allg = pd.Index(col(var, 'feature_name') if 'feature_name' in var else col(var, var.attrs['_index']))
        first = ~allg.duplicated()
        genes = allg[first]                       # unique symbols (first occurrence)
        gpos = np.flatnonzero(first)              # their column positions in the matrix
        src = ~df.study.isin(TEST).values
        # marker panel from the scMapNet database, ranked by expression in the studies that are never held out
        lv3 = {v: k for k, vs in CLASSES.items() for v in vs}
        df['label'] = df.ann_level_3.map(lv3)
        ids = pd.read_csv(PKG / 'provenance/ensemble_ID_transfer_new.csv').dropna(subset=['SYMBOL', 'NCBI_Gene_ID'])
        ids['NCBI_Gene_ID'] = ids.NCBI_Gene_ID.astype(int)
        mk = pd.read_csv(PKG / 'provenance/marker_location.csv').merge(ids, left_on='id', right_on='NCBI_Gene_ID')
        cand = {c: sorted(set(mk.loc[mk['cell type'].isin(t), 'SYMBOL']) & set(genes)) for c, t in MARKERS.items()}
        rng = np.random.default_rng(3)
        pick = np.flatnonzero(src & df.label.notna().values)
        pick = np.sort(rng.choice(pick, min(80000, len(pick)), replace=False))
        allc = sorted(set().union(*cand.values())); ci = gpos[genes.get_indexer(allc)]
        X, Lp = read_rows(f, pick, ci)
        X = X.multiply(1e4 / Lp[:, None]).tocsr(); X.data = np.log1p(X.data)
        lab = df.label.values[pick]
        prior = {}
        for c, gs in cand.items():
            m = lab == c
            if not m.any() or not gs:
                prior[c] = gs[:CAP]; continue
            mu = np.asarray(X[m][:, [allc.index(g) for g in gs]].mean(0)).ravel()
            prior[c] = [gs[j] for j in np.argsort(-mu)[:CAP]]
        print({c: len(v) for c, v in prior.items()}, flush=True)
        panel = pd.Index(sorted(set().union(*prior.values())))
        out = ROOT / 'data/lung'; out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'SYMBOL': panel}).to_csv(out / 'panel.csv', index=False)
        (out / 'prior.json').write_text(json.dumps(prior, indent=1))
        classes = sorted(CLASSES); (out / 'classes.json').write_text(json.dumps(classes))
        rows = np.flatnonzero(df.label.notna().values)
        counts, lib = read_rows(f, rows, gpos[genes.get_indexer(panel)])
        save_task(out, df.iloc[rows].reset_index(drop=True), counts, lib, classes)


if __name__ == '__main__':
    main()
