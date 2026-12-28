"""PBMC and Andrews liver data: measurement shifts between datasets from the same samples or donors.

(1) PBMC across protocols (Ding et al., Nat Biotechnol 2020; SeuratData `pbmcsca`, author annotations): the same two PBMC
    samples profiled with 10x Chromium (reference: v2, v2-A, v2-B, v3) and with Drop-seq, inDrops, Seq-Well, CEL-Seq2 and
    Smart-seq2 (query groups). Nine annotated types ('Unassigned' dropped). Marker panel from the scMapNet marker database,
    ranked by mean expression in the 10x reference only, at most 150 genes per type.  -> data/pbmc
(2) Liver cells vs nuclei (Andrews et al., Hepatol Commun 2022, HLiCA asset): donors C58, C70 and C72 were profiled both as
    whole cells and as nuclei. Groups AndrewsCell and AndrewsNucleus use the liver marker panel and the ten liver classes
    (same crosswalk as prep_hlica.py); the MacParland reference stays the training set.  -> data/
Both write binomial draws at 1/2, 1/4, 1/8 and 1,000-count depth."""
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import io, sparse

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'pkg'
DING = ROOT / 'ext/ding2020'
PBMC = {'B cell': ['b cell', 'naive b cell', 'memory b cell'],
        'CD14+ monocyte': ['classical monocyte', 'cd14+ monocyte', 'monocyte'],
        'CD16+ monocyte': ['cd16+ monocyte', 'non-classical monocyte'],
        'CD4+ T cell': ['cd4+ t cell', 'naive cd4+ t cell', 'memory cd4+ t cell'],
        'Cytotoxic T cell': ['cd8+ t cell', 'cytotoxic t cell', 'cytotoxic cd8+ t cell'],
        'Dendritic cell': ['dendritic cell', 'myeloid dendritic cell', 'conventional dendritic cell'],
        'Megakaryocyte': ['megakaryocyte', 'platelet'],
        'Natural killer cell': ['natural killer cell'],
        'Plasmacytoid dendritic cell': ['plasmacytoid dendritic cell']}
GROUPS = {'Ref10x': ['10x Chromium (v2)', '10x Chromium (v2) A', '10x Chromium (v2) B', '10x Chromium (v3)'],
          'DropSeq': ['Drop-seq'], 'inDrops': ['inDrops'], 'SeqWell': ['Seq-Well'], 'CELSeq2': ['CEL-Seq2'],
          'SmartSeq2': ['Smart-seq2']}
CAP = 150


def draws(out, name, c, L, seed):
    (out / 'draws').mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(seed)
    for den in (2, 4, 8, 'a1000'):
        p = np.minimum(1.0, 1000.0 / L) if den == 'a1000' else np.full(len(L), 1.0 / den)
        k = c.copy().astype(np.int64); k.data = r.binomial(k.data, np.repeat(p, np.diff(k.indptr))); k.eliminate_zeros()
        tail = np.maximum(L - np.asarray(c.sum(1)).ravel(), 0).astype(np.int64)
        lt = np.maximum(np.asarray(k.sum(1)).ravel() + r.binomial(tail, p), 1).astype(np.float64)
        k = k.astype(np.float32)
        np.savez_compressed(out / 'draws' / f'{name}-{den}.npz', data=k.data, indices=k.indices, indptr=k.indptr, shape=k.shape, library=lt)


def save(out, name, c, L, y, donor, seed, extra=None):
    dn, dd = np.unique(np.asarray(donor).astype(str), return_inverse=True)
    np.savez_compressed(out / f'{name}.npz', data=c.data, indices=c.indices, indptr=c.indptr, shape=c.shape, library=L, y=y,
                        donor=dd, donors=dn, **(extra or {}))
    draws(out, name, c, L, seed)


def pbmc():
    out = ROOT / 'data/pbmc'; out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DING / 'meta.csv', index_col=0)
    genes = pd.Index([g.strip() for g in (DING / 'genes.txt').read_text().split('\n') if g.strip()])
    cells = [c.strip() for c in (DING / 'cells.txt').read_text().split('\n') if c.strip()]
    assert list(meta.index) == cells
    X = io.mmread(DING / 'counts.mtx').tocsc().T.tocsr()          # cells x genes
    assert np.all(X.data == np.floor(X.data))
    lib = np.asarray(X.sum(1)).ravel().astype(np.float64)
    keep = meta.CellType.ne('Unassigned').values
    classes = sorted(PBMC)
    ids = pd.read_csv(PKG / 'provenance/ensemble_ID_transfer_new.csv').dropna(subset=['SYMBOL', 'NCBI_Gene_ID'])
    ids['NCBI_Gene_ID'] = ids.NCBI_Gene_ID.astype(int)
    mk = pd.read_csv(PKG / 'provenance/marker_location.csv').merge(ids, left_on='id', right_on='NCBI_Gene_ID')
    cand = {c: sorted(set(mk.loc[mk['cell type'].isin(t), 'SYMBOL']) & set(genes)) for c, t in PBMC.items()}
    ref = np.flatnonzero(keep & meta.Method.isin(GROUPS['Ref10x']).values)
    Xr = X[ref].multiply(1e4 / lib[ref][:, None]).tocsr(); Xr.data = np.log1p(Xr.data)
    lab = meta.CellType.values[ref]
    prior = {}
    for c, gs in cand.items():
        mu = np.asarray(Xr[lab == c][:, genes.get_indexer(gs)].mean(0)).ravel()
        prior[c] = [gs[j] for j in np.argsort(-mu)[:CAP]]
    panel = pd.Index(sorted(set().union(*prior.values())))
    print({c: len(v) for c, v in prior.items()}, 'panel', len(panel), flush=True)
    pd.DataFrame({'SYMBOL': panel}).to_csv(out / 'panel.csv', index=False)
    (out / 'prior.json').write_text(json.dumps(prior, indent=1)); (out / 'classes.json').write_text(json.dumps(classes))
    P = X[:, genes.get_indexer(panel)].tocsr()
    qc = {}
    for i, (g, methods) in enumerate(GROUPS.items()):
        ix = np.flatnonzero(keep & meta.Method.isin(methods).values)
        y = np.array([classes.index(v) for v in meta.CellType.values[ix]], dtype=np.int64)
        save(out, g, P[ix], lib[ix], y, meta.Experiment.values[ix], 55100 + i, dict(method=meta.Method.values[ix].astype(str)))
        qc[g] = dict(cells=len(ix), median_library=float(np.median(lib[ix])), methods=methods,
                     classes={classes[k]: int(n) for k, n in enumerate(np.bincount(y, minlength=len(classes)))})
        print(g, qc[g], flush=True)
    (out / 'qc.json').write_text(json.dumps(qc, indent=1))


def liver_nuclei():
    import prep_hlica as ph
    out = ROOT / 'data'
    panel = pd.Index(pd.read_csv(PKG / 'data/MacParland/panel.csv').SYMBOL)
    names = json.loads((PKG / 'data/classes.json').read_text())
    cross = {v: k for k, vs in ph.HLICA.items() for v in vs}
    with h5py.File(ph.ASSET) as f:
        o = f['obs']
        df = pd.DataFrame({k: ph.col(o, k) for k in ['STUDY', 'donor_id', 'cell_type', 'condition', 'disease', 'suspension_type']})
        genes = pd.Index(ph.col(f['raw/var'], 'feature_name'))
        tgt = panel.get_indexer(genes); m = np.flatnonzero(tgt >= 0)
        mapping = sparse.csr_matrix((np.ones(len(m), np.float32), (m, tgt[m])), shape=(len(genes), len(panel)))
        mac = set(df.donor_id[df.STUDY.eq('MacParland_2018')])
        df['label'] = df.cell_type.map(cross)
        paired = ['C58', 'C70', 'C72']
        want = (df.STUDY.eq('Andrews_2022') & df.donor_id.isin(paired) & df.label.notna() & df.condition.eq('Healthy')
                & df.disease.eq('normal')).values
        rows = np.flatnonzero(want)
        rg = f['raw/X']; ptr = rg['indptr'][:]
        parts, libs = [], []
        for start in range(0, len(df), 8192):
            end = min(start + 8192, len(df)); sel = rows[(rows >= start) & (rows < end)]
            if not len(sel):
                continue
            a, b = ptr[start], ptr[end]
            v = sparse.csr_matrix((rg['data'][a:b].astype(np.float32), rg['indices'][a:b], ptr[start:end + 1] - a),
                                  shape=(end - start, len(genes)))[sel - start]
            parts.append((v @ mapping).tocsr()); libs.append(np.asarray(v.sum(1)).ravel())
        counts = sparse.vstack(parts, format='csr'); lib = np.concatenate(libs).astype(np.float64)
    sub = df.iloc[rows].reset_index(drop=True)
    qc = dict(donors_shared_with_reference=sorted(set(paired) & mac))
    for i, (name, susp) in enumerate((('AndrewsCell', 'cell'), ('AndrewsNucleus', 'nucleus'))):
        ix = np.flatnonzero(sub.suspension_type.eq(susp).values)
        y = np.array([names.index(l) for l in sub.label.iloc[ix]], dtype=np.int64)
        save(out, name, counts[ix], lib[ix], y, sub.donor_id.iloc[ix].values, 66100 + i)
        qc[name] = dict(cells=len(ix), median_library=float(np.median(lib[ix])),
                        donors=sub.donor_id.iloc[ix].value_counts().to_dict(),
                        labels={names[k]: int(n) for k, n in enumerate(np.bincount(y, minlength=len(names)))})
        print(name, qc[name], flush=True)
    (out / 'paired_qc.json').write_text(json.dumps(qc, indent=1, default=str))
    print(qc['donors_shared_with_reference'])


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    pbmc()
    liver_nuclei()
