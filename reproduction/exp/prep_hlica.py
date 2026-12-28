"""Extract five external liver cohorts from the versioned HLiCA asset (sha256 checked): Henderson (Edinburgh), Narmada, Watson,
Guilliams, Thomann. Crosswalk: atlas consensus labels -> ten reference classes; cells with other labels are left out."""
import hashlib, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'pkg'
ASSET = ROOT / 'ext/hlica/hlica.h5ad'
OUT = ROOT / 'data'
SHA = '0debee2abeceaff4ea8de14a5032fa4229402e4969cbe255c9a654317bbca374'
NAMES = json.loads((PKG / 'data/classes.json').read_text())
HLICA = {'Endothelial': ['endothelial cell of artery', 'endothelial cell of periportal hepatic sinusoid',
                         'endothelial cell of pericentral hepatic sinusoid', 'endothelial cell of hepatic portal vein',
                         'blood vessel endothelial cell', 'endothelial cell of sinusoid', 'endothelial cell of lymphatic vessel'],
         'Stellate': ['hepatic stellate cell'], 'Macrophage': ['Kupffer cell', 'TREM2-positive macrophage'],
         'T': ['helper T cell', 'mucosal-associated invariant T cell', 'CD8-positive, alpha-beta T cell', 'exhausted T cell',
               'regulatory T cell'],
         'B': ['IgG memory B cell', 'IgA memory B cell', 'B cell, CD19-positive'], 'Plasma': ['plasma cell'],
         'NK': ['natural killer cell'],
         'Hepatocyte': ['hepatocyte', 'periportal region hepatocyte', 'centrilobular region hepatocyte'],
         'Cholangiocyte': ['intrahepatic cholangiocyte', 'cholangiocyte', 'large mucus secreting cholangiocyte']}
TEST = {'Henderson_unpublished': 'Edinburgh', 'Narmada_2024': 'Narmada', 'Watson_2025': 'Watson',
        'Guilliams_2022': 'Guilliams', 'Thomann_2026': 'Thomann'}


def col(o, k):
    a = o[k]
    if isinstance(a, h5py.Group):
        cats = a['categories']
        cats = cats.asstr()[:] if cats.dtype.kind in 'OS' else cats[:]
        return cats[a['codes'][:]]
    a = a[:]
    return a.astype(str) if a.dtype.kind in 'OS' else a


def thin_save(name, c, lib, seed):
    rng = np.random.default_rng(seed)
    for den in (2, 4, 8):
        k = c.copy().astype(np.int64); k.data = rng.binomial(k.data, 1 / den); k.eliminate_zeros()
        tail = np.maximum(lib - np.asarray(c.sum(1)).ravel(), 0).astype(np.int64)
        lt = np.maximum(np.asarray(k.sum(1)).ravel() + rng.binomial(tail, 1 / den), 1).astype(np.float64)
        k = k.astype(np.float32)
        np.savez_compressed(OUT / 'draws' / f'{name}-{den}.npz', data=k.data, indices=k.indices, indptr=k.indptr,
                            shape=k.shape, library=lt)


def main():
    h = hashlib.sha256()
    with ASSET.open('rb') as s:
        for chunk in iter(lambda: s.read(16 << 20), b''):
            h.update(chunk)
    assert h.hexdigest() == SHA, h.hexdigest()
    panel = pd.Index(pd.read_csv(PKG / 'data/MacParland/panel.csv').SYMBOL)
    cross = {v: k for k, vs in HLICA.items() for v in vs}
    with h5py.File(ASSET) as f:
        o = f['obs']
        df = pd.DataFrame({k: col(o, k) for k in ['STUDY', 'donor_id', 'SAMPLE', 'cell_type', 'condition', 'disease',
                                                  'suspension_type', 'assay']})
        df['cell_id'] = col(o, o.attrs['_index'])
        genes = pd.Index(col(f['raw/var'], 'feature_name'))
        tgt = panel.get_indexer(genes); m = np.flatnonzero(tgt >= 0)
        mapping = sparse.csr_matrix((np.ones(len(m), np.float32), (m, tgt[m])), shape=(len(genes), len(panel)))
        for s in TEST:   # every test study shares no donor or sample with any other study in the atlas
            inside = df.STUDY.eq(s)
            assert set(df.donor_id[inside]).isdisjoint(set(df.donor_id[~inside])), s
            assert set(df.SAMPLE[inside]).isdisjoint(set(df.SAMPLE[~inside])), s
        df['label'] = df.cell_type.map(cross)
        want = df.STUDY.isin(list(TEST)) & df.condition.eq('Healthy') & df.disease.eq('normal')
        rg = f['raw/X']; ptr = rg['indptr'][:]
        rows = np.flatnonzero(want.values)
        parts, libs = [], []
        B = 8192
        for start in range(0, len(df), B):
            end = min(start + B, len(df))
            sel = rows[(rows >= start) & (rows < end)]
            if not len(sel):
                continue
            a, b = ptr[start], ptr[end]
            val = rg['data'][a:b]
            v = sparse.csr_matrix((val.astype(np.float32), rg['indices'][a:b], ptr[start:end + 1] - a), shape=(end - start, len(genes)))
            v = v[sel - start]
            assert np.all(v.data == np.floor(v.data)) and np.all(v.data >= 0)
            parts.append((v @ mapping).tocsr()); libs.append(np.asarray(v.sum(1)).ravel())
            print('block', start, flush=True) if start % (B * 16) == 0 else None
        counts = sparse.vstack(parts, format='csr'); lib = np.concatenate(libs).astype(np.float64)
    sub = df.iloc[rows].reset_index(drop=True)
    qc = {}
    for i, (s, name) in enumerate(TEST.items()):
        ix = np.flatnonzero(sub.STUDY.eq(s).values & sub.label.notna().values)
        c = counts[ix]; L = lib[ix]; assert (L > 0).all()
        y = np.array([NAMES.index(l) for l in sub.label.iloc[ix]], dtype=np.int64)
        dn, d = np.unique(sub.donor_id.iloc[ix].astype(str).values, return_inverse=True)
        susp = sub.suspension_type.iloc[ix].astype(str).values
        np.savez_compressed(OUT / f'{name}.npz', data=c.data, indices=c.indices, indptr=c.indptr, shape=c.shape,
                            library=L, y=y, donor=d, donors=dn, suspension=susp)
        thin_save(name, c, L, 91300 + i)
        jx = np.flatnonzero(sub.STUDY.eq(s).values & sub.label.isna().values)      # labels outside the crosswalk
        qc[name] = dict(study=s, mapped=len(ix), unmapped=len(jx), donors=len(dn), median_library=float(np.median(L)),
                        suspension=pd.Series(susp).value_counts().to_dict(),
                        labels={NAMES[k]: int(n) for k, n in enumerate(np.bincount(y, minlength=len(NAMES)))},
                        excluded=sub.cell_type.iloc[jx].value_counts().to_dict())
        print(name, qc[name], flush=True)
    (OUT / 'hlica_qc.json').write_text(json.dumps(qc, indent=1, default=str))


if __name__ == '__main__':
    main()
