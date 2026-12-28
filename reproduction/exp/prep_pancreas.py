"""Human pancreas across three protocols (inDrops UMI, Smart-seq2 reads, SMARTer/C1 reads).
Builds a marker panel from the scMapNet marker database, harmonizes labels and writes count caches plus
binomial draws in the same format as the liver data."""
import gzip, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'ext' / 'pancreas'
PKG = ROOT / 'pkg'
OUT = ROOT / 'data' / 'pancreas'
CLASSES = ['Acinar', 'Alpha', 'Beta', 'Delta', 'Ductal', 'Endothelial', 'Gamma', 'Macrophage', 'Mast', 'Stellate']
MARKER_TYPES = {
    'Alpha': ['alpha cell (α cell)'], 'Beta': ['beta cell(β cell)'], 'Delta': ['delta cell'],
    'Gamma': ['pancreatic polypeptide cell'], 'Acinar': ['acinar cell'], 'Ductal': ['pancreatic ductal cell'],
    'Stellate': ['pancreatic stellate cell', 'stellate cell'], 'Endothelial': ['endothelial cell'],
    'Macrophage': ['macrophage'], 'Mast': ['mast cell']}
BARON = {'alpha': 'Alpha', 'beta': 'Beta', 'delta': 'Delta', 'gamma': 'Gamma', 'acinar': 'Acinar', 'ductal': 'Ductal',
         'activated_stellate': 'Stellate', 'quiescent_stellate': 'Stellate', 'endothelial': 'Endothelial',
         'macrophage': 'Macrophage', 'mast': 'Mast'}
SEGER = {'alpha cell': 'Alpha', 'beta cell': 'Beta', 'delta cell': 'Delta', 'gamma cell': 'Gamma', 'acinar cell': 'Acinar',
         'ductal cell': 'Ductal', 'PSC cell': 'Stellate', 'endothelial cell': 'Endothelial', 'mast cell': 'Mast'}
LAWLOR = {'Alpha': 'Alpha', 'Beta': 'Beta', 'Delta': 'Delta', 'Gamma/PP': 'Gamma', 'Acinar': 'Acinar', 'Ductal': 'Ductal',
          'Stellate': 'Stellate'}


def unique_cols(x, genes):
    names = pd.Index(sorted(set(genes)))
    conv = sparse.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), names.get_indexer(genes))),
                             shape=(len(genes), len(names)))
    return (sparse.csr_matrix(x) @ conv).tocsr(), names


def baron():
    xs, obs, genes = [], [], None
    for i in range(1, 5):
        f = next((RAW / 'baron').glob(f'*_human{i}_umifm_counts.csv.gz'))
        df = pd.read_csv(f, index_col=0)
        genes = list(df.columns[2:])
        xs.append(sparse.csr_matrix(df.iloc[:, 2:].to_numpy(np.float32)))
        obs.append(pd.DataFrame({'cell_id': df.index, 'donor': f'baron_{i}', 'original': df.assigned_cluster.values}))
    x, g = unique_cols(sparse.vstack(xs), genes)
    o = pd.concat(obs, ignore_index=True); o['label'] = o.original.map(BARON)
    return x, g, o


def segerstolpe():
    f = RAW / 'segerstolpe_rpkms_counts.txt'
    with open(f) as fh:
        samples = fh.readline().rstrip('\n').split('\t')[1:]
    n = len(samples)
    df = pd.read_csv(f, sep='\t', skiprows=1, header=None)
    genes = df.iloc[:, 0].astype(str).tolist()
    counts = df.iloc[:, 2 + n:2 + 2 * n].to_numpy(np.float32).T
    assert counts.shape == (n, len(genes))
    sd = pd.read_csv(RAW / 'E-MTAB-5061.sdrf.txt', sep='\t').drop_duplicates('Source Name').set_index('Source Name')
    sd = sd.loc[samples]
    o = pd.DataFrame({'cell_id': samples, 'donor': sd['Characteristics [individual]'].values,
                      'original': sd['Characteristics [inferred cell type]'].values,
                      'disease': sd['Characteristics [disease]'].values,
                      'quality': sd['Characteristics [single cell quality]'].values})
    keep = (o.disease.str.lower() == 'normal') & (o.quality == 'OK')
    x, g = unique_cols(np.rint(counts[keep.values]), genes)
    o = o[keep].reset_index(drop=True); o['label'] = o.original.map(SEGER)
    return x, g, o


def lawlor():
    df = pd.read_csv(RAW / 'GSE86469_counts.csv.gz', index_col=0)
    ids = pd.read_csv(PKG / 'provenance/ensemble_ID_transfer_new.csv').dropna(subset=['SYMBOL'])
    sym = ids.drop_duplicates('ENSEMBL_ID').set_index('ENSEMBL_ID').SYMBOL
    keep_rows = df.index.isin(sym.index)
    df = df[keep_rows]
    genes = sym.loc[df.index].tolist()
    meta = {}
    with gzip.open(RAW / 'GSE86469_series_matrix.txt.gz', 'rt') as fh:
        for line in fh:
            if line.startswith('!Sample_title'):
                meta['title'] = [s.strip('"') for s in line.rstrip('\n').split('\t')[1:]]
            elif line.startswith('!Sample_characteristics_ch1'):
                vals = [s.strip('"') for s in line.rstrip('\n').split('\t')[1:]]
                key = vals[0].split(':')[0]
                meta[key] = [v.split(': ', 1)[1] if ': ' in v else v for v in vals]
    m = pd.DataFrame(meta).set_index('title').loc[df.columns]
    o = pd.DataFrame({'cell_id': df.columns, 'donor': m['islet unos id'].values, 'original': m['cell type'].values,
                      'disease': m['disease'].values})
    keep = o.disease.eq('Non-Diabetic').values
    x, g = unique_cols(np.rint(df.to_numpy(np.float32).T[keep]), genes)
    o = o[keep].reset_index(drop=True); o['label'] = o.original.map(LAWLOR)
    return x, g, o


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'draws').mkdir(exist_ok=True)
    sets = {'Baron': baron(), 'Segerstolpe': segerstolpe(), 'Lawlor': lawlor()}
    common = set.intersection(*(set(g[np.asarray((x > 0).sum(0)).ravel() > 0]) for x, g, _ in sets.values()))
    ids = pd.read_csv(PKG / 'provenance/ensemble_ID_transfer_new.csv').dropna(subset=['SYMBOL', 'NCBI_Gene_ID'])
    ids['NCBI_Gene_ID'] = ids.NCBI_Gene_ID.astype(int)
    mk = pd.read_csv(PKG / 'provenance/marker_location.csv').merge(ids, left_on='id', right_on='NCBI_Gene_ID')
    prior = {c: sorted(set(mk.loc[mk['cell type'].isin(t), 'SYMBOL']) & common) for c, t in MARKER_TYPES.items()}
    print({c: len(v) for c, v in prior.items()})
    assert all(len(v) >= 8 for v in prior.values())
    panel = pd.Index(sorted(set().union(*prior.values())))
    pd.DataFrame({'SYMBOL': panel}).to_csv(OUT / 'panel.csv', index=False)
    (OUT / 'prior.json').write_text(json.dumps(prior, indent=1))
    (OUT / 'classes.json').write_text(json.dumps(CLASSES))
    qc = {}
    for name, (x, g, o) in sets.items():
        lib = np.asarray(x.sum(1)).ravel().astype(np.float64)
        mapped = o.label.notna().values & (lib > 0)
        ix = g.get_indexer(panel)
        cols = np.where(ix >= 0, ix, 0)
        c = x[mapped][:, cols].tocsc()
        c[:, np.flatnonzero(ix < 0)] = 0
        c = sparse.csr_matrix(c); c.eliminate_zeros()
        y = np.array([CLASSES.index(l) for l in o.label[mapped]], dtype=np.int64)
        dn, d = np.unique(o.donor[mapped].astype(str).values, return_inverse=True)
        L = lib[mapped]
        np.savez_compressed(OUT / f'{name}.npz', data=c.data, indices=c.indices, indptr=c.indptr, shape=c.shape,
                            library=L, y=y, donor=d, donors=dn)
        rng = np.random.default_rng(424242 + len(name))
        for den in (2, 4, 8):
            k = c.copy().astype(np.int64); k.data = rng.binomial(k.data.astype(np.int64), 1 / den); k.eliminate_zeros()
            tail = np.maximum(L - np.asarray(c.sum(1)).ravel(), 0).astype(np.int64)
            lt = np.maximum(np.asarray(k.sum(1)).ravel() + rng.binomial(tail, 1 / den), 1).astype(np.float64)
            k = k.astype(np.float32)
            np.savez_compressed(OUT / 'draws' / f'{name}-{den}.npz', data=k.data, indices=k.indices, indptr=k.indptr,
                                shape=k.shape, library=lt)
        qc[name] = dict(cells=int(mapped.sum()), eligible=len(o), donors=len(dn), median_library=float(np.median(L)),
                        matched_panel=int((ix >= 0).sum()), labels={CLASSES[i]: int(n) for i, n in enumerate(np.bincount(y, minlength=len(CLASSES)))},
                        excluded=o.original[~mapped].value_counts().to_dict())
        print(name, qc[name], flush=True)
    (OUT / 'qc.json').write_text(json.dumps(qc, indent=1, default=str))


if __name__ == '__main__':
    main()
