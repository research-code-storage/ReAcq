"""Case study of the Andrews liver nuclei (paper Section 3.5, Fig. 6A-C): two-dimensional UMAP embedding of the nuclei
and the labels that the MLP assigns to them at one-eighth depth with standard training and with ReAcq.
Embedding: the observed-depth features log(1 + 10^4 k_g / L) of the 1,970 panel genes, 30 principal components,
UMAP (umap-learn; 30 neighbors, min_dist 0.3, random_state 0). The embedding only places the nuclei on the page; the
labels are read from the per-cell predictions (runs/R_mlp_plain_and, runs/R_mlp_m12_and; seed 17, the model whose
measurement estimates are reported in Fig. 3B), one-eighth depth.
Needs the expression caches (ReAcq_data.zip) and umap-learn. Output: results/analysis_nuclei_case.json"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm

ROOT = Path(__file__).resolve().parents[1]
SEED = 17


def main():
    e = rm.load_group('AndrewsNucleus')
    k = e['counts']; L = e['library']
    x = k.multiply(1e4 / L[:, None]).tocsr(); x.data = np.log1p(x.data)
    pcs = PCA(30, random_state=0).fit_transform(x.toarray())
    emb = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(pcs)
    out = dict(classes=list(rm.NAMES), y=e['y'].astype(int).tolist(), seed=SEED,
               umap=np.round(emb, 3).tolist())
    for key, run in (('standard', 'R_mlp_plain_and'), ('reacq', 'R_mlp_m12_and')):
        z = np.load(ROOT / 'runs' / run / 'preds' / f'AndrewsNucleus-{SEED}.npz')
        assert np.array_equal(z['y'], e['y'])                  # same cells in the same order
        out[f'pred_{key}_1_8'] = z['pred'][:, 2].astype(int).tolist()
        print(key, 'accuracy at 1/8', round(float((z['pred'][:, 2] == e['y']).mean()), 4), flush=True)
    (ROOT / 'results' / 'analysis_nuclei_case.json').write_text(json.dumps(out))


if __name__ == '__main__':
    main()
