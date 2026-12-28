"""Check of scNym (Kimmel & Kelley 2021; scnym 0.3.2 in env_scnym, exp/setup_scnym_env.sh) on the two hepatocyte-rich liver
queries (pediatric cohort, Andrews nuclei; seed 17), at observed and one-eighth depth, with two configurations of the package
(input: log1p CPM of the panel):
    no_new_identity         MixMatch + domain adversary on the unlabeled query (used for the benchmark; the package's
                            recommendation when the query holds no new cell types)
    new_identity_discovery  the package default (pseudo-labels with confidence >= 0.9 only)
Used for Supplementary Section S2.
    env_scnym/bin/python exp/check_scnym.py        (output: results/scnym_check.json)"""
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm
import baseline_scnym as bl

VIEWS = {'obs': None, '1/8': 8}
CONFIGS = ('no_new_identity', 'new_identity_discovery')


def macro_f1(y, p):
    return float(np.mean([2 * ((y == c) & (p == c)).sum() / max(1, 2 * ((y == c) & (p == c)).sum()
                          + ((y != c) & (p == c)).sum() + ((y == c) & (p != c)).sum()) for c in np.unique(y)]))


def stored(run, g, view):
    """Macro F1 of a stored run on group g, seed 17."""
    z = np.load(rm.RUNS / run / 'preds' / f'{g}-17.npz')
    return dict(macro_f1=100 * macro_f1(z['y'], z['pred'][:, {'obs': 0, '1/8': 2}[view]]))


def main():
    src = rm.load_group(rm.SOURCE)
    genes = [l.strip() for l in (rm.ROOT / 'pkg/data/MacParland/panel.csv').read_text().split()[1:]]
    out = {'scnym': {}, 'reference_runs': {}}
    for g, reacq in (('Child', 'V_mlp_m12_c'), ('AndrewsNucleus', 'R_mlp_m12_and')):      # query, ReAcq run of the MLP
        e = rm.load_group(g); y = e['y']
        for view, den in VIEWS.items():
            c, lib = (e['counts'], e['library']) if den is None else rm.load_draw(g, den)
            out['reference_runs'][f'{g}/{view}'] = dict(reacq_mlp=stored(reacq, g, view))
            for cfg in CONFIGS:
                p = bl.scnym_one(src['counts'], src['library'], src['y'], c, lib, genes, 17, config=cfg)
                r = dict(macro_f1=100 * macro_f1(y, p))
                out['scnym'][f'{g}/{view}/{cfg}'] = r
                print(g, view, cfg, round(r['macro_f1'], 1), flush=True)
                json.dump(out, open(rm.ROOT / 'results' / 'scnym_check.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
