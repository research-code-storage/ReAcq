"""Table 1 (datasets) computed from the expression caches (needs data/; CPU, seconds).
For every dataset: number of scored cells (cells of types that occur in the training data of the model that is tested on
it), number of donors (PBMC: experiments) among them, median library size over them (molecules; reads for Smart-seq2 and
SMARTer data) and, for the lung, the size of the capped training set of each held-out study (at most 800 cells per study
and type, donors of the held-out study removed).
Output: results/datasets.json"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
LIVER_Q = ['Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child', 'AndrewsCell', 'AndrewsNucleus']
PANCREAS = ['Baron', 'Segerstolpe', 'Lawlor']
PBMC_Q = ['DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2']
LUNG_TEST = ['Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020']


def load(path):
    z = np.load(path, allow_pickle=True)
    return dict(y=z['y'], donor=z['donor'], donors=z['donors'], library=z['library'].astype(np.float64))


def stats(z, keep=None):
    keep = np.ones(len(z['y']), bool) if keep is None else keep
    return dict(cells=int(keep.sum()), all_cells=len(keep), donors=int(len(np.unique(z['donor'][keep]))),
                median_library=float(np.median(z['library'][keep])))


def main():
    out = {}
    ref = load(DATA / 'MacParland.npz')
    out['MacParland'] = stats(ref)
    for g in LIVER_Q:
        out[g] = stats(load(DATA / f'{g}.npz'))
    sets = {d: load(DATA / 'pancreas' / f'{d}.npz') for d in PANCREAS}
    for d in PANCREAS:   # leave one dataset out: types absent from the other two datasets are not scored
        trained = np.unique(np.concatenate([sets[e]['y'] for e in PANCREAS if e != d]))
        out[d] = stats(sets[d], np.isin(sets[d]['y'], trained))
    out['Ref10x'] = stats(load(DATA / 'pbmc' / 'Ref10x.npz'))
    for g in PBMC_Q:
        out[g] = stats(load(DATA / 'pbmc' / f'{g}.npz'))
    allstudies = list(json.loads((DATA / 'lung' / 'qc.json').read_text()))
    lung = {s: load(DATA / 'lung' / f'{s}.npz') for s in allstudies}
    for t in LUNG_TEST:   # as rmap.holdout_split: other ten studies, donors of the held-out study removed, <= 800 per study x type
        banned = set(lung[t]['donors'].tolist()); n_train = 0; classes = set()
        for s in allstudies:
            if s == t:
                continue
            e = lung[s]; ok = ~np.isin(e['donors'][e['donor']], list(banned))
            for c in np.unique(e['y'][ok]):
                n_train += min(800, int((ok & (e['y'] == c)).sum())); classes.add(int(c))
        out[t] = stats(lung[t], np.isin(lung[t]['y'], sorted(classes))) | dict(training_cells=n_train)
    (ROOT / 'results' / 'datasets.json').write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v)


if __name__ == '__main__':
    main()
