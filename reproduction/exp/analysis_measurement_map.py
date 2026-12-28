"""Measurement parameters of the liver, Andrews and PBMC queries (Fig. 3B, Table S2): estimation step of ReAcq-Match with the
pseudo-labels of the ReAcq-Rand MLP (seed 17), compared with the ReAcq-Rand range:
  depth      library size ratio = median query library / median reference library   (range: 1/8 to 1)
  capture_sd SD of the estimated log gene capture over the genes expressed in the reference   (range: SD 0.5)
  ambient    estimated excess ambient RNA level, fraction of the library   (maximum of the range: 0.1 x reference panel share)
Runs on CPU. Output: results/analysis_measurement_map.json"""
import json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm

VEC = dict(model='mlp', arm='D', batch=160, lr=0.001, wd=0.01, gene_mask=0.25, pretrain='none', steps=600)
SETS = [
    ('liver', None, ['Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child', 'AndrewsCell', 'AndrewsNucleus']),
    ('pbmc', 'pbmc', ['DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2']),
]


def one(task, groups, out):
    cfg = {**rm.DEFAULT, **VEC}
    src = rm.load_group(rm.SOURCE); tree = rm.get_tree()
    model = rm.fit_one(cfg, tree, src, np.arange(len(src['y'])), 17)
    cpr = rm.CTX['k'] / rm.CTX['L'][:, None]
    expressed = (cpr.mean(0) * 1e4 > 1.0).cpu().numpy()
    share = float((rm.CTX['k'].sum(1) / rm.CTX['L']).median())
    out.setdefault('_prior', {})[task] = dict(depth_min=1 / 8, capture_sd=cfg['capture'], ambient_max=cfg['ambient'] * share,
                                               reference_panel_share=share, reference_median_library=float(np.median(src['library'])))
    for g in groups:
        e = rm.load_group(g)
        for view, (c, l) in {'obs': (e['counts'], e['library']), '8': rm.load_draw(g, 8)}.items():
            info = rm.identify(model, c, l, cfg)
            mu = info['eta_mu'].cpu().numpy()[expressed]
            out.setdefault(task, {}).setdefault(g, {})[view] = dict(
                depth=float(np.median(l) / np.median(src['library'])), capture_sd=float(mu.std()),
                ambient=float(info['rho']), **info['_diag'])
            print(task, g, view, out[task][g][view], flush=True)


def main():
    torch.set_num_threads(16)
    out = {}
    for task, tissue, groups in SETS:
        if tissue:
            rm.set_tissue(tissue)
        one(task, groups, out)
    (rm.ROOT / 'results').mkdir(exist_ok=True)
    (rm.ROOT / 'results' / 'analysis_measurement_map.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
