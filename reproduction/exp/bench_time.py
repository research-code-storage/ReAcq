"""Compute cost of the method (paper table): wall-clock seconds and peak GPU memory, one seed, run alone on the GPU.
For each model type: training with standard training and with ReAcq-Rand on the liver reference (8,444 cells), and ReAcq-Match
(estimation, adaptation and prediction) for a query of 10,000 cells and of 50,000 cells (Watson).
Before timing, one untimed MLP run of every stage initializes CUDA and the libraries; every stage is then timed REPS times and
the median is reported (the first call of a session otherwise includes CUDA initialization). Peak memory: maximum over repeats.
Output: results/bench_time.json"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm

REPS = 3

VEC = dict(batch=160, lr=0.001, wd=0.01, gene_mask=0.25, pretrain='none', steps=600)
ARCH = {'mlp': dict(model='mlp', **VEC), 'linear': dict(model='linear', **VEC), 'gst': dict(model='gst', pretrain='none'),
        'vit': dict(model='image'), 'cnn': dict(model='cnn', pretrain='none')}


def timed(f):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    r = f(); torch.cuda.synchronize()
    return r, round(time.time() - t, 1), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def main():
    src = rm.load_group(rm.SOURCE); tree = rm.get_tree(); rows = np.arange(len(src['y']))
    w = rm.load_group('Watson'); rng = np.random.default_rng(0)
    q10 = np.sort(rng.choice(w['counts'].shape[0], 10000, replace=False))
    q50 = np.sort(rng.choice(w['counts'].shape[0], 50000, replace=False))
    # untimed warm-up: CUDA context, cuBLAS and allocator initialization would otherwise fall on the first timed stage
    wcfg = {**rm.DEFAULT, **ARCH['mlp'], 'arm': 'D'}
    wm = rm.fit_one(wcfg, tree, src, rows, 17)
    rm.adapted_predict(wm, w['counts'][q10], w['library'][q10], {**wcfg, 'calibrate': True}, 17)
    torch.cuda.synchronize()

    def rep(f):
        runs = [timed(f) for _ in range(REPS)]
        return runs[-1][0], dict(seconds=round(float(np.median([r[1] for r in runs])), 1),
                                 gpu_gb=max(r[2] for r in runs), all_seconds=[r[1] for r in runs])

    out = {}
    for a, spec in ARCH.items():
        res = {}
        for arm in ('fixed', 'D'):
            cfg = {**rm.DEFAULT, **spec, 'arm': arm}
            model, res[f'train_{arm}'] = rep(lambda: rm.fit_one(cfg, tree, src, rows, 17))
        c2 = {**cfg, 'calibrate': True}                      # cfg and model: ReAcq-Rand
        for name, ix in (('module2_10k', q10), ('module2_50k', q50)):
            _, res[name] = rep(lambda: rm.adapted_predict(model, w['counts'][ix], w['library'][ix], c2, 17))
        out[a] = res
        print(a, json.dumps(res), flush=True)
    (rm.ROOT / 'results').mkdir(exist_ok=True)
    (rm.ROOT / 'results' / 'bench_time.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), repeats=REPS, warmup=True, runs=out), indent=1))


if __name__ == '__main__':
    main()
