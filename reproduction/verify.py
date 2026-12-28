"""verify.py -- recompute every number of the paper from the per-cell predictions and compare with the shipped results.

Usage (from the package root):  python verify.py [--figures]
Needs Python 3.10 or later with numpy, scipy and matplotlib (3.10 or later for --figures), and only the predictions in runs/ (no expression data, no GPU).
Runtime: a few minutes on a laptop CPU.

Steps (each runs the same script that produced the shipped file, in a temporary copy of the package):
  1. exp/analysis_paper_extra.py  -> cell type proportions per lung donor (Fig. 5B, Table S10), confusion matrices of the liver nuclei
                                     (Fig. 6D-E) and composition of the Seibold 2020 cells (Section S7)
  2. exp/paper_data.py            -> results/paper_numbers.json (every table and figure value, four metrics)
  3. exp/paper_text_numbers.py    -> results/text_numbers.json (every number quoted in the text)
  4. exp/paper_tables.py          -> LaTeX tables (Tables 1-5, S1-S14), compared character by character
  5. exp/paper_fig1.py, exp/paper_figures.py -> Figs. 1-7 (only with --figures; written to
                                     verify_out/figures for inspection)
Inputs that need expression data or a GPU (results/datasets.json, analysis_measurement_map.json, analysis_linear.json,
analysis_semisynthetic.json, bench_time.json, scnym_check.json, analysis_capture_genes.json, analysis_nuclei_case.json,
analysis_bootstrap.json -- CPU, a few minutes: python exp/analysis_bootstrap.py) are taken as shipped; README.md explains how
to regenerate them. All values are kept unrounded in the JSON files, so the comparison uses a tolerance of 1e-6 (only floating-point summation order can differ between machines)."""
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path

PKG = Path(__file__).resolve().parent
TOL = 1e-6   # unrounded values; recomputation is deterministic up to floating-point summation order


def compare(a, b, path='', stats=None):
    stats = stats if stats is not None else {'n': 0, 'bad': []}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                stats['bad'].append(f'{path}/{k}: missing on one side')
            else:
                compare(a[k], b[k], f'{path}/{k}', stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            stats['bad'].append(f'{path}: length {len(a)} vs {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{path}[{i}]', stats)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        stats['n'] += 1
        if abs(a - b) > TOL * max(1.0, abs(b)):
            stats['bad'].append(f'{path}: {a} vs {b}')
    else:
        stats['n'] += 1
        if a != b:
            stats['bad'].append(f'{path}: {a!r} vs {b!r}')
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--figures', action='store_true', help='also redraw Figs. 1-7 into verify_out/figures')
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix='reacq_verify_'))
    shutil.copytree(PKG / 'exp', tmp / 'exp')
    try:                                   # predictions are read only; a link avoids copying them
        (tmp / 'runs').symlink_to(PKG / 'runs', target_is_directory=True)
    except OSError:                        # e.g. Windows without the privilege to create symbolic links
        shutil.copytree(PKG / 'runs', tmp / 'runs')
    (tmp / 'results').mkdir()
    for f in ('datasets.json', 'analysis_measurement_map.json', 'analysis_linear.json', 'analysis_semisynthetic.json',
              'bench_time.json', 'scnym_check.json', 'analysis_bootstrap.json', 'analysis_capture_genes.json',
              'analysis_nuclei_case.json'):
        shutil.copy(PKG / 'results' / f, tmp / 'results' / f)
    steps = [['exp/analysis_paper_extra.py'], ['exp/paper_data.py'], ['exp/paper_text_numbers.py'],
             ['exp/paper_tables.py', str(tmp / 'tables')]]
    if a.figures:
        steps += [[f'exp/{x}.py', str(PKG / 'verify_out' / 'figures')] for x in ('paper_fig1', 'paper_figures')]
    for s in steps:
        print('running', ' '.join(s), flush=True)
        subprocess.run([sys.executable, '-X', 'utf8'] + s, cwd=tmp, check=True, stdout=subprocess.DEVNULL)
    ok = True
    for f in ('analysis_paper_extra.json', 'paper_numbers.json', 'text_numbers.json'):
        st = compare(json.loads((tmp / 'results' / f).read_text()), json.loads((PKG / 'results' / f).read_text()))
        print(f'{f}: {st["n"]} values compared, {len(st["bad"])} differences')
        for b in st['bad'][:20]:
            print('   ', b)
        ok &= not st['bad']
    n_tab = 0
    for t in sorted((PKG / 'results' / 'tables').glob('*.tex')):
        new = (tmp / 'tables' / t.name).read_text(encoding='utf-8')
        same = new == t.read_text(encoding='utf-8')
        n_tab += 1
        if not same:
            print(f'table {t.name}: DIFFERS'); ok = False
    print(f'{n_tab} LaTeX tables compared')
    shutil.rmtree(tmp, ignore_errors=True)
    print('ALL VALUES REPRODUCED' if ok else 'DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
