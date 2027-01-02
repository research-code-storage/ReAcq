"""Schematic figures (no data). Fig. 1: workflow of the study; Fig. 2: the ReAcq framework (ReAcq-Rand and ReAcq-Match around AcqSim).
The matrices, curves and boxes inside the schematics are icons, not results.
Output: <out>/fig1.pdf, <out>/fig2.pdf (+ .png previews).
Usage: python exp/paper_fig1.py [out_dir]   (default verify_out/figures; matplotlib 3.10 or later)"""
import logging, sys
from pathlib import Path as FsPath
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path

ROOT = FsPath(__file__).resolve().parents[1]
OUT = FsPath(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'verify_out' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # silent fallback when Arial is not installed
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'mathtext.fontset': 'stix'})
INK, FRAME = '#111111', '#22335c'
# one hue per kind of cells in both schematics: reference = blue, query = teal, re-acquired by AcqSim = orange
BLUE = ['#dbe6f6', '#a9c1ea', '#6f97db', '#3f6fc6', '#27488c']
TEAL = ['#def2ee', '#aedfd6', '#74c4b7', '#3fa293', '#1f6f64']
WARM = ['#fdeee2', '#fbd9bf', '#f7bd93', '#f09a62', '#dd7436']
SIM = '#fbd3b4'                                                          # fill of the AcqSim block
TYPES = ['#e4572e', '#76b947', '#f3c13a', '#4c86c6', '#9a6bc0']          # cell types


def new(w, h):
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title, text=None, fs=9, fc='white', small=7.6, dy=4.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.8', fc=fc, ec=INK, lw=1.0))
    lines = text or []
    y0 = y + h / 2 + len(lines) * dy / 2
    ax.text(x + w / 2, y0, title, ha='center', va='center', fontsize=fs, fontweight='bold', linespacing=1.15)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, y0 - (i + 1) * dy, s, ha='center', va='center', fontsize=small)


def arrow(ax, *pts, lw=1.1, ms=9, ls='-', color=INK):
    """Line through the points with an arrow head at the last one."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle='projecting')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=ms, lw=lw, ls=ls, color=color, shrinkA=0, shrinkB=0))


def grid(ax, x, y, nr, nc, c, pal, seed, stack=0):
    """Expression-matrix icon; stack > 0 draws offset copies behind it."""
    rng = np.random.default_rng(seed)
    for s in range(stack, -1, -1):
        for i in range(nr):
            for j in range(nc):
                ax.add_patch(Rectangle((x + j * c + s * 1.3, y + i * c + s * 1.3), c, c, fc=pal[rng.integers(len(pal))], ec='#24324f', lw=0.5))


def strip(ax, x, y, c, cols):
    for j, k in enumerate(cols):
        ax.add_patch(Rectangle((x + j * c, y), c, c, fc=k, ec='#24324f', lw=0.6))


def blob(ax, pts, x, y, s, fc, ec, lw=0.8, z=3, closed=True):
    """Smooth shape through points given in a unit square (Catmull-Rom spline drawn as Bezier curves)."""
    p = np.array(pts, float) * s + (x, y); n = len(p)
    g = (lambda i: p[i % n]) if closed else (lambda i: p[min(max(i, 0), n - 1)])
    v, c = [p[0]], [Path.MOVETO]
    for i in range(n if closed else n - 1):
        a, b, d, e = g(i - 1), g(i), g(i + 1), g(i + 2)
        v += [b + (d - a) / 6, d - (e - b) / 6, d]; c += [Path.CURVE4] * 3
    ax.add_patch(PathPatch(Path(v, c), fc=fc if closed else 'none', ec=ec, lw=lw, zorder=z, joinstyle='round', capstyle='round'))


def liver(ax, x, y, s):
    blob(ax, [(.03, .48), (.07, .76), (.26, .92), (.50, .87), (.76, .82), (.98, .74), (.93, .60), (.74, .50), (.56, .38), (.40, .17), (.22, .06),
              (.08, .20)], x, y, s, '#b9574d', '#74302a')
    ax.add_patch(Ellipse((x + .47 * s, y + .27 * s), .10 * s, .20 * s, angle=-25, fc='#7fae5a', ec='#4d7033', lw=0.7, zorder=2))
    blob(ax, [(.60, .85), (.58, .65), (.54, .42)], x, y, s, None, '#74302a', lw=0.8, z=4, closed=False)
    blob(ax, [(.14, .60), (.19, .76), (.32, .83)], x, y, s, None, '#dd9a90', lw=1.6, z=4, closed=False)


def lungs(ax, x, y, s):
    for q in (((.50, 1.0), (.50, .72)), ((.50, .74), (.36, .58)), ((.50, .74), (.64, .58))):
        for w, k in ((3.6, '#8b6b55'), (2.2, '#e3c7ad')):
            ax.plot([x + a * s for a, _ in q], [y + b * s for _, b in q], color=k, lw=w, zorder=2 if w > 3 else 2.5, solid_capstyle='round')
    lobe = [(.43, .66), (.36, .86), (.25, .82), (.12, .58), (.04, .28), (.06, .06), (.20, .10), (.36, .17), (.43, .32), (.40, .48)]
    for sg in (1, -1):
        m = lambda q: [(a if sg > 0 else 1 - a, b) for a, b in q]
        blob(ax, m(lobe), x, y, s, '#e79a94', '#9c4a48')
        blob(ax, m([(.09, .36), (.24, .40), (.37, .54)]), x, y, s, None, '#9c4a48', lw=0.6, z=4, closed=False)


def pancreas(ax, x, y, s):
    blob(ax, [(.03, .36), (.08, .56), (.22, .62), (.38, .57), (.56, .66), (.78, .80), (.96, .84), (.97, .71), (.80, .58), (.60, .46), (.43, .36),
              (.32, .15), (.15, .12)], x, y, s, '#f0c662', '#a87a22')
    for q in ([(.14, .30), (.22, .38), (.20, .48)], [(.34, .34), (.38, .44), (.34, .52)], [(.55, .47), (.58, .54), (.55, .61)],
              [(.75, .59), (.77, .67), (.74, .74)]):
        blob(ax, q, x, y, s, None, '#c99a3d', lw=0.7, z=4, closed=False)


def pbmc(ax, x, y, s):
    """Mononuclear blood cells: pale cytoplasm with one large round nucleus."""
    for a, b, r, c in ((.25, .68, .23, '#8d6bb5'), (.72, .76, .20, '#a585c9'), (.66, .27, .25, '#8d6bb5'), (.20, .21, .18, '#a585c9')):
        ax.add_patch(Circle((x + a * s, y + b * s), r * s, fc='#e6dcf2', ec='#6d5290', lw=0.7, zorder=3))
        ax.add_patch(Circle((x + (a - .02) * s, y + (b + .01) * s), .66 * r * s, fc=c, ec='#5b4380', lw=0.5, zorder=4))


def network(ax, x, y, w, h, cols):
    """Classifier icon: three layers of nodes joined by thin lines, centered on (x, y)."""
    L = [[(x + (k - 1) * w / 2, y + (i - (n - 1) / 2) * h / (n - 1) * f) for i in range(n)] for k, (n, f) in enumerate(((4, .78), (5, 1), (3, .52)))]
    for a, b in zip(L[:-1], L[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color='#8a8f9c', lw=0.45, zorder=1)
    for nodes, c in zip(L, cols):
        for p in nodes:
            ax.add_patch(Circle(p, 1.45, fc=c, ec=INK, lw=0.7, zorder=2))


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', pad_inches=0); fig.savefig(OUT / f'{name}.png', dpi=300, pad_inches=0)
    plt.close(fig); print('wrote', OUT / f'{name}.pdf')


# ====================================================================================== Fig. 1: workflow of the study
def fig1():
    W, H = 190, 136
    fig, ax = new(W, H)

    def frame(x, y, w, h, letter, title):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=FRAME, lw=1.1, ls=(0, (5, 3))))
        ax.text(x, y + h + 1.2, letter, fontsize=13, fontweight='bold', va='bottom')
        ax.text(x + w / 2, y + 4.2, title, fontsize=10.5, fontweight='bold', ha='center', va='center')

    def thumb(x, y, w, h):
        s = fig.add_axes([x / W, y / H, w / W, h / H]); s.set_xticks([]); s.set_yticks([])
        for sp in s.spines.values():
            sp.set_linewidth(0.7)
        return s

    # A: four tissues -> count matrices of a labeled reference and an unlabeled query
    frame(2, 71, 66, 58, 'A', 'Data preparation')
    liver(ax, 5, 104, 12); lungs(ax, 18.5, 104, 12); pancreas(ax, 5, 90, 12); pbmc(ax, 18.5, 91, 11.5)
    ax.add_patch(FancyArrowPatch((32, 103), (37.5, 103), arrowstyle='simple', mutation_scale=16, fc='#a9cbe8', ec='none'))
    grid(ax, 42, 95.5, 4, 5, 3.9, BLUE, 1)
    ax.text(51.8, 111.9, 'Cells', ha='center', va='bottom', fontsize=8.6, color=BLUE[4]); ax.text(40.6, 103.3, 'Genes', rotation=90, ha='right', va='center', fontsize=8.6, color=BLUE[4])
    box(ax, 36, 118, 27, 7.5, 'Unlabeled query', fs=8.4); box(ax, 34.5, 84.5, 28.5, 7.5, 'Labeled reference', fs=8.4)
    rng = np.random.default_rng(4)
    for (cx, cy), c, n, sd in zip(((42, 80.6), (49.5, 81.7), (56.5, 80.2)), TYPES, (45, 26, 34), (1.0, .75, .85)):
        q = rng.normal((cx, cy), (sd * 1.25, sd * .75), (n, 2)); ax.scatter(q[:, 0], q[:, 1], s=2.2, color=c, linewidths=0)
    ax.plot([63, 71.5, 71.5, 63], [121.7, 121.7, 88.2, 88.2], color=INK, lw=1.1); arrow(ax, (71.5, 112), (78.5, 112))
    # B: preprocessing
    frame(75, 71, 109, 58, 'B', 'Data preprocessing')
    for x, t in ((79, 'Marker gene panel'), (115, 'Downsampling'), (151, 'Normalization')):
        box(ax, x, 107, 29, 10, t, fs=8.6)
    arrow(ax, (108, 112), (114.6, 112)); arrow(ax, (144, 112), (150.6, 112))
    s = thumb(82.5, 85, 22, 16); s.barh(range(7), [1, 1.6, 2.1, 2.9, 3.8, 5.2, 7.2], color=BLUE[3], height=0.72); s.set_xlim(0, 7.8)
    for i, (lab, k) in enumerate((('observed', 5), ('1/4', 3), ('1/8', 2), ('1,000', 2))):
        grid(ax, 110.1 + i * 10.4, 90.5, 3, 3, 2.9, BLUE[:k], 10 + i); ax.text(114.45 + i * 10.4, 88.8, lab, ha='center', va='top', fontsize=8)
    s = thumb(154.5, 85, 22, 16); q = np.linspace(0, 6, 24); s.bar(q, q ** 2.2 * np.exp(-q * 1.7), width=0.24, color=BLUE[3]); s.set_ylim(0, .24)
    # C: ReAcq = AcqSim with ReAcq-Rand and ReAcq-Match around the classifier h
    frame(75, 3, 109, 58, 'C', 'ReAcq')
    arrow(ax, (184, 112), (187.6, 112), (187.6, 34), (180.6, 34))
    grid(ax, 163.5, 27, 3, 3, 4.2, BLUE + TEAL[1:4], 6, stack=3)
    box(ax, 128.5, 25.5, 25.5, 17, 'AcqSim', ['depth', 'gene capture', 'ambient RNA'], fs=9.8, fc=SIM, small=8.2, dy=3.7)
    box(ax, 93.5, 25.5, 25.5, 17, 'Classifier $h$', ['five model types'], fs=9.6, small=8.2)
    arrow(ax, (163, 34), (154.5, 34))
    arrow(ax, (141.2, 42.5), (141.2, 50), (106.2, 50), (106.2, 43)); arrow(ax, (141.2, 25.5), (141.2, 18), (106.2, 18), (106.2, 25))
    for y, t, k, dx in ((53.2, 'ReAcq-Rand', '1', 13.2), (14.8, 'ReAcq-Match', '2', 14.4)):            # order of the two phases
        ax.text(125.7, y, t, ha='center', va='center', fontsize=9.6, fontweight='bold')
        ax.add_patch(Circle((125.7 - dx, y), 2.0, fc=FRAME, ec='none')); ax.text(125.7 - dx, y - .12, k, ha='center', va='center', fontsize=8.2, fontweight='bold', color='white')
    strip(ax, 78, 32.3, 3.2, TYPES[:3]); ax.text(82.8, 30.9, 'cell types', ha='center', va='top', fontsize=8.2); arrow(ax, (93.5, 34), (88, 34))
    # D: evaluation
    frame(2, 3, 66, 58, 'D', 'Performance evaluation')
    ax.add_patch(FancyArrowPatch((75, 34), (68.6, 34), arrowstyle='simple', mutation_scale=16, fc='#a9cbe8', ec='none'))
    for y0, t in ((44.5, 'Four metrics\non six tasks'), (29, 'Cell type proportions\nper donor'), (13.5, 'Comparison with\nfive methods')):
        ax.text(33, y0 + 5.7, t, va='center', fontsize=8.8, fontweight='bold', linespacing=1.25)
    s = thumb(6.5, 44.5, 23, 11.5)
    for c, b, k in ((BLUE[4], 80, 2), (BLUE[3], 76, 5), (BLUE[2], 72, 7)):
        s.plot(range(4), b - k * np.arange(4), marker='o', ms=2.6, lw=1.1, color=c)
    s.margins(.08, .12)
    s = thumb(6.5, 29, 23, 11.5)
    for y, a, c in ((1, (2.5, 3.6, 4.6, 6.0, 8.0), BLUE[1]), (0, (1.2, 2.2, 2.9, 3.9, 5.6), BLUE[3])):
        s.plot([a[0], a[4]], [y, y], color=INK, lw=0.8, zorder=1); s.add_patch(Rectangle((a[1], y - .28), a[3] - a[1], .56, fc=c, ec=INK, lw=0.8)); s.plot([a[2]] * 2, [y - .28, y + .28], color=INK, lw=1)
    s.set_xlim(.4, 8.8); s.set_ylim(-.65, 1.65)
    s = thumb(6.5, 13.5, 23, 11.5); s.bar(range(6), [4.4, 4.1, 3.8, 4.5, 5.0, 6.2], width=.68, color=BLUE[1:3] * 2 + BLUE[2:4]); s.set_ylim(0, 7)
    save(fig, 'fig1')


# ====================================================================================== Fig. 2: ReAcq framework
def fig2():
    W, H = 190, 126
    fig, ax = new(W, H)
    FL, T, TH = 9.4, r'$\boldsymbol{\theta}$', r'$\hat{\boldsymbol{\theta}}$'
    YR, YM = 94, 30                                                       # center lines of ReAcq-Rand and ReAcq-Match
    ax.text(2, 118, 'ReAcq-Rand', fontsize=12, fontweight='bold', va='center'); ax.text(2, 52, 'ReAcq-Match', fontsize=12, fontweight='bold', va='center')
    # AcqSim, shared by ReAcq-Rand and ReAcq-Match
    ax.add_patch(Rectangle((71, 11), 27, 90, fc=SIM, ec=INK, lw=1.0)); ax.text(84.5, 65, 'AcqSim', ha='center', va='center', fontsize=13, fontweight='bold')
    for i, s in enumerate(('depth', 'gene capture', 'ambient RNA')):
        ax.text(84.5, 57.5 - i * 5, s, ha='center', va='center', fontsize=FL)
    # ReAcq-Rand: original and re-acquired reference cells train the classifier
    box(ax, 2, YR - 6.5, 24, 13, 'Labeled\nreference', fs=9.6); arrow(ax, (26, YR), (31.4, YR)); grid(ax, 32, YR - 7, 4, 4, 3.5, BLUE, 21)
    arrow(ax, (46, YR), (70.4, YR)); ax.text(60.5, YR - 1.4, 'random ' + T, ha='center', va='top', fontsize=FL + .6)
    arrow(ax, (50, YR), (50, 108), (112.4, 108)); grid(ax, 113, 101.5, 4, 4, 3.2, BLUE, 21); ax.text(119.4, 115.6, 'original', ha='center', va='bottom', fontsize=FL)
    arrow(ax, (98, 84), (112.4, 84)); grid(ax, 113, 77.6, 4, 4, 3.2, WARM, 22); ax.text(119.4, 91.6, 're-acquired', ha='center', va='bottom', fontsize=FL)
    network(ax, 148, 96, 19, 21, ('#f6c0bd', '#fbe3a4', '#bfe0bd')); ax.text(148, 81.4, 'Classifier $h$', ha='center', va='center', fontsize=10, fontweight='bold')
    arrow(ax, (126.6, 107), (136, 100.5)); arrow(ax, (126.6, 85), (136, 91.5))
    strip(ax, 167, 101.4, 3.3, BLUE[:5]); strip(ax, 167, 87.3, 3.3, WARM[:5]); arrow(ax, (159.6, 98), (166.4, 102.6)); arrow(ax, (159.6, 94), (166.4, 89.4))
    ax.plot([184, 187, 187, 184], [103, 103, 89, 89], color=INK, lw=1.1); arrow(ax, (187, 96), (189, 96), (189, 120), (148, 120), (148, 109))
    ax.text(170, 118.6, r'$\mathcal{L}_{\mathrm{Rand}}$', ha='center', va='top', fontsize=11.5)
    # ReAcq-Match: the original reference cells, the reference cells re-acquired under the parameters estimated from the query and
    # the query cells re-acquired under random parameters adapt a copy of the classifier
    box(ax, 2, YM - 6.5, 24, 13, 'Unlabeled\nquery', fs=9.6); arrow(ax, (26, YM), (31.4, YM)); grid(ax, 32, YM - 7, 4, 4, 3.5, TEAL, 23)
    ax.plot([46, 50], [YM, YM], color=INK, lw=1.1); arrow(ax, (50, YM), (50, 40), (70.4, 40)); arrow(ax, (50, YM), (50, 18), (70.4, 18))
    ax.text(60.8, 41.5, 'estimated ' + TH, ha='center', va='bottom', fontsize=FL + .6)
    ax.text(60.8, 19.4, 'query cells', ha='center', va='bottom', fontsize=FL); ax.text(60.5, 16.6, 'random ' + T, ha='center', va='top', fontsize=FL + .6)
    XB, R = 105, 1.5                                                      # branch of the original view; it passes over the arrow at y = 84
    ax.add_patch(Circle((XB, 108), .75, fc=INK, ec='none')); ax.plot([XB, XB], [108, 84 + R], color=INK, lw=1.1)
    a = np.linspace(np.pi / 2, -np.pi / 2, 30); ax.plot(XB + R * np.cos(a), 84 + R * np.sin(a), color=INK, lw=1.1)
    arrow(ax, (XB, 84 - R), (XB, 62.4), (112.4, 62.4)); grid(ax, 113, 56, 4, 4, 3.2, BLUE, 21); ax.text(119.4, 69.9, 'original', ha='center', va='bottom', fontsize=FL)
    arrow(ax, (98, 40), (112.4, 40)); grid(ax, 113, 32.6, 4, 4, 3.2, WARM, 24, stack=2); ax.text(120.6, 48.6, 'reference under ' + TH, ha='center', va='bottom', fontsize=FL)
    arrow(ax, (98, 18), (112.4, 18)); grid(ax, 113, 11.6, 4, 4, 3.2, TEAL[:3], 25); ax.text(119.4, 10, 'query with pseudo-labels', ha='center', va='top', fontsize=FL)
    network(ax, 148, 34, 19, 21, ('white', 'white', 'white')); ax.text(148, 19.6, 'Copy of $h$', ha='center', va='center', fontsize=10, fontweight='bold')
    arrow(ax, (126.6, 62.4), (138.5, 62.4), (138.5, 44.6)); arrow(ax, (129.6, 38.5), (136, 36.5)); arrow(ax, (126.6, 20), (136, 28.5))
    strip(ax, 167, 32.2, 3.3, [TYPES[0], TYPES[1], TYPES[2], TYPES[1], TYPES[3]]); ax.text(175.2, 37, 'cell types', ha='center', va='bottom', fontsize=FL); arrow(ax, (159.6, 34), (166.4, 34))
    arrow(ax, (183.5, 34), (189, 34), (189, 4), (148, 4), (148, 16.6)); ax.text(170, 5.2, r'$\mathcal{L}_{\mathrm{Match}}$', ha='center', va='bottom', fontsize=11.5)
    arrow(ax, (148, 78), (148, 47), ls=(0, (3, 2))); ax.text(149.6, 62.5, 'initialize', ha='left', va='center', fontsize=FL)
    save(fig, 'fig2')

if __name__ == '__main__':
    fig1(); fig2()
