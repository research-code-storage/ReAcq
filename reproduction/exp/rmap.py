"""ReAcq: the five classifiers, AcqSim, ReAcq-Rand and ReAcq-Match.

A run is defined by a JSON configuration (DEFAULT below plus overrides; runs/<run>/config.json). For every training seed the
classifier is trained on the reference of the task and labels each query at observed, one-quarter, one-eighth and 1,000-count
depth. The per-cell predictions are written to runs/<name>/preds/<query>-<seed>.npz.
"""
import argparse, copy, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'pkg'
DATA = ROOT / 'data'
RUNS = ROOT / 'runs'
sys.path.insert(0, str(PKG / 'code'))
import image_model as im  # noqa: E402  (marker hierarchy and its 64 x 64 raster)

D = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_float32_matmul_precision('high')
NAMES = json.loads((PKG / 'data/classes.json').read_text())
K = len(NAMES)
SOURCE = 'MacParland'
LIVER = ('Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child')
PANCREAS = ('Baron', 'Segerstolpe', 'Lawlor')
PBMC = ('DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2')
LUNG_TEST = ('Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020')
DEPTHS = (4, 8, 'a1000')      # draws besides the observed counts: one-quarter, one-eighth and 1,000-count depth
TISSUE = {'name': 'liver', 'data': DATA, 'ref': PKG / 'data/MacParland'}


def set_tissue(name):
    """Switch data directory, marker panel and class list."""
    global NAMES, K, SOURCE
    TISSUE.update(name=name, data=DATA / name, ref=DATA / name)
    NAMES = json.loads((DATA / name / 'classes.json').read_text()); K = len(NAMES)
    if name == 'pbmc':        # trained on 10x Chromium, tested on the other technologies
        SOURCE = 'Ref10x'
    if name == 'lung':        # leave one study out
        TISSUE.update(all=tuple(json.loads((DATA / 'lung/qc.json').read_text())), test=LUNG_TEST)


DEFAULT = dict(
    # classifier
    model='image',             # image (ViT on the marker image) | cnn (ResNet-18 on the marker image) | gst | mlp | linear
    width=192, blocks=2, heads=3,   # ViT
    gst_width=64,              # gene-set transformer
    pretrain='mae',            # masked autoencoding of the reference marker images before training (ViT) | none
    pre_steps=300, pre_lr=1e-3,
    # training
    arm='D',                   # fixed (standard training) | D (Eq. 2) | ce (Eq. 2 without the consistency term, Table S14)
    steps=1500, batch=96, lr=4.5e-4, wd=0.015, gene_mask=0.15,
    lam=0.5,                   # weight of the consistency term
    acq_mode='measure',        # second view: measure (AcqSim, ReAcq-Rand range) | genedrop (random gene dropout)
    retention=[1, 0.5, 0.25, 0.125],   # ReAcq-Rand range: relative depth p
    capture=0.5,               # ReAcq-Rand range: SD of log gene capture; also the prior of the gene capture estimate
    ambient=0.1,               # ReAcq-Rand range: maximum ambient RNA level relative to the mean panel share
    # query adaptation
    calibrate=False,           # ReAcq-Match
    selftrain=False,           # self-training baseline
    cal_steps=600, cal_lr=0.5, # adaptation steps; learning rate relative to training
    cal_conf=0.9,              # confidence of the query cells used by the estimates
    cal_min_cells=20, cal_clip=3.0, cal_rho_q=0.25,   # estimation step: cells per type, range of log gene capture, quantile
    cal_rho_scale=2.0,         # simulated ambient RNA level: uniform between 0 and this multiple of the estimate
    cal_parts='depth,capture,ambient',   # parameters taken from the query (Tables S12, S13: depth | depth,capture)
    cal_mix=0.0,               # 1: ReAcq-Rand range instead of the estimated parameters (Table S12)
    cal_mix_upsample=False,    # with cal_mix: keep the second term of Eq. 1 (u = 1)
    cal_query=1.0,             # weight of the query term
    cal_query_tau=0.9,         # confidence of the pseudo-labels
    cal_query_start=0.5,       # fraction of the adaptation steps before the query term starts
)


# ----------------------------------------------------------------------------- data
def load_group(name):
    z = np.load(TISSUE['data'] / f'{name}.npz', allow_pickle=True)
    c = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
    return dict(counts=c, library=z['library'].astype(np.float64), y=z['y'], donor=z['donor'], donors=z['donors'])


def load_draw(name, den):
    z = np.load(TISSUE['data'] / 'draws' / f'{name}-{den}.npz')   # den: 4, 8 or 'a1000'
    c = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
    return c, z['library'].astype(np.float64)


def dense(c, rows=None):
    m = c if rows is None else c[rows]
    return torch.as_tensor(m.toarray(), dtype=torch.float32, device=D)


def tens(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=D)


_TREES = {}


def get_tree():
    """Marker hierarchy of the current tissue (genes, marker leaves and their raster)."""
    if TISSUE['name'] not in _TREES:
        _TREES[TISSUE['name']] = im.MarkerTree(TISSUE['ref'])
    return _TREES[TISSUE['name']]


# ----------------------------------------------------------------------------- classifiers
class Block(nn.Module):
    def __init__(self, w, heads):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(w); self.n2 = nn.LayerNorm(w)
        self.qkv = nn.Linear(w, 3 * w); self.proj = nn.Linear(w, w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, self.h, w // self.h).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, w))
        return x + self.mlp(self.n2(x))


class MapNet(nn.Module):
    """Vision transformer over a 64x64 marker image read as 64 patches of 8x8 pixels."""

    def __init__(self, cfg, tree):
        super().__init__()
        w = cfg['width']
        raster = torch.as_tensor(tree.layout)                                       # pixel -> leaf
        self.register_buffer('pixels', raster.reshape(8, 8, 8, 8).permute(0, 2, 1, 3).reshape(64, 64))
        self.register_buffer('gene', torch.as_tensor(tree.gene))                    # leaf -> gene
        self.patch = nn.Linear(64, w)
        self.pos = nn.Parameter(torch.randn(1, 64, w) * .02)
        self.encoder = nn.Sequential(*[Block(w, cfg['heads']) for _ in range(cfg['blocks'])], nn.LayerNorm(w))
        self.mask = nn.Parameter(torch.zeros(1, 1, w))
        self.decoder = nn.Sequential(Block(w, cfg['heads']), nn.LayerNorm(w), nn.Linear(w, 64))
        self.head = nn.Linear(w * 64, K)

    def forward(self, leaf):
        return self.head(self.encoder(self.patch(leaf[:, self.pixels]) + self.pos).flatten(1))

    def reconstruct(self, leaf, gen):
        """Masked-autoencoder loss: half of the 64 patches are hidden and reconstructed."""
        patches = leaf[:, self.pixels]                                              # B x 64 x 64
        emb = self.patch(patches) + self.pos
        b = len(leaf)
        order = torch.rand(b, 64, device=leaf.device, generator=gen).argsort(1)
        vis, hid = order[:, :32], order[:, 32:]
        rows = torch.arange(b, device=leaf.device)[:, None]
        z = self.encoder(emb[rows, vis])
        full = self.mask.expand(b, 64, -1).clone()
        full[rows, vis] = z
        pred = self.decoder(full + self.pos)
        return F.mse_loss(pred[rows, hid], patches[rows, hid])


class CNNNet(nn.Module):
    """ResNet-18 (ImageNet initialization) reading the same marker image as the ViT."""

    def __init__(self, cfg, tree):
        super().__init__()
        import torchvision
        self.register_buffer('raster', torch.as_tensor(tree.layout))
        self.register_buffer('gene', torch.as_tensor(tree.gene))
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        w = m.conv1.weight.detach().sum(1, keepdim=True)
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            m.conv1.weight.copy_(w)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(512, K)
        self.body = m

    def forward(self, leaf):
        return self.body(leaf[:, self.raster][:, None])


class ImageModel(nn.Module):
    """Marker image: x = 4 h / max(h) with h = log(1 + 10^4 k / L), one image region per marker leaf."""

    def __init__(self, cfg, tree):
        super().__init__()
        self.net = {'image': MapNet, 'cnn': CNNNet}[cfg['model']](cfg, tree)

    def leaves(self, k, L, mask=None):
        h = torch.log1p(1e4 * k / L[:, None])
        x = 4 * h / h.amax(1, keepdim=True).clamp_min(1e-6)
        if mask is not None:
            x = x * mask
        return x[:, self.net.gene]

    def forward(self, k, L):
        return self.net(self.leaves(k, L))


class MLPModel(nn.Module):
    """Multilayer perceptron on the vector-normalized log features of the panel."""

    def __init__(self, cfg, tree):
        super().__init__()
        G = len(tree.genes)
        self.G = G
        self.encoder = nn.Sequential(nn.Linear(G, 128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Linear(128, 80), nn.LayerNorm(80), nn.GELU())
        self.head = nn.Linear(80, K)

    def feats(self, k, L):
        h = torch.log1p(1e4 * k / L[:, None])
        return F.normalize(h, dim=1) * math.sqrt(self.G)

    def from_h(self, x):
        return self.head(self.encoder(x))

    def forward(self, k, L):
        return self.from_h(self.feats(k, L))


class LinearModel(MLPModel):
    """Multinomial logistic regression on the same features."""

    def __init__(self, cfg, tree):
        nn.Module.__init__(self)
        self.G = len(tree.genes)
        self.lin = nn.Linear(self.G, K)

    def from_h(self, x):
        return self.lin(x)


class GSTModel(MLPModel):
    """Gene-set transformer (TOSICA-style): each Reactome gene set becomes a token through a masked gene embedding,
    followed by self-attention and a class token."""

    def __init__(self, cfg, tree):
        nn.Module.__init__(self)
        import gene_sets
        M = gene_sets.membership(tree.genes)
        self.G = len(tree.genes)
        d = cfg['gst_width']
        self.register_buffer('M', torch.as_tensor(M / np.sqrt(M.sum(0, keepdims=True)), dtype=torch.float32))
        self.V = nn.Parameter(torch.randn(self.G, d) * .02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, M.shape[1] + 1, d) * .02)
        self.blocks = nn.Sequential(Block(d, 4), Block(d, 4), nn.LayerNorm(d))
        self.head = nn.Linear(d, K)

    def from_h(self, x):
        t = torch.einsum('bgd,gs->bsd', x[:, :, None] * self.V[None], self.M)
        t = torch.cat((self.cls.expand(len(x), -1, -1), t), 1) + self.pos
        return self.head(self.blocks(t)[:, 0])


MODELS = {'image': ImageModel, 'cnn': ImageModel, 'mlp': MLPModel, 'linear': LinearModel, 'gst': GSTModel}


# ----------------------------------------------------------------------------- AcqSim (Eq. 1)
CAL = {}   # parameters estimated from the current query (ReAcq-Match)
CTX = {}   # reference cells of the most recently trained model


def draw_retention(L, cfg, ret, sim):
    """Relative depth p per cell: uniform over the ReAcq-Rand range or, for matched parameters, the library size of a random
    query cell divided by the library size of the reference cell (at most 1)."""
    if cfg['acq_mode'] == 'cal':
        j = torch.randint(len(CAL['Lq']), (len(L),), device=D, generator=sim)
        return (CAL['Lq'][j] / L).clamp(max=1.0)[:, None]
    return ret[torch.randint(len(ret), (len(L), 1), device=D, generator=sim)]


def acquire(k, L, p, cfg, sim):
    """Simulated re-acquisition of cells with counts k and library size L at relative depth p.
    acq_mode 'measure': ReAcq-Rand range (u = 0); 'cal': parameters estimated from the query (u = 1);
    'genedrop': random gene dropout (genes set to zero with probability 1 - p, library size unchanged)."""
    if cfg['acq_mode'] == 'cal':
        if 'capture' in cfg['cal_parts']:               # one gene capture vector per mini-batch, drawn from the posterior
            f = torch.exp(CAL['eta_mu'] + CAL['eta_sd'] * torch.randn(k.shape[1], device=D, generator=sim))[None, :]
        else:
            f = torch.ones(1, k.shape[1], device=D)
        q = p * f
        kk = torch.binomial(k, q.clamp(max=1).expand_as(k).contiguous(), generator=sim)
        kk = kk + torch.poisson(k * (q - 1).clamp(min=0), generator=sim)
        rest = (L - k.sum(1)).clamp_min(0)              # counts outside the panel
        Ll = (kk.sum(1) + torch.binomial(rest, p.flatten(), generator=sim)).clamp_min(1)
        if 'ambient' in cfg['cal_parts']:
            rho = torch.rand(len(k), 1, device=D, generator=sim) * (cfg['cal_rho_scale'] * CAL['rho'])
            add = torch.poisson(rho * Ll[:, None] * CAL['pi'][None, :], generator=sim)
            kk = kk + add; Ll = Ll + add.sum(1)
        return kk, Ll
    if cfg['acq_mode'] == 'genedrop':
        keep = (torch.rand(k.shape, device=D, generator=sim) < p).float()
        return k * keep, L
    z = torch.randn(1, k.shape[1], device=D, generator=sim) * cfg['capture']
    f = torch.exp(z - z.median())                       # one gene capture vector per mini-batch
    kk = torch.binomial(k, (p * f).clamp(0, 1).expand_as(k).contiguous(), generator=sim)
    if cfg.get('upsample'):                             # second term of Eq. 1 (Table S12)
        kk = kk + torch.poisson(k * (p * f - 1).clamp(min=0), generator=sim)
    rest = (L - k.sum(1)).clamp_min(0)
    Ll = (kk.sum(1) + torch.binomial(rest, p.flatten(), generator=sim)).clamp_min(1)
    prof = (k / L[:, None]).mean(0, keepdim=True)       # ambient RNA profile of the mini-batch, scaled by the panel share
    rho = torch.rand(len(k), 1, device=D, generator=sim) * cfg['ambient']
    add = torch.poisson(rho * Ll[:, None] * prof, generator=sim)
    return kk + add, Ll + add.sum(1)


# ----------------------------------------------------------------------------- training (ReAcq-Rand)
def schedule(opt, steps):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: .1 + .9 * (1 + math.cos(math.pi * min(t, steps) / steps)) / 2)


def centered_ms(t):
    """Consistency term: mean square of the class-centered logit difference."""
    return (t - t.mean(1, keepdim=True)).square().mean()


def pretrain(model, k_all, L_all, cfg, seed):
    if cfg['pretrain'] == 'none' or cfg['model'] != 'image':
        return
    torch.manual_seed(seed)
    gen = torch.Generator(device=D).manual_seed(seed + 100)
    net = model.net
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if not n.startswith('head')], lr=cfg['pre_lr'], weight_decay=0.015)
    steps = cfg['pre_steps']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=cfg['pre_lr'] * .1)
    for _ in range(steps):
        ix = torch.randint(k_all.shape[0], (cfg['batch'],), device=D, generator=gen)
        loss = net.reconstruct(model.leaves(k_all[ix], L_all[ix]), gen)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()


def vector_step(model, k, L, lab, mask, cfg, ret, sim):
    """Loss of one mini-batch for the MLP, logistic regression and the gene-set transformer (Eq. 2)."""
    xv = model.feats(k, L) * mask
    if cfg['arm'] == 'fixed':
        return F.cross_entropy(model.from_h(xv), lab)
    kl, Ll = acquire(k, L, draw_retention(L, cfg, ret, sim), cfg, sim)
    xu = model.feats(kl, Ll) * mask
    zv, zu = model.from_h(xv), model.from_h(xu)
    loss = .5 * (F.cross_entropy(zv, lab) + F.cross_entropy(zu, lab))
    return loss if cfg['arm'] == 'ce' else loss + cfg['lam'] * centered_ms(zv - zu)


def image_step(model, k, L, lab, mask, cfg, ret, sim):
    """Loss of one mini-batch for the ViT and the CNN (Eq. 2). Both views are passed through the network twice, as in the
    reported runs: the two passes give the same logits, so that the loss equals Eq. 2, but every pass updates the running
    BatchNorm statistics of the CNN."""
    net = model.net
    leaf_v = model.leaves(k, L, mask)
    if cfg['arm'] == 'fixed':
        return F.cross_entropy(net(leaf_v), lab)
    kl, Ll = acquire(k, L, draw_retention(L, cfg, ret, sim), cfg, sim)
    leaf_u = model.leaves(kl, Ll, mask)
    zu = net(leaf_u); zv = net(leaf_v); zv2 = net(leaf_v); zu2 = net(leaf_u)
    ce = .25 * sum(F.cross_entropy(z, lab) for z in (zv, zv2, zu, zu2))
    return ce if cfg['arm'] == 'ce' else ce + cfg['lam'] * .5 * (centered_ms(zv - zu) + centered_ms(zv2 - zu2))


def finetune(model, k_all, L_all, y_all, cfg, seed):
    """Training (ReAcq-Rand) and, with acq_mode 'cal', adaptation to one query (ReAcq-Match)."""
    gen = torch.Generator(device=D).manual_seed(seed + 300)
    sim = torch.Generator(device=D).manual_seed(seed + 73513)
    w = torch.bincount(y_all, minlength=K)[y_all].float().rsqrt()
    steps, bs = cfg['steps'], cfg['batch']
    batches = torch.multinomial(w, steps * bs, replacement=True, generator=gen).reshape(steps, bs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sched = schedule(opt, steps)
    ret = torch.tensor(cfg['retention'], device=D)
    step = image_step if cfg['model'] in ('image', 'cnn') else vector_step
    adapt = cfg['acq_mode'] == 'cal'
    qrng = np.random.default_rng(seed + 4242)
    mix = cfg['cal_mix'] if adapt else 0.0
    if mix > 0:                                         # ablation: ReAcq-Rand range instead of the estimated parameters
        mixg = torch.Generator().manual_seed(seed + 977)
        cfg_rand = dict(cfg, acq_mode='measure', upsample=cfg['cal_mix_upsample'])
        use_rand = (torch.rand(steps, generator=mixg) < mix).tolist()
    t0 = int(cfg['cal_query_start'] * steps) if adapt else 0
    model.train()
    for t, ix in enumerate(batches):
        k = k_all[ix]; L = L_all[ix]
        mask = (torch.rand(k.shape, device=D, generator=gen) > cfg['gene_mask']).float()
        loss = step(model, k, L, y_all[ix], mask, cfg_rand if mix > 0 and use_rand[t] else cfg, ret, sim)
        if adapt and cfg['cal_query'] > 0:
            if t == t0:                                 # pseudo-labels recomputed with the model adapted so far
                set_query_labels(model, cfg)
            if t >= t0:
                loss = loss + cfg['cal_query'] * query_loss(model, cfg, ret, sim, qrng)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3); opt.step(); sched.step()
    return model.eval()


# ----------------------------------------------------------------------------- estimation and adaptation (ReAcq-Match)
def envelope(m, pi, absent, n, cfg):
    """Ambient RNA level (Eq. 3): per cell type, a low quantile over the abundant genes that the type does not express of
    (mean share of the gene in the type) / (share of the gene in the pooled profile pi); median over cell types."""
    ab = pi >= torch.quantile(pi, 0.9)
    vals = []
    for c in range(K):
        S = absent[c] & ab
        if n[c] < cfg['cal_min_cells'] or S.sum() < 5:
            continue
        vals.append(torch.quantile(m[c, S] / pi[S], cfg['cal_rho_q']))
    return float(torch.stack(vals).median()) if vals else 0.0


@torch.no_grad()
def identify(model, counts, lib, cfg):
    """Estimation step of ReAcq-Match from the unlabeled query cells and the pseudo-labels of `model`: library sizes (depth),
    excess ambient RNA level (Eq. 3) and posterior of the log gene capture (Eq. 4, Eqs. S1-S3)."""
    conf, yq = F.softmax(torch.as_tensor(predict(model, counts, lib, logits=True), device=D), 1).max(1)
    use = (conf >= cfg['cal_conf']).float()
    G = counts.shape[1]
    # per cell type c of the confident query cells: sum of counts per 10^4, number of cells, counts, library sizes
    Sq = torch.zeros(K, G, device=D); nq = torch.zeros(K, device=D)
    Cq = torch.zeros(K, G, device=D); Lc = torch.zeros(K, device=D)
    tot = torch.zeros(G, device=D)
    for b in range(0, counts.shape[0], 4096):
        k = dense(counts[b:b + 4096]); L = tens(lib[b:b + 4096])
        oh = F.one_hot(yq[b:b + 4096].long(), K).float() * use[b:b + 4096, None]
        Sq += oh.T @ (k / L[:, None] * 1e4); nq += oh.sum(0); tot += (k / L[:, None]).sum(0); Cq += oh.T @ k; Lc += oh.T @ L
    pi_q = tot / tot.sum()                              # ambient RNA profile of the query: all its cells pooled
    mq = Sq / nq.clamp_min(1)[:, None]
    cpr0 = CTX['k'] / CTX['L'][:, None]; cpr = cpr0 * 1e4
    ohr = F.one_hot(CTX['y'], K).float()
    nr = ohr.sum(0); mr = (ohr.T @ cpr) / nr.clamp_min(1)[:, None]
    mr0 = (ohr.T @ cpr0) / nr.clamp_min(1)[:, None]
    pi_r = cpr0.sum(0); pi_r = pi_r / pi_r.sum()
    absent = mr0 < 0.05 * mr0.max(0).values[None, :]    # genes that a cell type does not express in the reference
    # ambient RNA level of the query, of the reference, and the excess of the query
    rho_q = min(0.3, envelope(mq / 1e4, pi_q, absent, nq, cfg))
    rho_r = min(0.3, envelope(mr / 1e4, pi_r, absent, nr, cfg))
    rho = max(0.0, rho_q - rho_r)
    # the ambient RNA is subtracted before the gene capture is estimated
    mq = (mq - rho_q * 1e4 * pi_q[None, :]).clamp_min(0)
    Cq = (Cq - rho_q * Lc[:, None] * pi_q[None, :]).clamp_min(0)
    if rho_r > 0:
        mr = (mr - rho_r * 1e4 * pi_r[None, :]).clamp_min(0)
    # log gene capture: log expression ratio per cell type, random-effects (DerSimonian-Laird) pooling over cell types,
    # then the normal prior of the ReAcq-Rand range
    ok = (nq >= cfg['cal_min_cells']) & (nr >= cfg['cal_min_cells'])
    lr = torch.log((mq + 0.1) / (mr + 0.1))
    v = 1 / (Cq + .5) + 1 / (ohr.T @ CTX['k'] + .5)     # Poisson variance of each log ratio
    wi = ok[:, None].float() / v
    sw = wi.sum(0).clamp_min(1e-9)
    Q = (wi * (lr - (wi * lr).sum(0) / sw) ** 2).sum(0)
    tau2 = ((Q - (ok.sum().float() - 1)) / (sw - (wi ** 2).sum(0) / sw).clamp_min(1e-9)).clamp_min(0)
    ws = ok[:, None].float() / (v + tau2)
    rr = (ws * lr).sum(0) / ws.sum(0).clamp_min(1e-9)
    se2 = 1 / ws.sum(0).clamp_min(1e-9)
    s0 = cfg['capture'] ** 2
    mean = rr * s0 / (s0 + se2); sd = torch.sqrt(s0 * se2 / (s0 + se2))
    expressed = cpr.mean(0) > 1.0
    mean = (mean - mean[expressed].median()).clamp(-cfg['cal_clip'], 1.0)
    # reported in Table S2 (not used by the method)
    ab = pi_q >= torch.quantile(pi_q, 0.9)
    n_amb = int(sum(1 for c in range(K) if nq[c] >= cfg['cal_min_cells'] and (absent[c] & ab).sum() >= 5))
    diag = dict(confident=float(use.mean()), classes_capture=int(ok.sum()), classes_ambient=n_amb)
    return dict(eta_mu=mean, eta_sd=sd, Lq=tens(lib), pi=pi_q, rho=rho, _diag=diag)


def set_query_labels(model, cfg):
    """Pseudo-labels of the confident query cells and their class-balanced sampling weights (n_c^-1/2 per cell)."""
    was = model.training; model.eval()
    zq = F.softmax(torch.as_tensor(predict(model, CAL['_q_counts'], CAL['_q_lib'], logits=True)), 1)
    model.train(was)
    conf, yq = zq.max(1); conf, yq = conf.numpy(), yq.numpy()
    rows = np.flatnonzero(conf >= cfg['cal_query_tau'])
    if len(rows) >= 50:
        n = np.bincount(yq[rows], minlength=K).astype(float)
        w = 1 / np.sqrt(n[yq[rows]])
        CAL.update(_q_rows=rows, _q_y=yq[rows], _q_p=w / w.sum())


def query_loss(model, cfg, ret, sim, qrng):
    """Query term of Eq. 5: cross-entropy between the pseudo-label of a query cell and the prediction for a view of the cell
    simulated under the ReAcq-Rand range."""
    qc, ql = CAL['_q_counts'], CAL['_q_lib']
    if '_q_rows' in CAL:                                # class-balanced sample of the confident cells
        j = qrng.choice(len(CAL['_q_rows']), cfg['batch'], p=CAL['_q_p'])
        rows = CAL['_q_rows'][j]; order = np.argsort(rows); rows = rows[order]
        k = dense(qc, rows); L = tens(ql[rows])
        yp = torch.as_tensor(CAL['_q_y'][j][order], device=D); conf = torch.ones(len(rows), device=D)
    else:                                               # fewer than 50 confident cells: uniform sample, starting model
        rows = np.sort(qrng.integers(0, qc.shape[0], cfg['batch']))
        k = dense(qc, rows); L = tens(ql[rows])
        with torch.no_grad():
            conf, yp = F.softmax(CAL['_start'](k, L).float(), 1).max(1)
    cq = dict(cfg, acq_mode='measure')
    ks, Ls = acquire(k, L, draw_retention(L, cq, ret, sim), cq, sim)
    m = (conf >= cfg['cal_query_tau']).float()
    return (F.cross_entropy(model(ks, Ls), yp, reduction='none') * m).sum() / m.sum().clamp_min(1)


def calibrate(model, counts, lib, cfg, seed):
    """ReAcq-Match: estimate the measurement parameters of the query, then adapt a copy of the classifier (Eq. 5)."""
    CAL.clear(); CAL.update(identify(model, counts, lib, cfg))
    m = copy.deepcopy(model)
    if cfg['cal_query'] > 0:
        CAL.update(_q_counts=counts, _q_lib=lib, _start=model)
    c2 = dict(cfg, acq_mode='cal', arm='D', steps=cfg['cal_steps'], lr=cfg['lr'] * cfg['cal_lr'])
    return finetune(m, CTX['k'], CTX['L'], CTX['y'], c2, seed + 11)


def self_train(model, counts, lib, cfg, seed, thr=0.9):
    """Self-training baseline (same number of steps as ReAcq-Match): cross-entropy on reference cells and on query cells whose
    predicted probability exceeds `thr`, without re-acquisition."""
    z = torch.as_tensor(predict(model, counts, lib, logits=True), device=D)
    conf, yq = F.softmax(z, 1).max(1)
    keep = torch.nonzero(conf >= thr).flatten().cpu().numpy()
    if len(keep) < 50:
        return model
    m = copy.deepcopy(model); m.train()
    gen = torch.Generator(device=D).manual_seed(seed + 21)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg['lr'] * cfg['cal_lr'], weight_decay=cfg['wd'])
    rng = np.random.default_rng(seed + 22)
    for _ in range(cfg['cal_steps']):
        ir = torch.randint(len(CTX['y']), (cfg['batch'] // 2,), device=D, generator=gen)
        iq = np.sort(rng.choice(keep, cfg['batch'] // 2))
        kq = dense(counts, iq); Lq = tens(lib[iq])
        loss = F.cross_entropy(m(CTX['k'][ir], CTX['L'][ir]), CTX['y'][ir]) + F.cross_entropy(m(kq, Lq), yq[iq])
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 3); opt.step()
    return m.eval()


def adapted_predict(model, counts, lib, cfg, seed):
    if cfg['selftrain']:
        model = self_train(model, counts, lib, cfg, seed)
    if cfg['calibrate']:
        model = calibrate(model, counts, lib, cfg, seed)
    return predict(model, counts, lib)


# ----------------------------------------------------------------------------- run
def fit_one(cfg, tree, src, rows, seed):
    """Train one classifier on the cells `rows` of the reference `src`."""
    torch.manual_seed(seed)
    model = MODELS[cfg['model']](cfg, tree).to(D)
    k = dense(src['counts'], rows); L = tens(src['library'][rows]); y = torch.as_tensor(src['y'][rows], device=D)
    if cfg['model'] == 'image':
        pretrain(model, k, L, cfg, seed)
        torch.manual_seed(seed + 200)
        model.net.head.reset_parameters()
    CTX.update(k=k, L=L, y=y)
    return finetune(model, k, L, y, cfg, seed)


@torch.no_grad()
def predict(model, counts, lib, bs=2048, logits=False):
    out = []
    for b in range(0, counts.shape[0], bs):
        z = model(dense(counts[b:b + bs]), tens(lib[b:b + bs]))
        out.append(z.float().cpu().numpy() if logits else z.argmax(1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y, p):
    f = []
    for c in np.unique(y):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f))


def holdout_split(sets, test, seed, cap=800):
    """Lung reference for a held-out study: the other studies without the donors of the held-out study, at most `cap` cells
    per study and cell type (deterministic given the seed; the same cells for every method)."""
    ALL = TISSUE['all']
    rng = np.random.default_rng(seed * 1000 + ALL.index(test))
    banned = set(sets[test]['donors'].tolist())
    parts = []
    for d in ALL:
        if d == test:
            continue
        e = sets[d]
        ok = ~np.isin(e['donors'][e['donor']], list(banned))
        rows = []
        for c in np.unique(e['y'][ok]):
            idx = np.flatnonzero(ok & (e['y'] == c))
            rows.append(rng.choice(idx, min(cap, len(idx)), replace=False))
        rows = np.sort(np.concatenate(rows))
        parts.append((e['counts'][rows], e['library'][rows], e['y'][rows]))
    return dict(counts=sparse.vstack([p[0] for p in parts]).tocsr(), library=np.concatenate([p[1] for p in parts]),
                y=np.concatenate([p[2] for p in parts]))


def references(seed, groups, cap):
    """(reference, queries) pairs of the current task for one training seed."""
    if TISSUE['name'] == 'pancreas':                    # leave one dataset out
        sets = {d: load_group(d) for d in PANCREAS}
        for test in PANCREAS:
            tr = [sets[d] for d in PANCREAS if d != test]
            yield dict(counts=sparse.vstack([t['counts'] for t in tr]).tocsr(), library=np.concatenate([t['library'] for t in tr]),
                       y=np.concatenate([t['y'] for t in tr])), [test]
    elif TISSUE['name'] == 'lung':                      # leave one study out
        sets = {d: load_group(d) for d in TISSUE['all']}
        for test in TISSUE['test']:
            yield holdout_split(sets, test, seed, cap), [test]
    else:
        yield load_group(SOURCE), groups


def run(name, cfg, seeds, groups, cap=800):
    out = RUNS / name
    (out / 'preds').mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(cfg, indent=1))
    t0 = time.time()
    f1 = {}
    tree = get_tree()
    for seed in seeds:
        for src, queries in references(seed, groups, cap):
            model = fit_one(cfg, tree, src, np.arange(len(src['y'])), seed)
            trained = np.bincount(src['y'], minlength=K) > 0
            for g in queries:
                e = load_group(g)
                P = np.stack([adapted_predict(model, e['counts'], e['library'], cfg, seed)] +
                             [adapted_predict(model, *load_draw(g, d), cfg, seed) for d in DEPTHS], 1).astype(np.int8)
                extra = dict(trained=trained) if TISSUE['name'] == 'lung' else {}
                np.savez_compressed(out / 'preds' / f'{g}-{seed}.npz', pred=P, y=e['y'], donor=e['donor'], **extra)
                keep = trained[e['y']]                  # cell types absent from the reference are not scored
                f1.setdefault(g, {})[seed] = [macro_f1(e['y'][keep], P[keep, j]) for j in range(4)]
                print(name, g, seed, np.round(f1[g][seed], 4).tolist(), f'{time.time() - t0:.0f}s', flush=True)
    summary = {g: np.mean(list(v.values()), 0).round(4).tolist() for g, v in f1.items()}
    (out / 'metrics.json').write_text(json.dumps(dict(macro_f1=f1, summary=summary, seconds=time.time() - t0), indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name', help='name of the run (folder in runs/)')
    ap.add_argument('--cfg', default='{}', help='JSON overrides of DEFAULT')
    ap.add_argument('--seeds', nargs='+', type=int, default=[17, 37, 71])
    ap.add_argument('--tissue', default='liver', choices=['liver', 'pancreas', 'pbmc', 'lung'])
    ap.add_argument('--groups', nargs='*', default=None, help='queries (liver and PBMC; default: liver cohorts, all technologies)')
    ap.add_argument('--cap', type=int, default=800, help='lung: cells per study and cell type in the reference')
    a = ap.parse_args()
    cfg = {**DEFAULT, **json.loads(a.cfg)}
    if a.tissue != 'liver':
        set_tissue(a.tissue); cfg['tissue'] = a.tissue
    if a.tissue == 'lung':
        cfg['cap'] = a.cap
    run(a.name, cfg, a.seeds, a.groups or (PBMC if a.tissue == 'pbmc' else LIVER), a.cap)
