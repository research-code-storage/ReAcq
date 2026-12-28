"""The five annotation models of the paper and a wrapper for user-defined networks.

Every model turns counts k and library sizes L into its input with `inputs` and the input into logits with `logits`."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def log_features(k, L):
    """x_g = log(1 + 10^4 k_g / L)"""
    return torch.log1p(1e4 * k / L[:, None])


class Annotator(nn.Module):
    two_passes = False

    def inputs(self, k, L, mask=None):
        raise NotImplementedError

    def logits(self, x):
        raise NotImplementedError

    def forward(self, k, L):
        return self.logits(self.inputs(k, L))


# ---------------------------------------------------------------------------------------------- models on the gene vector
class VectorModel(Annotator):
    """Models that read the log features of the panel, scaled to the same length for every cell."""

    def __init__(self, n_genes):
        super().__init__()
        self.scale = math.sqrt(n_genes)

    def inputs(self, k, L, mask=None):
        x = F.normalize(log_features(k, L), dim=1) * self.scale
        return x if mask is None else x * mask


class MLP(VectorModel):
    """Multilayer perceptron with two hidden layers."""

    def __init__(self, n_genes, n_types):
        super().__init__(n_genes)
        self.encoder = nn.Sequential(nn.Linear(n_genes, 128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Linear(128, 80), nn.LayerNorm(80), nn.GELU())
        self.head = nn.Linear(80, n_types)

    def logits(self, x):
        return self.head(self.encoder(x))


class Linear(VectorModel):
    """Multinomial logistic regression."""

    def __init__(self, n_genes, n_types):
        super().__init__(n_genes)
        self.head = nn.Linear(n_genes, n_types)

    def logits(self, x):
        return self.head(x)


class Custom(VectorModel):
    """A user-defined network: factory(n_genes, n_types) returns a module that maps the features to logits."""

    def __init__(self, n_genes, n_types, factory):
        super().__init__(n_genes)
        self.net = factory(n_genes, n_types)

    def logits(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, w))
        return x + self.mlp(self.n2(x))


class GeneSetTransformer(VectorModel):
    """Transformer whose tokens are gene sets (modeled after TOSICA). membership: genes x gene sets, 0 or 1."""

    def __init__(self, n_genes, n_types, membership, width=64):
        super().__init__(n_genes)
        m = np.asarray(membership, dtype=np.float32)
        self.register_buffer("member", torch.as_tensor(m / np.sqrt(m.sum(0, keepdims=True)), dtype=torch.float32))
        self.gene = nn.Parameter(torch.randn(n_genes, width) * .02)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.randn(1, m.shape[1] + 1, width) * .02)
        self.blocks = nn.Sequential(Block(width, 4), Block(width, 4), nn.LayerNorm(width))
        self.head = nn.Linear(width, n_types)

    def logits(self, x):
        t = torch.einsum("bgd,gs->bsd", x[:, :, None] * self.gene[None], self.member)
        t = torch.cat((self.cls.expand(len(x), -1, -1), t), 1) + self.pos
        return self.head(self.blocks(t)[:, 0])


# ---------------------------------------------------------------------------------------------- models on the marker image
def marker_image(genes, markers):
    """64 x 64 marker image: every marker gene of a cell type is one region (a gene that marks several cell types has one
    region per type) and the regions follow a Hilbert curve. Returns region -> gene and pixel -> region."""
    index = {g: i for i, g in enumerate(genes)}
    region = np.asarray([index[g] for t in sorted(markers) for g in sorted(markers[t])], dtype=np.int64)
    if not 1 <= len(region) <= 4096:
        raise ValueError(f"the image models hold 1 to 4,096 marker genes (summed over the cell types), not {len(region)}")
    d = np.arange(4096)
    t = d.copy()
    x = np.zeros_like(d)
    y = np.zeros_like(d)
    for s in (1, 2, 4, 8, 16, 32):
        rx = (t // 2) & 1
        ry = (t ^ rx) & 1
        flip = (ry == 0) & (rx == 1)
        x[flip] = s - 1 - x[flip]
        y[flip] = s - 1 - y[flip]
        turn = ry == 0
        x[turn], y[turn] = y[turn].copy(), x[turn].copy()
        x += s * rx
        y += s * ry
        t //= 4
    layout = np.empty((64, 64), dtype=np.int64)
    layout[y, x] = d * len(region) // 4096
    return region, layout


class ImageModel(Annotator):
    """Models that read the marker image: 4 x / max(x) with the log features x of the cell."""
    # During training both views pass through the network twice, as in the runs of the paper. The loss is the same as with
    # one pass, but every pass updates the running statistics of the BatchNorm layers of the CNN.
    two_passes = True

    def __init__(self, genes, markers):
        super().__init__()
        region, self._layout = marker_image(genes, markers)
        self.register_buffer("region", torch.as_tensor(region))

    def inputs(self, k, L, mask=None):
        h = log_features(k, L)
        x = 4 * h / h.amax(1, keepdim=True).clamp_min(1e-6)
        if mask is not None:
            x = x * mask
        return x[:, self.region]


class ViT(ImageModel):
    """Vision transformer on 64 patches of 8 x 8 pixels."""

    def __init__(self, n_types, genes, markers, width=192, blocks=2, heads=3):
        super().__init__(genes, markers)
        w = width
        layout = torch.as_tensor(self._layout)
        self.register_buffer("pixels", layout.reshape(8, 8, 8, 8).permute(0, 2, 1, 3).reshape(64, 64))
        self.patch = nn.Linear(64, w)
        self.pos = nn.Parameter(torch.randn(1, 64, w) * .02)
        self.encoder = nn.Sequential(*[Block(w, heads) for _ in range(blocks)], nn.LayerNorm(w))
        self.mask = nn.Parameter(torch.zeros(1, 1, w))
        self.decoder = nn.Sequential(Block(w, heads), nn.LayerNorm(w), nn.Linear(w, 64))
        self.head = nn.Linear(w * 64, n_types)

    def logits(self, x):
        return self.head(self.encoder(self.patch(x[:, self.pixels]) + self.pos).flatten(1))

    def reconstruction_loss(self, x, generator):
        """Masked autoencoding: half of the patches are hidden and reconstructed."""
        patches = x[:, self.pixels]
        emb = self.patch(patches) + self.pos
        b = len(x)
        order = torch.rand(b, 64, device=x.device, generator=generator).argsort(1)
        visible, hidden = order[:, :32], order[:, 32:]
        rows = torch.arange(b, device=x.device)[:, None]
        full = self.mask.expand(b, 64, -1).clone()
        full[rows, visible] = self.encoder(emb[rows, visible])
        pred = self.decoder(full + self.pos)
        return F.mse_loss(pred[rows, hidden], patches[rows, hidden])


class CNN(ImageModel):
    """ResNet-18 with ImageNet initialization (torchvision downloads the weights at the first use)."""

    def __init__(self, n_types, genes, markers, pretrained=True):
        super().__init__(genes, markers)
        try:
            import torchvision
        except ImportError as e:
            raise ImportError('the CNN needs torchvision: pip install "reacq[cnn]"') from e
        self.register_buffer("layout", torch.as_tensor(self._layout))
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        first = m.conv1.weight.detach().sum(1, keepdim=True)
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            m.conv1.weight.copy_(first)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(512, n_types)
        self.body = m

    def logits(self, x):
        return self.body(x[:, self.layout][:, None])


def build(model, genes, n_types, markers=None, membership=None, pretrained=True):
    """Create the network of a model type, or of a user-defined factory."""
    if callable(model):
        return Custom(len(genes), n_types, model)
    if model == "mlp":
        return MLP(len(genes), n_types)
    if model == "linear":
        return Linear(len(genes), n_types)
    if model == "gst":
        return GeneSetTransformer(len(genes), n_types, membership)
    if model == "vit":
        return ViT(n_types, genes, markers)
    return CNN(n_types, genes, markers, pretrained)
