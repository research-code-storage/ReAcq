"""Training phase (ReAcq-Rand, Eq. 2) and adaptation phase (ReAcq-Match, Eq. 5)."""
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .acqsim import MatchedRange, RandRange


class Reference:
    """Labeled reference cells, held as dense tensors on the device."""

    def __init__(self, counts, library, y, device):
        self.k = torch.as_tensor(counts.toarray(), dtype=torch.float32, device=device)
        self.L = torch.as_tensor(np.asarray(library), dtype=torch.float32, device=device)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.int64, device=device)


class Query:
    """Unlabeled query cells, kept sparse and moved to the device in batches."""

    def __init__(self, counts, library, device):
        self.counts, self.library, self.device = counts, np.asarray(library, dtype=np.float64), device
        self.n_genes = counts.shape[1]

    def __len__(self):
        return self.counts.shape[0]

    def batch(self, rows):
        k = torch.as_tensor(self.counts[rows].toarray(), dtype=torch.float32, device=self.device)
        return k, torch.as_tensor(self.library[rows], dtype=torch.float32, device=self.device)

    def L_tensor(self):
        return torch.as_tensor(self.library, dtype=torch.float32, device=self.device)


@torch.no_grad()
def predict_logits(net, query, batch_size=2048):
    was_training = net.training
    net.eval()
    out = [net(*query.batch(slice(b, b + batch_size))).float() for b in range(0, len(query), batch_size)]
    net.train(was_training)
    return torch.cat(out)


def consistency(difference):
    """Mean squared difference between the class-centered logits of two views."""
    return (difference - difference.mean(1, keepdim=True)).square().mean()


def rand_loss(net, x, x_new, y, weight):
    """ReAcq-Rand objective (Eq. 2) for the original view x and the re-acquired view x_new."""
    if net.two_passes:
        z_new, z = net.logits(x_new), net.logits(x)
        z2, z2_new = net.logits(x), net.logits(x_new)
        ce = .25 * sum(F.cross_entropy(a, y) for a in (z, z2, z_new, z2_new))
        return ce + weight * .5 * (consistency(z - z_new) + consistency(z2 - z2_new))
    z, z_new = net.logits(x), net.logits(x_new)
    return .5 * (F.cross_entropy(z, y) + F.cross_entropy(z_new, y)) + weight * consistency(z - z_new)


def pretrain(net, ref, s, seed):
    """Masked autoencoding of the reference marker images (ViT)."""
    gen = torch.Generator(device=ref.k.device).manual_seed(seed + 100)
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if not n.startswith("head")],
                            lr=s.pretrain_learning_rate, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, s.pretrain_steps, eta_min=s.pretrain_learning_rate * .1)
    for _ in range(s.pretrain_steps):
        ix = torch.randint(len(ref.y), (s.batch_size,), device=ref.k.device, generator=gen)
        loss = net.reconstruction_loss(net.inputs(ref.k[ix], ref.L[ix]), gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()


def optimize(net, ref, s, seed, steps, learning_rate, view, query_term=None):
    """Shared training loop. view: AcqSim range that re-acquires the reference cells, or None for standard training."""
    dev = ref.k.device
    gen = torch.Generator(device=dev).manual_seed(seed + 300)
    sim = torch.Generator(device=dev).manual_seed(seed + 73513)
    weights = torch.bincount(ref.y)[ref.y].float().rsqrt()      # class weights of the mini-batches
    batches = torch.multinomial(weights, steps * s.batch_size, replacement=True, generator=gen).reshape(steps, s.batch_size)
    opt = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=s.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: .1 + .9 * (1 + math.cos(math.pi * min(t, steps) / steps)) / 2)
    net.train()
    for t, ix in enumerate(batches):
        k, L, y = ref.k[ix], ref.L[ix], ref.y[ix]
        mask = (torch.rand(k.shape, device=dev, generator=gen) > s.gene_mask).float()
        x = net.inputs(k, L, mask)
        if view is None:
            loss = F.cross_entropy(net.logits(x), y)
        else:
            loss = rand_loss(net, x, net.inputs(*view(k, L, sim), mask), y, s.consistency_weight)
        if query_term is not None:
            loss = loss + query_term(net, t, sim)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        sched.step()
    return net.eval()


def train(net, ref, s, seed):
    """Training phase: ReAcq-Rand, or standard training."""
    view = RandRange(s, ref.k.device) if s.training == "reacq-rand" else None
    return optimize(net, ref, s, seed, s.steps, s.learning_rate, view)


class QueryTerm:
    """Query term of the ReAcq-Match objective: cross-entropy between the confident pseudo-labels of the query cells and the
    predictions for views of these cells re-acquired under the ReAcq-Rand range."""

    def __init__(self, start_net, query, s, seed):
        self.start_net, self.query, self.s = start_net, query, s
        self.start = int(s.query_start * s.match_steps)
        self.rng = np.random.default_rng(seed + 4242)
        self.view = RandRange(s, query.device)
        self.rows = None
        if self.start == 0:
            self.set_labels(start_net)

    def set_labels(self, net):
        """Pseudo-labels of the confident query cells and their class-balanced sampling weights."""
        conf, y = F.softmax(predict_logits(net, self.query).cpu(), 1).max(1)
        conf, y = conf.numpy(), y.numpy()
        rows = np.flatnonzero(conf >= self.s.confidence)
        if len(rows) >= 50:
            w = 1 / np.sqrt(np.bincount(y[rows]).astype(float)[y[rows]])
            self.rows, self.y, self.p = rows, y[rows], w / w.sum()

    def __call__(self, net, t, sim):
        if t < self.start:
            return 0.0
        if t == self.start and t > 0:                           # recomputed with the network adapted so far
            self.set_labels(net)
        n = self.s.batch_size
        if self.rows is not None:
            j = self.rng.choice(len(self.rows), n, p=self.p)
            j = j[np.argsort(self.rows[j])]
            k, L = self.query.batch(self.rows[j])
            y = torch.as_tensor(self.y[j], device=k.device)
            use = torch.ones(n, device=k.device)
        else:                                                   # fewer than 50 confident cells: labels of the trained network
            k, L = self.query.batch(np.sort(self.rng.integers(0, len(self.query), n)))
            with torch.no_grad():
                conf, y = F.softmax(self.start_net(k, L).float(), 1).max(1)
            use = (conf >= self.s.confidence).float()
        k, L = self.view(k, L, sim)
        return (F.cross_entropy(net(k, L), y, reduction="none") * use).sum() / use.sum().clamp_min(1)


def match(net, ref, query, estimate, s, seed):
    """Adaptation phase: a copy of the trained network is adapted to one query (the trained network stays unchanged)."""
    term = QueryTerm(net, query, s, seed + 11)
    return optimize(copy.deepcopy(net), ref, s, seed + 11, s.match_steps, s.learning_rate * s.match_learning_rate_factor,
                    MatchedRange(estimate, s), term)
