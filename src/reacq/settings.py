"""Settings of ReAcq. The defaults are the values used for every task of the paper."""
from dataclasses import dataclass, fields

MODELS = ("mlp", "linear", "gst", "vit", "cnn")


@dataclass(frozen=True)
class Settings:
    # training phase
    training: str = "reacq-rand"        # "reacq-rand" or "standard" (cross-entropy on the original reference cells)
    steps: int = 600
    batch_size: int = 160
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    gene_mask: float = 0.25             # share of the input genes hidden in each training step
    pretrain_steps: int = 0             # masked autoencoding of the reference cells before training (ViT)
    pretrain_learning_rate: float = 1e-3
    consistency_weight: float = 0.5     # lambda of the ReAcq-Rand objective
    # ReAcq-Rand range
    depths: tuple = (1.0, 0.5, 0.25, 0.125)     # relative depth p
    capture_sd: float = 0.5             # SD of the log gene capture; also the prior of its estimate
    max_ambient: float = 0.1            # maximum ambient RNA level relative to the mean panel share
    # adaptation phase (ReAcq-Match)
    match_steps: int = 600
    match_learning_rate_factor: float = 0.5     # learning rate relative to the training phase
    confidence: float = 0.9             # minimum softmax probability of a confident pseudo-label
    min_cells: int = 20                 # minimum number of cells of a cell type that enters the estimates
    capture_min: float = -3.0           # range of the estimated log gene capture
    capture_max: float = 1.0
    ambient_quantile: float = 0.25
    ambient_factor: float = 2.0         # simulated ambient RNA level: uniform between 0 and this multiple of the estimate
    max_ambient_estimate: float = 0.3
    query_start: float = 0.5            # share of the adaptation steps before the query term enters the objective

    def __post_init__(self):
        if self.training not in ("reacq-rand", "standard"):
            raise ValueError(f'training must be "reacq-rand" or "standard", not {self.training!r}')
        if self.steps < 1 or self.match_steps < 1 or self.batch_size < 1:
            raise ValueError("steps, match_steps and batch_size must be at least 1")
        if not all(0 < p <= 1 for p in self.depths):
            raise ValueError("every value of depths must be above 0 and at most 1")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must lie between 0 and 1")


_DEEP = dict(steps=1500, batch_size=96, learning_rate=4.5e-4, weight_decay=0.015, gene_mask=0.15)
_PRESETS = {
    "mlp": {},
    "linear": dict(training="standard"),        # for logistic regression, ReAcq consists of ReAcq-Match alone
    "gst": _DEEP,
    "vit": dict(_DEEP, pretrain_steps=300),
    "cnn": _DEEP,
}


def make_settings(model, overrides):
    """Settings of the paper for a model type ("mlp" for a user-defined network), with optional changes."""
    known = {f.name for f in fields(Settings)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise TypeError(f"unknown setting(s) {', '.join(unknown)}; available: {', '.join(sorted(known))}")
    values = {**_PRESETS.get(model, {}), **overrides}
    if "depths" in values:
        values["depths"] = tuple(float(p) for p in values["depths"])
    return Settings(**values)
