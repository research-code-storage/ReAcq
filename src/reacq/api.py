"""The ReAcq class: train on a labeled reference, annotate unlabeled queries."""
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from . import networks, training
from .data import obs_values, read_counts, to_panel
from .panel import load_panel, read_gene_sets, select_markers
from .settings import MODELS, make_settings
from .shift import MeasurementShift, estimate, report


@dataclass
class Annotation:
    """Predicted cell types of a query.

    cells: cell names; labels: predicted cell types; confidence: their softmax probability; probabilities: probability of
    every cell type; labels_before: labels of the trained classifier before the adaptation (annotate only); shift: estimated
    measurement shift of the query (annotate only)."""
    cells: pd.Index
    labels: np.ndarray
    confidence: np.ndarray
    probabilities: pd.DataFrame
    labels_before: np.ndarray = None
    shift: MeasurementShift = None

    def to_frame(self):
        table = pd.DataFrame(dict(cell_type=self.labels, confidence=self.confidence), index=self.cells)
        table.index.name = "cell"
        if self.labels_before is not None:
            table["cell_type_before_adaptation"] = self.labels_before
        return table

    def proportions(self, samples):
        """Cell type proportions per sample or donor. samples: one value per query cell."""
        samples = np.asarray(samples)
        if len(samples) != len(self.labels):
            raise ValueError(f"{len(samples)} sample names for {len(self.labels)} cells")
        table = pd.crosstab(pd.Series(samples, name="sample"), pd.Series(self.labels, name="cell_type"), normalize="index")
        return table.reindex(columns=self.probabilities.columns, fill_value=0.0)

    def write(self, folder, samples=None):
        """Write annotation.csv and, where available, shift.json, gene_capture.csv and proportions.csv."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(folder / "annotation.csv")
        if self.shift is not None:
            (folder / "shift.json").write_text(json.dumps(self.shift.summary(), indent=1), encoding="utf8")
            self.shift.genes.sort_values("log_capture").to_csv(folder / "gene_capture.csv")
        if samples is not None:
            self.proportions(samples).to_csv(folder / "proportions.csv")


class ReAcq:
    """Cell type annotation with ReAcq.

    panel: genes read by the classifier. A list of genes, a dictionary {cell type: marker genes}, a .txt or .json file with
        either, or "auto" (marker genes selected from the reference, see select_markers). See build_panels for the panels of
        the paper.
    model: "mlp" (multilayer perceptron), "linear" (logistic regression), "gst" (gene-set transformer), "vit" (vision
        transformer), "cnn" (ResNet-18), or a function (n_genes, n_types) -> torch module that maps the features of the panel
        (cells x genes) to logits (cells x types). "vit" and "cnn" need a panel with the marker genes of each cell type.
    gene_sets: GMT file with the gene sets of the gene-set transformer.
    device: "cuda" or "cpu" (default: "cuda" if available).
    seed: random seed. The paper averages the seeds 17, 37 and 71.
    settings: changes to the settings of the paper, see reacq.settings.Settings."""

    def __init__(self, panel, model="mlp", gene_sets=None, device=None, seed=17, **settings):
        if not callable(model) and model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)} or a function, not {model!r}")
        if model == "gst" and gene_sets is None:
            raise ValueError("the gene-set transformer needs gene_sets, a GMT file (the paper used the Reactome sets of MSigDB)")
        self.panel, self.model, self.gene_sets, self.seed = panel, model, gene_sets, int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.settings = make_settings("mlp" if callable(model) else model, settings)
        self.net = None

    # ------------------------------------------------------------------------------------------------ training phase
    def fit(self, reference, labels, *, genes=None, layer=None, library=None, gene_column=None):
        """Train on labeled reference cells.

        reference: raw counts, cells x genes: AnnData, data frame, or matrix (then genes= gives the gene names).
        labels: cell types, the name of an obs column or one value per cell.
        layer: AnnData layer with the raw counts (default: X). gene_column: var column with the gene names (default: index).
        library: library sizes over all genes, an obs column or an array (default: row sums of the counts)."""
        x, names, lib, _ = read_counts(reference, genes, layer, library, gene_column, "reference")
        y = obs_values(reference, labels, "labels").astype(str)
        panel = self.panel
        if isinstance(panel, str) and panel == "auto":
            panel = select_markers(x, y, genes=names, library=lib)
        panel_genes, markers = load_panel(panel)
        found = pd.Index(panel_genes).isin(names)
        self._check_overlap(found, panel_genes, "reference")
        self.genes = [g for g, f in zip(panel_genes, found) if f]
        keep = set(self.genes)
        self.markers = None if markers is None else {t: [g for g in m if g in keep] for t, m in markers.items()}
        if self.model in ("vit", "cnn") and self.markers is None:
            raise ValueError(f'the model "{self.model}" needs a panel with the marker genes of each cell type')
        self.cell_types = sorted({str(c) for c in y})
        if len(self.cell_types) < 2:
            raise ValueError("the reference needs at least two cell types")
        counts, _ = to_panel(x, names, self.genes)
        code = pd.Index(self.cell_types).get_indexer(y)
        self._reference = (counts, lib, code.astype(np.int64))
        self._membership = read_gene_sets(self.gene_sets, self.genes) if self.model == "gst" else None

        s, seed = self.settings, self.seed
        ref = training.Reference(*self._reference, self.device)
        with self._own_random_state():
            torch.manual_seed(seed)
            net = self._build().to(self.device)
            if s.pretrain_steps and hasattr(net, "reconstruction_loss"):
                torch.manual_seed(seed)
                training.pretrain(net, ref, s, seed)
                torch.manual_seed(seed + 200)
                net.head.reset_parameters()
            self.net = training.train(net, ref, s, seed)
        return self

    # ------------------------------------------------------------------------------------------------ annotation
    def predict(self, query, *, genes=None, layer=None, library=None, gene_column=None):
        """Annotate a query with the trained classifier, without adaptation. Takes the same input options as fit."""
        q, cells, _ = self._query(query, genes, layer, library, gene_column)
        return self._annotation(cells, training.predict_logits(self.net, q))

    def annotate(self, query, *, genes=None, layer=None, library=None, gene_column=None):
        """Annotate a query with ReAcq-Match: estimate its measurement shift from the unlabeled cells, adapt a copy of the
        trained classifier and predict. Takes the same input options as fit.

        Data measured with different protocols have different shifts: annotate each of them in a call of its own."""
        q, cells, measured = self._query(query, genes, layer, library, gene_column)
        s = self.settings
        ref = training.Reference(*self._reference, self.device)
        before = training.predict_logits(self.net, q)
        e = estimate(before, q, ref, s)
        if e.types_capture < 2:
            warnings.warn(f"only {e.types_capture} cell type(s) had at least {s.min_cells} confident query cells, so the "
                          "estimate of the gene capture is unreliable", stacklevel=2)
        with self._own_random_state():
            net = training.match(self.net, ref, q, e, s, self.seed)
        result = self._annotation(cells, training.predict_logits(net, q))
        result.labels_before = np.asarray(self.cell_types, dtype=object)[before.argmax(1).cpu().numpy()]
        result.shift = report(e, self.genes, measured, self._reference[1])
        return result

    def estimate_shift(self, query, *, genes=None, layer=None, library=None, gene_column=None):
        """Estimate the measurement shift of a query without adapting the classifier."""
        q, _, measured = self._query(query, genes, layer, library, gene_column)
        ref = training.Reference(*self._reference, self.device)
        e = estimate(training.predict_logits(self.net, q), q, ref, self.settings)
        return report(e, self.genes, measured, self._reference[1])

    # ------------------------------------------------------------------------------------------------ files
    def save(self, path):
        """Save the trained classifier. The file contains the panel counts of the reference cells, which ReAcq-Match needs."""
        self._check_fitted()
        counts, lib, y = self._reference
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(
            format=1, model="custom" if callable(self.model) else self.model, seed=self.seed, settings=asdict(self.settings),
            genes=list(self.genes), markers=self.markers, cell_types=list(self.cell_types),
            membership=None if self._membership is None else torch.as_tensor(self._membership),
            reference=dict(data=torch.as_tensor(counts.data), indices=torch.as_tensor(counts.indices.astype(np.int64)),
                           indptr=torch.as_tensor(counts.indptr.astype(np.int64)), library=torch.as_tensor(lib),
                           y=torch.as_tensor(y)),
            state={k: v.cpu() for k, v in self.net.state_dict().items()}), path)

    @classmethod
    def load(cls, path, model=None, device=None):
        """Load a saved classifier. model: the function that creates the network, only for user-defined networks."""
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.get("format") != 1:
            raise ValueError(f"{path} was not written by this version of reacq")
        if (d["model"] == "custom") != callable(model):
            raise ValueError("model= must be given for user-defined networks, and only for them")
        self = cls.__new__(cls)
        self.panel, self.gene_sets = d["genes"], None
        self.model = model if callable(model) else d["model"]
        self.seed = d["seed"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.settings = make_settings(None, d["settings"])
        self.genes, self.markers, self.cell_types = d["genes"], d["markers"], d["cell_types"]
        self._membership = None if d["membership"] is None else d["membership"].numpy()
        r = d["reference"]
        counts = sparse.csr_matrix((r["data"].numpy(), r["indices"].numpy(), r["indptr"].numpy()),
                                   shape=(len(r["y"]), len(self.genes)))
        self._reference = (counts, r["library"].numpy(), r["y"].numpy())
        with self._own_random_state():
            net = self._build(pretrained=False)
        net.load_state_dict(d["state"])
        self.net = net.to(self.device).eval()
        return self

    # ------------------------------------------------------------------------------------------------ helpers
    def _build(self, pretrained=True):
        return networks.build(self.model, self.genes, len(self.cell_types), self.markers, self._membership, pretrained)

    def _own_random_state(self):
        """Keep the global random state of the user's program unchanged."""
        return torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else [])

    def _check_fitted(self):
        if self.net is None:
            raise RuntimeError("call fit first")

    @staticmethod
    def _check_overlap(found, genes, name):
        n = int(np.sum(found))
        if n < len(genes) / 2:
            raise ValueError(f"only {n} of the {len(genes)} panel genes were found in the {name}. Check that the gene names of "
                             "the data and of the panel are of the same kind (the panels of the paper use human gene symbols); "
                             "gene_column= selects a column of var")
        if n < len(genes):
            missing = [g for g, f in zip(genes, found) if not f]
            warnings.warn(f"{len(missing)} of the {len(genes)} panel genes were not found in the {name} "
                          f"({', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''})", stacklevel=4)

    def _query(self, query, genes, layer, library, gene_column):
        self._check_fitted()
        x, names, lib, cells = read_counts(query, genes, layer, library, gene_column, "query")
        counts, measured = to_panel(x, names, self.genes)
        self._check_overlap(measured, self.genes, "query")
        return training.Query(counts, lib, self.device), cells, measured

    def _annotation(self, cells, logits):
        p = torch.softmax(logits, 1).cpu().numpy()
        best = logits.argmax(1).cpu().numpy()
        return Annotation(cells=cells, labels=np.asarray(self.cell_types, dtype=object)[best],
                          confidence=p[np.arange(len(p)), best],
                          probabilities=pd.DataFrame(p, index=cells, columns=self.cell_types))
