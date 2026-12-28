"""Annotate Drop-seq cells at one-eighth of their sequencing depth with a 10x Chromium reference (about one minute on a CPU).

The labels of the query are used only at the end, to score the predictions."""
from pathlib import Path

import anndata as ad
import numpy as np

from reacq import ReAcq

here = Path(__file__).parent
reference = ad.read_h5ad(here / "reference_10x.h5ad")
query = ad.read_h5ad(here / "query_dropseq_low_depth.h5ad")

# The files hold only the genes of the PBMC panel, so all genes of the files are used as the panel and the library sizes over all
# genes are passed along. With complete count matrices, leave out library=...
panel = list(reference.var_names)
model = ReAcq(panel).fit(reference, "cell_type", library="library_size")
result = model.annotate(query, library="library_size")
result.write(here / "output", samples=query.obs["sample"])

print("Estimated measurement shift of the query:")
for key, value in result.shift.summary().items():
    print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


def macro_f1(truth, predicted):
    scores = []
    for t in np.unique(truth):
        hit = np.sum((truth == t) & (predicted == t))
        scores.append(2 * hit / (np.sum(truth == t) + np.sum(predicted == t)))
    return 100 * np.mean(scores)


truth = query.obs["cell_type"].to_numpy().astype(str)
standard = ReAcq(panel, training="standard").fit(reference, "cell_type", library="library_size")
print("Macro F1 at one-eighth depth:")
print(f"  standard training          {macro_f1(truth, standard.predict(query, library='library_size').labels):.1f}")
print(f"  ReAcq-Rand                 {macro_f1(truth, result.labels_before):.1f}")
print(f"  ReAcq (Rand and Match)     {macro_f1(truth, result.labels):.1f}")
