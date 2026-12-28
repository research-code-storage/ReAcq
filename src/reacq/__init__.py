"""ReAcq: cell type annotation that is robust to differences in sequencing depth, gene capture and ambient RNA.

    import anndata as ad
    from reacq import ReAcq

    model = ReAcq(panel="panels/liver.json").fit(ad.read_h5ad("reference.h5ad"), labels="cell_type")
    result = model.annotate(ad.read_h5ad("query.h5ad"))
    result.labels            # cell type of every query cell
    result.shift.summary()   # estimated measurement shift of the query
"""
from .acqsim import simulate
from .api import Annotation, ReAcq
from .panel import build_panels, load_panel, select_markers
from .shift import MeasurementShift

__version__ = "1.0.0"
__all__ = ["ReAcq", "Annotation", "MeasurementShift", "simulate", "build_panels", "load_panel", "select_markers"]
