"""LaTeX table generators consuming the pipeline's per_trajectory DataFrames."""

from geomherd.tables.lead_time_table import build_lead_time_table
from geomherd.tables.precision_recall_table import build_precision_recall_table

__all__ = [
    "build_lead_time_table",
    "build_precision_recall_table",
]
