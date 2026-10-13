"""
Restricting retrieval to cases decided in a range of years (Buddhist era,
as stored in judgments_json/ and the chunk index meta). Used by the
webapp's year filter; every retriever takes year_range=None to mean "all".
"""
import numpy as np


def normalize_year_range(year_range):
    """(from, to) with either end None (open), or None for no filter at all."""
    if year_range is None:
        return None
    lo, hi = year_range
    if lo is None and hi is None:
        return None
    return (None if lo is None else int(lo), None if hi is None else int(hi))


def year_mask(years, year_range):
    """Boolean mask over an int array of years: True where inside year_range."""
    keep = np.ones(len(years), dtype=bool)
    lo, hi = year_range
    if lo is not None:
        keep &= years >= lo
    if hi is not None:
        keep &= years <= hi
    return keep
