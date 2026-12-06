"""Phase 9b: longer training history for Target A (company totals), FY2010-FY2019 placed before the Phase 1 window.

The old years only lengthen the TRAINING window. Test folds are unchanged (FY2023-FY2025), and the FY2020-FY2025
part of every series is taken from the Phase 1 panel, so it is identical to the Phase 3 inputs.
"""
import re

import numpy as np
import pandas as pd

from . import models as M
from . import panels as P

RC = "Resource Count (worker positions)"


def old_company_totals(cfg):
    """Monthly positions per company (10 consultancies, rename variants merged) for the old years."""
    h = cfg["history"]
    m = pd.read_csv(h["monthly_file"], keep_default_na=False, na_values=[""], usecols=["Client Key", "Month", RC])
    pats = [(c["name"], [re.compile(c["pattern"])] + [re.compile(x) for x in h["extra_patterns"].get(c["name"], [])]) for c in cfg["top10"]]
    cache = {}
    for key in m["Client Key"].unique():
        cache[key] = next((n for n, ps in pats if any(p.search(key) for p in ps)), None)
    m["Company"] = m["Client Key"].map(cache)
    m = m.dropna(subset=["Company"])
    return m.groupby(["Company", "Month"])[RC].sum().rename("positions").reset_index()


def long_series(cfg, company_total, start=None):
    """(comps, months, Y, offset): series from `start` (default config history.start) to Sep 2025.
    offset = number of months before Oct 2019 (the Phase 3 window starts at offset)."""
    start = start or cfg["history"]["start"]
    comps, months0, Y0 = M.get_series(company_total, cfg)
    old = old_company_totals(cfg)
    pre = [str(p) for p in pd.period_range(start, "2019-09", freq="M")]
    Y = {}
    for c in comps:
        d = old[old.Company == c].set_index("Month")["positions"]
        d = d[d.index.isin(pre)]
        Y[c] = np.concatenate([d.reindex(pre).fillna(0.0).to_numpy(float), Y0[c]])   # all old months are observed: real zeros
    return comps, pre + months0, Y, len(pre)


def fy_start(fy):
    """First month of a fiscal year as a string, e.g. 2016 -> '2015-10'."""
    return f"{fy - 1}-10"
