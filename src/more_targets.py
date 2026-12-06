"""Phase 9c: forecast 20 companies instead of 10. Same models and folds; the pooled models train on all 20.

The extra ten are listed in config.yaml (extra_targets), chosen on FY2020-FY2022 positions only. Company totals
are the sum of all IT positions of every Client Key that matches the company's pattern, for the 72 complete months.
"""
import re

import numpy as np
import pandas as pd

from . import models as M

RC = "Resource Count (worker positions)"


def extra_series(cfg):
    """(names, Y): monthly positions per extra company over the 72 complete months (index 0 = Oct 2019)."""
    w = cfg["windows"]
    months = [str(m) for m in pd.period_range(w["complete_start"], w["complete_end"], freq="M")]
    m = pd.read_csv(cfg["data"]["monthly_file"], keep_default_na=False, na_values=[""], usecols=["Client Key", "Month", RC])
    names, Y = [], {}
    for c in cfg["extra_targets"]:
        pat = re.compile(c["pattern"])
        d = m[m["Client Key"].astype(str).map(lambda k: bool(pat.search(k)))]
        s = d.groupby("Month")[RC].sum().reindex(months).fillna(0.0)    # all 72 months are observed, so a missing month is a real zero
        names.append(c["name"]); Y[c["name"]] = s.to_numpy(float)
    return names, Y


def series20(cfg, company_total):
    comps, months, Y = M.get_series(company_total, cfg)
    names, Yx = extra_series(cfg)
    assert not set(names) & set(comps)
    return comps + names, months, {**Y, **Yx}, comps, names
