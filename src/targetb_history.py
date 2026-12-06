"""Phase 9g: does the long history (FY2010-FY2019, then FY2020-FY2025) help Target B (Rising / Stable / Declining stacks)?

Same test labels as Phase 6 (origins Sep 2022, Sep 2023, Sep 2024; 9 stacks = 27 labels). Only the TRAINING window gets longer:
  route (a): the Phase 3 models forecast every stack from an earlier start; the forecast growth is labelled;
  route (b): the purged classifier sees many more past labels (origins from month 11 of the long series).
Rules are unchanged: nothing after the test origin is used, and a training label window must end before the test origin.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from . import targetb as T

ROOT = Path(__file__).resolve().parents[1]
RC = "Resource Count (worker positions)"
START = {2020: "2019-10", 2016: "2015-10", 2013: "2012-10", 2012: "2011-10", 2010: "2009-10"}


def long_stack_series(cfg, start_fy=2010):
    """Monthly positions per stack group from the start of `start_fy`'s fiscal year to Sep 2025, old and new files joined."""
    start = START[start_fy]
    inv = {s: g for g, ss in cfg["stack_groups"].items() for s in ss}
    cols = ["Month", "Stack", RC]
    new = pd.read_csv(ROOT / cfg["data"]["monthly_file"], usecols=cols, keep_default_na=False, na_values=[""])
    old = pd.read_csv(ROOT / cfg["history"]["monthly_file"], usecols=cols, keep_default_na=False, na_values=[""])
    both = pd.concat([old, new], ignore_index=True)
    end = cfg["windows"]["complete_end"]
    both = both[(both.Month >= start) & (both.Month <= end)].dropna(subset=["Stack"])
    both["StackGroup"] = both.Stack.map(lambda s: inv.get(s, s))
    months = [str(p) for p in pd.period_range(start, end, freq="M")]
    piv = both.pivot_table(index="Month", columns="StackGroup", values=RC, aggfunc="sum", fill_value=0)
    assert set(months) <= set(piv.index), "a month is missing from the combined files"
    piv = piv.reindex(months)
    groups = sorted(g for g in piv.columns if g != T.EXCLUDE)
    Y = {g: piv[g].to_numpy(float) for g in groups}
    total = piv.sum(axis=1).to_numpy(float)
    offset = months.index("2019-10")
    return groups, months, Y, total, offset


def shifted_origins(offset, origins=None):
    return {k: o + offset for k, o in (origins or T.ORIGINS).items()}


def run_start(cfg, start_fy, seed=42, th=T.TH):
    """Both routes and the baselines for one training start; returns the long table (one row per label and model)."""
    groups, months, Y, total, off = long_stack_series(cfg, start_fy)
    origins = shifted_origins(off)
    lab = T.growth_labels(Y, groups, origins=origins, th=th)
    lab["origin"] = lab.origin - off                                 # report origins on the Phase 6 scale
    # route (a): same models as Phase 6, trained from the earlier start
    models = ["Ridge", "Gradient Boosting", "ETS", "SARIMA"]
    M.FALLBACKS.clear()
    preds = pd.concat([M.run_fold(Y, groups, months, f, seed=seed, models=models, offset=off) for f in cfg["folds"]], ignore_index=True)
    assert not M.FALLBACKS, M.FALLBACKS[:3]
    p = preds[(preds.task == "12-step") & preds.model.isin(T.ROUTE_A_MODELS)]
    nx = p.groupby(["fold", "model", "Company"]).yhat.sum().reset_index().rename(columns={"Company": "stack", "yhat": "pred_next12"})
    a = T.score_route_a(lab, nx, th)
    # route (b): the purged classifier with every earlier origin of the long series
    rows = []
    for fold, o in origins.items():
        X, y = T.build_b_train(Y, groups, total, o, th)
        sc = T.StandardScaler().fit(X); Xte = sc.transform(T.feats_b(Y, groups, total, o))
        for kind in ("Logistic regression", "Random forest"):
            clf = T.make_classifier(kind, seed).fit(sc.transform(X), y)
            rows += [(fold, kind, g, pr, len(y)) for g, pr in zip(groups, clf.predict(Xte))]
    b = lab.merge(pd.DataFrame(rows, columns=["fold", "model", "stack", "pred_label", "n_train"]), on=["fold", "stack"])
    return pd.concat([a, b, T.baselines(lab)], ignore_index=True), lab


def run_dense(cfg, start_fy, seed=42, th=T.TH, step=1):
    """Route (b) only, at every `step`-th month origin from Sep 2022 to Sep 2024 (overlapping windows, so a supporting check, not 225 independent tests)."""
    groups, months, Y, total, off = long_stack_series(cfg, start_fy)
    origins = {f"o{o}": o + off for o in range(35, 60, step)}
    lab = T.growth_labels(Y, groups, origins=origins, th=th)
    rows = []
    for fold, o in origins.items():
        X, y = T.build_b_train(Y, groups, total, o, th)
        sc = T.StandardScaler().fit(X); Xte = sc.transform(T.feats_b(Y, groups, total, o))
        for kind in ("Logistic regression", "Random forest"):
            clf = T.make_classifier(kind, seed).fit(sc.transform(X), y)
            rows += [(fold, kind, g, pr, len(y)) for g, pr in zip(groups, clf.predict(Xte))]
    b = lab.merge(pd.DataFrame(rows, columns=["fold", "model", "stack", "pred_label", "n_train"]), on=["fold", "stack"])
    return pd.concat([b, T.baselines(lab)], ignore_index=True)
