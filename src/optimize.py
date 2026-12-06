"""Phase 9: accuracy experiments for Target A (company totals), scored on the same three walk-forward folds.

Question: can the next-month and yearly error be lowered with information we already have?
Levers tested (one change at a time, then combined):
  * pool   : train the pooled model on the top-N employers by training-year volume (the 10 consultancies
             are always in), instead of the 10 only. Still scored on the 10 consultancies.
  * extra  : none | phase1 (level mix, new-employment share, filings) | market (market-wide momentum) | both
             | season (each company gets its own seasonal weights) | season_both (all of them)
             | mktseason (market-wide seasonal index, estimated from every employer)
  * Huber  : a robust loss instead of squared error
Rules (same as Phases 3-4):
  * every choice that uses data (pool ranking, scaling, alpha) uses that fold's training months only
  * features at origin o use months <= o only; the target is month o+h; nothing from the test year is a training row
  * with pool=10 and extra=none the code must reproduce the saved Phase 3 Ridge/Lasso/GBM forecasts exactly
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from . import models as M
from . import panels as P

ROOT = Path(__file__).resolve().parents[1]
LEVELS = P.LEVELS                      # Junior, Mid, Senior, Architect, Management, Unspecified
N_TOP = 10
EXTRAS = ("none", "phase1", "market", "both", "season", "season_both", "mktseason")
CAL_EXTRAS = ("cal", "covid", "yoy", "calcovidyoy")   # Phase 9f: calendar, COVID-regime and year-on-year features (not in the default sweep)
HUBER_GRID = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)]
HUBER_DEFAULT = {"alpha": 10.0}


# ---------------------------------------------------------------- employer arrays
class Entities:
    """Monthly arrays for every employer that matters. Rows 0..9 are the ten consultancies (config order,
    all their name variants merged); the rest are other employers, most active first in FY2020-22."""

    def __init__(self, names, POS, FIL, NEW, LV, MKT):
        self.names, self.POS, self.FIL, self.NEW, self.LV, self.MKT = names, POS, FIL, NEW, LV, MKT
        self.n = len(names)


def build_entities(cfg, min_early=10):
    import re
    m = P.load_monthly(cfg)
    w = cfg["windows"]
    m = m[m["Month"] <= pd.Period(w["complete_end"], "M")].copy()
    m["mi"] = (m["Month"].dt.year - 2019) * 12 + (m["Month"].dt.month - 10)
    T = 72
    assert m["mi"].min() == 0 and m["mi"].max() == T - 1
    comps = [c["name"] for c in cfg["top10"]]
    pats = [(c["name"], re.compile(c["pattern"])) for c in cfg["top10"]]
    cache = {k: next((n for n, p in pats if p.search(k)), None) for k in m["Client Key"].unique()}
    m["ent"] = m["Client Key"].map(cache)
    m["ent"] = m["ent"].fillna(m["Client Key"])
    MKT = np.bincount(m["mi"], weights=m["pos"], minlength=T)
    early = m[m["mi"] < 36].groupby("ent")["pos"].sum()
    keep = set(comps) | set(early[early >= min_early].index)
    m = m[m["ent"].isin(keep)]
    order = comps + list(early[early.index.isin(keep - set(comps))].sort_values(ascending=False, kind="stable").index)
    code = {e: i for i, e in enumerate(order)}
    ei = m["ent"].map(code).to_numpy()
    mi = m["mi"].to_numpy()
    n = len(order)
    POS, FIL, NEW = (np.zeros((n, T)) for _ in range(3))
    np.add.at(POS, (ei, mi), m["pos"].to_numpy(float))
    np.add.at(FIL, (ei, mi), m["filings"].to_numpy(float))
    np.add.at(NEW, (ei, mi), m["new_pos"].to_numpy(float))
    li = m["Designation Level"].map({l: i for i, l in enumerate(LEVELS)}).to_numpy()
    LV = np.zeros((n, len(LEVELS), T), dtype=np.float32)
    np.add.at(LV, (ei, li, mi), m["pos"].to_numpy(np.float32))
    return Entities(order, POS, FIL, NEW, LV, MKT)


# ---------------------------------------------------------------- features
def _share(num, den):
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def x_at(E, idx, o, h, extra):
    """Numeric features for forecasting month o+h of employers `idx` from months <= o only."""
    y = E.POS[idx]
    t = o + h
    moy = (t + 9) % 12 + 1
    n = len(idx)
    cols = [np.log1p(y[:, o]), np.log1p(y[:, o - 1]), np.log1p(y[:, o - 2]), np.log1p(y[:, o - 2:o + 1].mean(1)),
            np.log1p(y[:, o - 11:o + 1].mean(1)), np.log1p(y[:, t - 12]),
            np.full(n, np.sin(2 * np.pi * moy / 12)), np.full(n, np.cos(2 * np.pi * moy / 12))]
    if extra in ("phase1", "both", "season_both"):
        tot12 = y[:, o - 11:o + 1].sum(1)
        for li in range(5):                                   # Unspecified is the remainder
            cols.append(_share(E.LV[idx, li, o - 11:o + 1].sum(1).astype(float), tot12))
        cols.append(_share(E.NEW[idx, o - 11:o + 1].sum(1), tot12))
        cols.append(np.log1p(E.FIL[idx, o]))
        cols.append(np.log1p(E.FIL[idx, o - 11:o + 1].mean(1)))
    if extra in ("market", "both", "season_both"):
        l12 = np.log1p(E.MKT[o - 11:o + 1].mean())
        cols.append(np.full(n, l12))
        cols.append(np.full(n, np.log1p(E.MKT[o - 2:o + 1].mean()) - l12))
    if extra == "mktseason":
        si = seasonal_index(E, o)
        cols.append(np.full(n, si[t % 12] - si[o % 12]))     # expected seasonal move between the origin month and the target month
        cols.append(np.full(n, si[t % 12]))
    if extra in ("cal", "calcovidyoy"):                       # one dummy per fiscal month of the target month (0 = October)
        oh = np.zeros(12); oh[t % 12] = 1.0
        cols.extend(np.full(n, v) for v in oh)
    if extra in ("covid", "calcovidyoy"):                     # Mar-Sep 2020 (index 5..11) is inside the trailing-year window / is "the same month last year"
        cols.append(np.full(n, float(o - 11 <= 11)))           # only origins o <= 22 (all training rows); never true for a test-year origin
        cols.append(np.full(n, float(5 <= t - 12 <= 11)))
    if extra in ("yoy", "calcovidyoy"):                       # last 3 months against the same 3 months a year earlier (0 until 14 months of history)
        cols.append(_yoy(y, o))
        cols.append(np.full(n, _yoy(E.MKT[None, :], o)[0]))
    if extra in ("season", "season_both"):
        # company-specific seasonal shape: each of the ten consultancies gets its own weight on sin, cos and last year's same month
        base3 = [cols[6], cols[7], cols[5]]
        for c in range(N_TOP):
            f = (idx == c).astype(float)
            cols.extend(f * b for b in base3)
    return np.column_stack(cols)


def _yoy(y, o):
    """Log growth of the last 3 months over the same 3 months one year earlier, per row of y (2-D). Months <= o only."""
    if o < 14:
        return np.zeros(y.shape[0])
    return np.log1p(y[:, o - 2:o + 1].mean(1)) - np.log1p(y[:, o - 14:o - 11].mean(1))


def seasonal_index(E, o):
    """Market-wide seasonal index from months <= o only: log market total minus its trailing 12-month mean,
    averaged by calendar month (index 0 = October). Estimated from every employer's filings, so it is far less noisy
    than a seasonal shape fitted on one company. Months without data yet get 0."""
    cache = E.__dict__.setdefault("_si", {})
    if o not in cache:
        l = np.log1p(E.MKT[:o + 1])
        r = np.array([l[m] - l[max(0, m - 11):m + 1].mean() if m >= 2 else np.nan for m in range(o + 1)])
        si = np.zeros(12)
        for j in range(12):
            v = r[[m for m in range(3, o + 1) if m % 12 == j]]
            si[j] = v.mean() if len(v) else 0.0
        cache[o] = si - si.mean()
    return cache[o]


def pool_for_fold(E, t_end, N):
    """The ten consultancies plus the most active other employers over the fold's TRAINING months."""
    vol = E.POS[:, :t_end].sum(1)
    rest = np.arange(N_TOP, E.n)
    rest = rest[np.argsort(-vol[rest], kind="stable")]
    return np.r_[np.arange(N_TOP), rest[:max(N - N_TOP, 0)]]


def build_train(E, pool, h, t_end, extra):
    Xs, Cs, ys, ts, es = [], [], [], [], []
    for o in range(11, t_end - h):                       # target o+h <= t_end-1
        act = (E.POS[pool, o - 11:o + 1].sum(1) > 0) | (pool < N_TOP)   # the ten are always in
        idx = pool[act]
        Xs.append(x_at(E, idx, o, h, extra))
        C = np.zeros((len(idx), N_TOP)); sel = idx < N_TOP
        C[np.where(sel)[0], idx[sel]] = 1.0
        Cs.append(C); ys.append(np.log1p(E.POS[idx, o + h])); ts.append(np.full(len(idx), o + h)); es.append(idx)
    X, C, y, t, e = np.vstack(Xs), np.vstack(Cs), np.concatenate(ys), np.concatenate(ts), np.concatenate(es)
    order = np.lexsort((t, e))      # employer-major, then month: the same row order as Phase 3 (GBM subsampling depends on it)
    return X[order], C[order], y[order], t[order]


# ---------------------------------------------------------------- models
def fit_select(kind, Xnum, C, y, t, seed):
    if kind in M.SK_MODELS:
        return M.fit_select(kind, Xnum, C, y, t, seed)
    # Huber: same tuning rule as the other models (last 12 training target months for validation)
    best = HUBER_DEFAULT
    val = t > t.max() - 12
    inn = ~val
    if inn.sum() >= 60 and val.sum() >= 20:
        sc = StandardScaler().fit(Xnum[inn])
        errs = []
        for p in HUBER_GRID:
            m = HuberRegressor(max_iter=500, **p).fit(M._design(Xnum[inn], C[inn], sc), y[inn])
            pr = np.expm1(m.predict(M._design(Xnum[val], C[val], sc)))
            errs.append(np.mean(np.abs(pr - np.expm1(y[val]))))
        best = HUBER_GRID[int(np.argmin(errs))]
    sc = StandardScaler().fit(Xnum)
    return HuberRegressor(max_iter=500, **best).fit(M._design(Xnum, C, sc), y), sc, best


def onehot10(idx):
    C = np.zeros((len(idx), N_TOP))
    C[np.arange(len(idx)), idx] = 1.0
    return C


def run_fold(E, cfg, fold, pool_n, extra, kinds, seed=42):
    """Forecasts of the ten consultancies for one fold: long table like results/phase3/predictions.csv."""
    comps = [c["name"] for c in cfg["top10"]]
    months = [str(p) for p in pd.period_range(cfg["windows"]["complete_start"], cfg["windows"]["complete_end"], freq="M")]
    t_end, te0, te1 = M.fold_bounds(fold)
    te_idx = list(range(te0, te1))
    pool = pool_for_fold(E, t_end, pool_n)
    top = np.arange(N_TOP)
    rows = []

    def add(c, t, task, h, model, yhat):
        rows.append((c, months[t], fold["name"], fold["test_fy"], task, h, model, E.POS[c_idx[c], t], float(yhat)))

    c_idx = {c: i for i, c in enumerate(comps)}
    for kind in kinds:
        for h in range(1, 13):
            X, C, y, t = build_train(E, pool, h, t_end, extra)
            assert t.max() < t_end
            m, sc, _ = fit_select(kind, X, C, y, t, seed)
            o = te0 - 1
            pr = M.sk_predict(m, sc, x_at(E, top, o, h, extra), onehot10(top))
            for c, p in zip(comps, pr):
                add(c, te0 + h - 1, "12-step", h, kind, p)
            if h == 1:
                for t_ in te_idx:
                    pr = M.sk_predict(m, sc, x_at(E, top, t_ - 1, 1, extra), onehot10(top))
                    for c, p in zip(comps, pr):
                        add(c, t_, "1-step", 1, kind, p)
    cols = ["Company", "Month", "fold", "test_fy", "task", "horizon", "model", "y", "yhat"]
    return pd.DataFrame(rows, columns=cols)


def run_variant(E, cfg, pool_n, extra, kinds, folds=None, seed=42):
    folds = folds or cfg["folds"]
    return pd.concat([run_fold(E, cfg, f, pool_n, extra, kinds, seed) for f in folds], ignore_index=True)


# ---------------------------------------------------------------- scoring and comparison
def smape_rows(y, p):
    den = np.abs(y) + np.abs(p)
    return np.where(den == 0, 0.0, 200 * np.abs(y - p) / np.where(den == 0, 1, den))


def add_ensemble(var_preds, base_preds, member_model="Ridge", gbm_from_variant=False):
    """Log-mean of the variant's Ridge, GBM, and the saved ETS and SARIMA (the project's 'average of 4')."""
    key = ["Company", "Month", "fold", "test_fy", "task", "horizon"]
    gbm_src = var_preds if gbm_from_variant and (var_preds.model == "Gradient Boosting").any() else base_preds
    parts = [var_preds[var_preds.model == member_model], gbm_src[gbm_src.model == "Gradient Boosting"],
             base_preds[base_preds.model == "ETS"], base_preds[base_preds.model == "SARIMA"]]
    parts = [p[key + ["y", "yhat"]].assign(l=lambda d: np.log1p(d.yhat)) for p in parts]
    s = pd.concat(parts)
    s = s[s.set_index(key).index.isin(var_preds[var_preds.model == member_model].set_index(key).index)]
    ens = s.groupby(key).agg(y=("y", "first"), l=("l", "mean")).reset_index()
    ens["yhat"] = np.expm1(ens.l)
    ens["model"] = "Average of 4"
    return ens[var_preds.columns]


def paired_vs_baseline(var, base, task="1-step", n_boot=2000, seed=0):
    """Mean sMAPE difference (variant minus baseline, negative = better) with a month-block bootstrap.
    Months are resampled whole (all ten companies together) because companies' errors move together."""
    key = ["Company", "Month"]
    a = var[var.task == task].merge(base[base.task == task], on=key, suffixes=("_v", "_b"))
    a["dv"] = smape_rows(a.y_v.to_numpy(), a.yhat_v.to_numpy()) - smape_rows(a.y_b.to_numpy(), a.yhat_b.to_numpy())
    per_month = a.groupby("Month").dv.mean().to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([per_month[rng.integers(0, len(per_month), len(per_month))].mean() for _ in range(n_boot)])
    by_fold = a.groupby("fold_v").dv.mean()
    return {"delta_sMAPE": float(per_month.mean()), "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)), "p_not_better": float((boots >= 0).mean()),
            "folds_better": int((by_fold < 0).sum()), "n_pairs": int(len(a)),
            **{f"delta_{f}": float(v) for f, v in by_fold.items()}}
