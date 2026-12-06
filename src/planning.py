"""Phase 9f: planning-level experiments (quarter and year), top-down splits and forecast ranges for Target A.

Same rules as Phases 3-9: every choice that uses data (pool ranking, scaling, alpha, shares, residual quantiles) uses
months or folds that come BEFORE the test period, and nothing from the test year is a training row.

Ideas tested here (all scored on the same walk-forward folds as before; fold0 = FY2022 is the untouched check):
  1. direct   : a Ridge trained on the quarterly / yearly SUM itself (target = sum of the next 3 or 12 months)
                instead of summing twelve monthly forecasts.
  2. top-down : forecast the total of the ten companies, then split it by each company's share in the last 12
                training months (rather than forecasting each company alone).
  5. ranges   : empirical 80 % ranges from the log-errors of EARLIER folds only.
"""
import numpy as np
import pandas as pd

from . import models as M
from . import optimize as O

N_TOP = O.N_TOP
WINDOWS = [("quarter", k + 1, 3 * k + 1, 3) for k in range(4)] + [("year", 1, 1, 12)]   # (level, period, first horizon h0, length L)
DIRECT = "Direct Ridge (wide pool)"
KEY = ["Company", "fold", "test_fy", "level", "period"]


# ---------------------------------------------------------------- direct quarterly / yearly Ridge
def x_window(E, idx, o, h0, L):
    """Features for forecasting the SUM of months o+h0 .. o+h0+L-1 from months <= o only (needs h0+L <= 13)."""
    y = E.POS[idx]
    n = len(idx)
    ts = np.arange(o + h0, o + h0 + L)
    moy = (ts + 9) % 12 + 1
    cols = [np.log1p(y[:, o]), np.log1p(y[:, o - 1]), np.log1p(y[:, o - 2]), np.log1p(y[:, o - 2:o + 1].mean(1)),
            np.log1p(y[:, o - 11:o + 1].mean(1)), np.log1p(y[:, ts - 12].sum(1)),
            np.full(n, np.sin(2 * np.pi * moy / 12).mean()), np.full(n, np.cos(2 * np.pi * moy / 12).mean())]
    return np.column_stack(cols)


def build_train_window(E, pool, h0, L, t_end):
    """One row per employer and origin o; the target is the log of the summed window, and its last month is < t_end."""
    Xs, Cs, ys, ts = [], [], [], []
    for o in range(11, t_end - (h0 + L - 1)):
        act = (E.POS[pool, o - 11:o + 1].sum(1) > 0) | (pool < N_TOP)
        idx = pool[act]
        Xs.append(x_window(E, idx, o, h0, L))
        C = np.zeros((len(idx), N_TOP)); sel = idx < N_TOP
        C[np.where(sel)[0], idx[sel]] = 1.0
        Cs.append(C)
        ys.append(np.log1p(E.POS[idx, o + h0:o + h0 + L].sum(1)))
        ts.append(np.full(len(idx), o + h0 + L - 1))
    X, C, y, t = np.vstack(Xs), np.vstack(Cs), np.concatenate(ys), np.concatenate(ts)
    return X, C, y, t


def direct_fold(E, cfg, fold, pool_n=3000, seed=42):
    """Forecast every quarter and the year of the test FY at once, from the end of the training year."""
    comps = [c["name"] for c in cfg["top10"]]
    t_end, _, _ = M.fold_bounds(fold)
    pool = O.pool_for_fold(E, t_end, pool_n)
    top = np.arange(N_TOP)
    rows = []
    for level, period, h0, L in WINDOWS:
        X, C, y, t = build_train_window(E, pool, h0, L, t_end)
        assert t.max() < t_end
        m, sc, _ = O.fit_select("Ridge", X, C, y, t, seed)
        o = t_end - 1
        pr = M.sk_predict(m, sc, x_window(E, top, o, h0, L), O.onehot10(top))
        for c, p in zip(comps, pr):
            actual = E.POS[comps.index(c), t_end + h0 - 1:t_end + h0 - 1 + L].sum()
            rows.append((c, fold["name"], fold["test_fy"], level, period, DIRECT, float(actual), float(p)))
    return pd.DataFrame(rows, columns=KEY + ["model", "y", "yhat"])


# ---------------------------------------------------------------- summing monthly forecasts, blending, top-down
def summed(preds, model, label=None):
    """Quarter and year sums of the 12-step monthly forecasts of one model (the current way of reading the plan)."""
    d = preds[(preds.task == "12-step") & (preds.model == model)].copy()
    d["period"] = (d.horizon - 1) // 3 + 1
    g = ["Company", "fold", "test_fy"]
    q = d.groupby(g + ["period"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index().assign(level="quarter")
    yr = d.groupby(g).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index().assign(level="year", period=1)
    out = pd.concat([q, yr], ignore_index=True).assign(model=label or model)
    return out[KEY + ["model", "y", "yhat"]]


def log_blend(a, b, label, w=0.5):
    """Weighted mean on the log scale of two tables with the same keys (a gets weight w)."""
    m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b)
    m["yhat"] = np.expm1(w * np.log1p(m.yhat_a) + (1 - w) * np.log1p(m.yhat_b))
    return m.assign(model=label, y=m.y_a)[KEY + ["model", "y", "yhat"]]


def log_mean(tables, label):
    """Plain mean on the log scale of several tables with the same keys (the project's 'average of 4', applied at quarter / year level)."""
    m = tables[0][KEY + ["y"]].copy()
    ls = []
    for i, t in enumerate(tables):
        j = m.merge(t[KEY + ["yhat"]], on=KEY, how="left")
        assert len(j) == len(m) and j.yhat.notna().all()
        ls.append(np.log1p(j.yhat.to_numpy()))
    return m.assign(model=label, yhat=np.expm1(np.mean(ls, axis=0)))[KEY + ["model", "y", "yhat"]]


def hist_shares(E, t_end, months=12):
    """Each company's share of the ten-company total over the last `months` TRAINING months."""
    v = E.POS[:N_TOP, t_end - months:t_end].sum(1)
    return v / v.sum()


def top_down(tab, E, cfg, label, mix=1.0):
    """Total of the ten companies from `tab` (bottom-up sum), split by history shares. mix=1 is pure top-down;
    mix=0.5 averages it with the original company forecast."""
    comps = [c["name"] for c in cfg["top10"]]
    t_end = {f["name"]: M.fold_bounds(f)[0] for f in cfg["folds"]}
    t_end["fold0"] = 24
    tot = tab.groupby(["fold", "level", "period"]).yhat.transform("sum")
    sh = tab.apply(lambda r: hist_shares(E, t_end[r["fold"]])[comps.index(r["Company"])], axis=1)
    out = tab.assign(yhat=mix * tot * sh + (1 - mix) * tab.yhat, model=label)
    return out[KEY + ["model", "y", "yhat"]]


# ---------------------------------------------------------------- scoring
def _smape(y, p):
    return O.smape_rows(np.asarray(y, float), np.asarray(p, float))


def score_levels(tab):
    """One row per model and level: sMAPE per company-period, and the error of the ten-company total."""
    rows = []
    for (model, level), g in tab.groupby(["model", "level"]):
        r = {"model": model, "level": level, "sMAPE": float(_smape(g.y, g.yhat).mean()), "n": len(g)}
        tot = g.groupby(["fold", "period"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index()
        r["total_error_%"] = float((100 * (tot.yhat - tot.y).abs() / tot.y).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def score_by_fold(tab):
    d = tab.assign(s=_smape(tab.y, tab.yhat))
    return d.groupby(["model", "level", "fold"]).s.mean().rename("sMAPE").reset_index()


def paired(tab, model, ref, level, n_boot=2000, seed=0):
    """Mean sMAPE difference (model minus ref; negative = better) with a bootstrap over whole fold-periods.
    Whole periods are resampled because the ten companies' errors move together."""
    a = tab[(tab.model == model) & (tab.level == level)].merge(
        tab[(tab.model == ref) & (tab.level == level)], on=KEY, suffixes=("_m", "_r"))
    a["d"] = _smape(a.y_m, a.yhat_m) - _smape(a.y_r, a.yhat_r)
    per = a.groupby(["fold", "period"]).d.mean()
    rng = np.random.default_rng(seed)
    v = per.to_numpy()
    boots = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    by_fold = a.groupby("fold").d.mean()
    return {"model": model, "ref": ref, "level": level, "delta_sMAPE": float(v.mean()),
            "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "folds_better": int((by_fold < 0).sum()), "n_folds": int(len(by_fold)), "n_blocks": int(len(v)),
            **{f"delta_{f}": float(x) for f, x in by_fold.items()}}


# ---------------------------------------------------------------- forecast ranges
def add_residual(tab):
    return tab.assign(res=np.log1p(tab.y) - np.log1p(tab.yhat))


def ranges(tab, fold_order, lo=0.10, hi=0.90):
    """80 % ranges. For each fold the log-error quantiles come only from EARLIER folds (same level, all companies).
    The first fold in `fold_order` has no earlier folds, so it gets no range."""
    tab = add_residual(tab)
    out = []
    for k in range(1, len(fold_order)):
        cal = tab[tab.fold.isin(fold_order[:k])]
        cur = tab[tab.fold == fold_order[k]].copy()
        for level, g in cur.groupby("level"):
            r = cal[cal.level == level].res.to_numpy()
            ql, qh = np.quantile(r, [lo, hi])
            d = g.assign(lower=np.expm1(np.log1p(g.yhat) + ql), upper=np.expm1(np.log1p(g.yhat) + qh), n_calib=len(r))
            d["covered"] = (d.y >= d.lower) & (d.y <= d.upper)
            out.append(d)
    return pd.concat(out, ignore_index=True)
