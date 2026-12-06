"""Phase 9f: ideas for lowering planning-level error (see src/planning.py).

  python -m src.run_planning fold0      fit the Phase 3 models and the wide-pool Ridge on the extra check fold (FY2022)
  python -m src.run_planning features   Ridge (wide pool) with calendar / COVID / year-on-year features, all folds
  python -m src.run_planning direct     direct quarterly and yearly Ridge, all folds
  python -m src.run_planning compare    score everything, write results/planning/*.csv
Every step is short (seconds to a minute); compare only reads saved files.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from . import optimize as O
from . import panels as P
from . import planning as PL
from . import run_optimize as RO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/planning"
FOLD0 = {"name": "fold0", "train_fy": [2020, 2021], "test_fy": 2022}     # extra earlier fold, never used to choose anything
FEATURE_SETS = ["none"] + list(O.CAL_EXTRAS)
AVG = RO.AVG
ADOPT = RO.ADOPT_NAME
WIDE = "Ridge (wide pool)"
DIRECT4 = "Average of 4 with direct Ridge"
MAIN = ["fold1", "fold2", "fold3"]


def _cfg_E():
    cfg = P.load_config(ROOT / "config.yaml")
    return cfg, O.build_entities(cfg)


# ---------------------------------------------------------------- steps that fit models
def fold0():
    cfg, E = _cfg_E()
    comps = [c["name"] for c in cfg["top10"]]
    months = [str(p) for p in pd.period_range(cfg["windows"]["complete_start"], cfg["windows"]["complete_end"], freq="M")]
    Y = {c: E.POS[i] for i, c in enumerate(comps)}
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    M.FALLBACKS.clear()
    base = M.run_fold(Y, comps, months, FOLD0, seed=42)
    assert not M.FALLBACKS, M.FALLBACKS[:3]
    base.round(3).to_csv(OUT / "fold0_baseline.csv", index=False)
    wide = O.run_fold(E, cfg, FOLD0, RO.ADOPT_POOL, "none", ["Ridge"], 42)
    wide.round(3).to_csv(OUT / "fold0_wide.csv", index=False)
    print(f"fold0: {len(base)} + {len(wide)} forecasts in {time.time() - t:.0f}s")


def features(sets=None):
    cfg, E = _cfg_E()
    (OUT / "variants").mkdir(parents=True, exist_ok=True)
    for ex in sets or FEATURE_SETS:
        t = time.time()
        df = O.run_variant(E, cfg, RO.ADOPT_POOL, ex, ["Ridge"], folds=[FOLD0] + cfg["folds"])
        df.round(3).to_csv(OUT / "variants" / f"pool{RO.ADOPT_POOL}_{ex}.csv", index=False)
        print(f"features {ex}: {len(df)} forecasts in {time.time() - t:.0f}s")


def direct():
    cfg, E = _cfg_E()
    t = time.time()
    df = pd.concat([PL.direct_fold(E, cfg, f) for f in [FOLD0] + cfg["folds"]], ignore_index=True)
    df.round(3).to_csv(OUT / "direct_predictions.csv", index=False)
    print(f"direct: {len(df)} rows in {time.time() - t:.0f}s")


# ---------------------------------------------------------------- loading saved forecasts
def load_base():
    b = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    b = b[b.task.isin(["1-step", "12-step"])]
    b0 = pd.read_csv(OUT / "fold0_baseline.csv")
    return pd.concat([b0, b], ignore_index=True)


def load_adopted(base):
    """Adopted average and wide-pool Ridge for fold0 (computed here) and folds 1-3 (the saved Phase 9 forecasts)."""
    ad = pd.read_csv(ROOT / "results/optimization/adopted_predictions.csv")
    w0 = pd.read_csv(OUT / "fold0_wide.csv")
    ens0 = O.add_ensemble(w0, base, "Ridge", gbm_from_variant=False).assign(model=ADOPT)
    return pd.concat([w0.assign(model=WIDE), ens0, ad], ignore_index=True)


def month_table(preds, model, label=None):
    d = preds[(preds.task == "12-step") & (preds.model == model)]
    return d.assign(level="month", period=d.horizon, model=label or model)[PL.KEY + ["model", "y", "yhat"]]


# ---------------------------------------------------------------- comparisons
def compare_features(base, adopted):
    rows = []
    ref_all = adopted[adopted.model == ADOPT]
    for ex in FEATURE_SETS:
        v = pd.read_csv(OUT / "variants" / f"pool{RO.ADOPT_POOL}_{ex}.csv")
        ens = O.add_ensemble(v, base, "Ridge", gbm_from_variant=False)
        if ex == "none":                                              # must reproduce the adopted forecasts exactly
            a = ens[ens.fold.isin(MAIN)].merge(ref_all, on=["Company", "Month", "fold", "task", "horizon"], suffixes=("", "_a"))
            assert len(a) == len(ens[ens.fold.isin(MAIN)]) and np.allclose(a.yhat, a.yhat_a, rtol=1e-3, atol=0.01), "'none' must equal the adopted forecasts"
        for fset, folds in (("select", MAIN), ("check", ["fold0"])):
            e, r = ens[ens.fold.isin(folds)], ref_all[ref_all.fold.isin(folds)]
            ridge, rr = v[v.fold.isin(folds)], adopted[(adopted.model == WIDE) & adopted.fold.isin(folds)]
            row = {"features": ex, "folds": fset}
            for task, tag in (("1-step", "next_month"), ("12-step", "plan_monthly")):
                s = e[e.task == task]
                row[f"{tag}_sMAPE"] = float(O.smape_rows(s.y.to_numpy(), s.yhat.to_numpy()).mean())
                if ex != "none":
                    c = O.paired_vs_baseline(e, r, task)
                    row.update({f"{tag}_delta": c["delta_sMAPE"], f"{tag}_ci_low": c["ci_low"], f"{tag}_ci_high": c["ci_high"], f"{tag}_folds_better": c["folds_better"]})
                    c = O.paired_vs_baseline(ridge, rr, task)
                    row[f"{tag}_ridge_delta"] = c["delta_sMAPE"]
            q = RO.quarterly_smape(e)
            row["quarterly_sMAPE"] = q
            y_co, y_pf = RO.yearly_error(e)
            row["yearly_sMAPE_per_company"], row["yearly_portfolio_error_%"] = y_co, y_pf
            rows.append(row)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(OUT / "features_compare.csv", index=False)
    return out


def level_tables(base, adopted, E, cfg):
    d = pd.read_csv(OUT / "direct_predictions.csv")
    s_avg = PL.summed(adopted, ADOPT, "Summed adopted average")
    s_wide = PL.summed(adopted, WIDE, "Summed Ridge (wide pool)")
    s_p3 = PL.summed(base, AVG, "Summed Phase 3 average")
    s_naive = PL.summed(base, "Naive", "Summed naive")
    d = d.assign(model=PL.DIRECT)
    blend = PL.log_blend(d, s_avg, "Blend: direct Ridge + summed average")
    s_gbm, s_ets, s_sar = (PL.summed(base, m, f"Summed {m}") for m in ("Gradient Boosting", "ETS", "SARIMA"))
    direct4 = PL.log_mean([d, s_gbm, s_ets, s_sar], DIRECT4)   # the average of 4 with the direct Ridge in place of the monthly wide-pool Ridge
    td_avg = PL.top_down(s_avg, E, cfg, "Top-down (total of adopted average)")
    td_ridge = PL.top_down(s_wide, E, cfg, "Top-down (total of wide-pool Ridge)")
    td_direct = PL.top_down(d, E, cfg, "Top-down (total of direct Ridge)")
    mix = PL.top_down(s_avg, E, cfg, "Mix: half top-down, half adopted average", mix=0.5)
    return pd.concat([s_avg, s_wide, s_p3, s_naive, d, blend, direct4, td_avg, td_ridge, td_direct, mix], ignore_index=True)


def compare_levels(tab):
    rows = []
    for fset, folds in (("select (folds 1-3)", MAIN), ("check (fold0, FY2022)", ["fold0"])):
        sub = tab[tab.fold.isin(folds)]
        s = PL.score_levels(sub).assign(folds=fset)
        rows.append(s)
    scores = pd.concat(rows, ignore_index=True)[["folds", "level", "model", "sMAPE", "total_error_%", "n"]]
    scores.round(3).to_csv(OUT / "levels_compare.csv", index=False)
    PL.score_by_fold(tab).round(3).to_csv(OUT / "levels_by_fold.csv", index=False)
    pairs = []
    ref = "Summed adopted average"
    for model in tab.model.unique():
        if model == ref:
            continue
        for level in ("quarter", "year"):
            for fset, folds in (("select", MAIN), ("check", ["fold0"])):
                sub = tab[tab.fold.isin(folds)]
                pairs.append({"folds": fset, **PL.paired(sub, model, ref, level)})
    # same model class on both sides: direct Ridge against the Ridge forecasts summed to the same period
    for level in ("quarter", "year"):
        pairs.append({"folds": "all four", **PL.paired(tab, PL.DIRECT, "Summed Ridge (wide pool)", level)})
    pd.DataFrame(pairs).round(3).to_csv(OUT / "levels_paired.csv", index=False)
    return scores, pd.DataFrame(pairs)


def compare_ranges(adopted):
    m = month_table(adopted, ADOPT, "Adopted average")
    s = PL.summed(adopted, ADOPT, "Adopted average")
    tab = pd.concat([m, s], ignore_index=True)
    r = PL.ranges(tab, ["fold0", "fold1", "fold2", "fold3"])
    r.round(3).to_csv(OUT / "ranges.csv", index=False)
    summ = r.groupby(["fold", "level"]).agg(coverage=("covered", "mean"), n=("covered", "size"), n_calib=("n_calib", "first"),
                                          median_width_ratio=("upper", lambda u: 0.0)).reset_index()
    w = (r.upper / r.lower.where(r.lower > 0)).groupby([r.fold, r.level]).median().rename("median_upper_over_lower").reset_index()
    summ = summ.drop(columns="median_width_ratio").merge(w, on=["fold", "level"])
    tot = r.groupby("level").agg(coverage=("covered", "mean"), n=("covered", "size")).reset_index().assign(fold="all (folds 1-3)")
    summ = pd.concat([summ, tot], ignore_index=True)
    summ.round(3).to_csv(OUT / "ranges_summary.csv", index=False)
    # the multipliers a user would apply to a new forecast: quantiles of the log-errors of ALL four folds
    full = PL.add_residual(tab)
    fac = full.groupby("level").res.quantile([0.1, 0.9]).unstack().rename(columns={0.1: "log_low", 0.9: "log_high"}).reset_index()
    fac["n"] = full.groupby("level").size().to_numpy()
    fac.round(4).to_csv(OUT / "range_factors.csv", index=False)
    return summ, fac


def compare():
    cfg, E = _cfg_E()
    base = load_base()
    adopted = load_adopted(base)
    f = compare_features(base, adopted)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f[f.folds == "select"][["features", "next_month_sMAPE", "next_month_delta", "next_month_ci_low", "next_month_ci_high", "next_month_folds_better",
                                  "plan_monthly_sMAPE", "plan_monthly_delta", "quarterly_sMAPE", "yearly_sMAPE_per_company"]].round(2).to_string(index=False))
    print(f[f.folds == "check"][["features", "next_month_sMAPE", "next_month_delta", "plan_monthly_sMAPE", "plan_monthly_delta"]].round(2).to_string(index=False))
    tab = level_tables(base, adopted, E, cfg)
    scores, pairs = compare_levels(tab)
    print(scores.round(2).to_string(index=False))
    print(pairs[["folds", "model", "level", "delta_sMAPE", "ci_low", "ci_high", "folds_better", "n_folds"]].round(2).to_string(index=False))
    summ, fac = compare_ranges(adopted)
    print(summ.round(2).to_string(index=False)); print(fac.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fold0", "features", "direct", "compare"])
    ap.add_argument("--set", nargs="*", default=None)
    a = ap.parse_args()
    {"fold0": fold0, "features": lambda: features(a.set), "direct": direct, "compare": compare}[a.cmd]()


if __name__ == "__main__":
    main()
