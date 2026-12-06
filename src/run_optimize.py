"""Phase 9 accuracy experiments.

  python -m src.run_optimize run  [--pool 10 30 ...] [--extra none phase1 ...] [--force]   fit variants, save forecasts
  python -m src.run_optimize compare                                                        score all variants vs the baseline

Fitting is split by variant so each call stays short; the compare step reads every saved variant.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import optimize as O
from . import panels as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/optimization"
POOLS = [10, 30, 100, 300, 1000]
REF = {"Huber": "Ridge", "Average of 4": "Average of Ridge, GBM, ETS, SARIMA", "Naive": "Ridge", "ETS": "Ridge", "SARIMA": "Ridge"}   # which saved Phase 3 model each row is compared with
AVG = "Average of Ridge, GBM, ETS, SARIMA"
SMALL_POOL = 100                 # Lasso, Gradient Boosting and Huber are only run up to this pool (they are slow beyond it)


def name_of(pool, extra):
    return f"pool{pool}_{extra}"


def kinds_for(pool):
    return ["Ridge"] + (["Lasso", "Gradient Boosting", "Huber"] if pool <= SMALL_POOL else [])


def run(pools, extras, force=False, seed=42):
    cfg = P.load_config(ROOT / "config.yaml")
    E = O.build_entities(cfg)
    (OUT / "variants").mkdir(parents=True, exist_ok=True)
    for pool in pools:
        for extra in extras:
            f = OUT / "variants" / f"{name_of(pool, extra)}.csv"
            if f.exists() and not force:
                print("skip (exists)", f.name); continue
            t = time.time()
            df = O.run_variant(E, cfg, pool, extra, kinds_for(pool), seed=seed)
            df.round(3).to_csv(f, index=False)
            print(f"{f.name}: {len(df)} forecasts in {time.time() - t:.0f}s")


def load_variants():
    out = {}
    for f in sorted((OUT / "variants").glob("pool*_*.csv")):
        out[f.stem] = pd.read_csv(f)
    return out


def score_table(preds):
    rows = []
    for (model, task), g in preds.groupby(["model", "task"]):
        s = O.smape_rows(g.y.to_numpy(), g.yhat.to_numpy())
        rows.append({"model": model, "task": task, "sMAPE": float(s.mean()), "MAE": float(np.abs(g.y - g.yhat).mean()),
                     "WAPE": float(np.abs(g.y - g.yhat).sum() / np.abs(g.y).sum() * 100)})
    return pd.DataFrame(rows)


def yearly_error(preds):
    """12-step: forecast the 12 months, sum to the year, compare with the actual year (portfolio of 10 and per company)."""
    g = preds[preds.task == "12-step"].groupby(["Company", "fold", "model"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index()
    per_company = float((200 * (g.y - g.yhat).abs() / (g.y.abs() + g.yhat.abs())).mean())
    p = g.groupby(["fold", "model"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index()
    portfolio = float((100 * (p.yhat - p.y).abs() / p.y).mean())
    return per_company, portfolio


def quarterly_smape(preds):
    """12-step monthly forecasts summed to fiscal quarters (3 months) per company: the planning view of the same forecasts."""
    d = preds[preds.task == "12-step"].copy()
    d["q"] = (d.horizon - 1) // 3
    g = d.groupby(["Company", "fold", "q", "model"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index()
    return float(O.smape_rows(g.y.to_numpy(), g.yhat.to_numpy()).mean())


def compare(seed=0):
    cfg = P.load_config(ROOT / "config.yaml")
    base = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    base = base[base.task.isin(["1-step", "12-step"])]
    variants = load_variants()
    rows = []

    def one(label, preds, model, pool, extra):
        p = preds[preds.model == model]
        s1 = p[p.task == "1-step"]; s12 = p[p.task == "12-step"]
        y_co, y_pf = yearly_error(p)
        r = {"variant": label, "model": model, "pool": pool, "extra": extra,
             "next_month_sMAPE": float(O.smape_rows(s1.y.to_numpy(), s1.yhat.to_numpy()).mean()),
             "next_month_MAE": float(np.abs(s1.y - s1.yhat).mean()),
             "monthly_in_12step_sMAPE": float(O.smape_rows(s12.y.to_numpy(), s12.yhat.to_numpy()).mean()),
             "quarterly_sMAPE": quarterly_smape(p), "yearly_sMAPE_per_company": y_co, "yearly_portfolio_error_%": y_pf}
        for t_ in ("1-step", "12-step"):
            c = O.paired_vs_baseline(preds[preds.model == model], base[base.model == REF.get(model, model)], t_, seed=seed)
            tag = "nm" if t_ == "1-step" else "m12"
            r.update({f"{tag}_delta": c["delta_sMAPE"], f"{tag}_ci_low": c["ci_low"], f"{tag}_ci_high": c["ci_high"],
                      f"{tag}_p_not_better": c["p_not_better"], f"{tag}_folds_better": c["folds_better"]})
        rows.append(r)

    # reference rows from the saved Phase 3 forecasts
    for m in ("Naive", "Ridge", "Lasso", "Gradient Boosting", "ETS", "SARIMA", "Average of Ridge, GBM, ETS, SARIMA"):
        one(f"phase3:{m}", base, m, 10, "none")
    for name, v in variants.items():
        pool, extra = int(name.split("_")[0][4:]), name.split("_", 1)[1]
        for m in v.model.unique():
            one(f"{name}:{m}", v, m, pool, extra)
        ens = O.add_ensemble(v, base, "Ridge", gbm_from_variant=pool <= SMALL_POOL)
        one(f"{name}:Average of 4", ens, "Average of 4", pool, extra)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(OUT / "ablation.csv", index=False)
    return out


CONFIRM_RUNS = ((1000, ("none", "phase1", "market", "mktseason")), (3000, ("none", "market")), (9284, ("none", "market")))


def confirm(runs=CONFIRM_RUNS, seed=42):
    """Independent check on a period no selection used: test FY2022, trained on FY2020-21 (an extra, earlier fold).
    Success rule fixed before running (for the 1000-employer pool): the 'Average of 4' with the wide-pool Ridge must beat
    the saved Phase 3 average on this fold for both tasks in at least 3 of the 4 feature sets."""
    from . import models as M
    cfg = P.load_config(ROOT / "config.yaml")
    E = O.build_entities(cfg)
    comps = [c["name"] for c in cfg["top10"]]
    months = [str(p) for p in pd.period_range(cfg["windows"]["complete_start"], cfg["windows"]["complete_end"], freq="M")]
    Y = {c: E.POS[i] for i, c in enumerate(comps)}
    fold0 = {"name": "fold0", "train_fy": [2020, 2021], "test_fy": 2022}
    M.FALLBACKS.clear()
    base = M.run_fold(Y, comps, months, fold0, seed=seed)
    assert not M.FALLBACKS, M.FALLBACKS[:3]
    rows = []

    def sc(label, preds, model):
        for task in ("1-step", "12-step"):
            g = preds[(preds.model == model) & (preds.task == task)]
            rows.append({"variant": label, "task": task, "sMAPE": float(O.smape_rows(g.y.to_numpy(), g.yhat.to_numpy()).mean())})

    for m in ("Naive", "Ridge", AVG):
        sc(f"phase3-style:{m}", base, m)
    for pool, extras in runs:
        for extra in extras:
            v = O.run_fold(E, cfg, fold0, pool, extra, ["Ridge"], seed)
            sc(f"pool{pool}_{extra}:Ridge", v, "Ridge")
            sc(f"pool{pool}_{extra}:Average of 4", O.add_ensemble(v, base, "Ridge"), "Average of 4")
    out = pd.DataFrame(rows).pivot(index="variant", columns="task", values="sMAPE").reset_index()
    ref = out[out.variant == f"phase3-style:{AVG}"].iloc[0]
    out["1-step_vs_avg"] = out["1-step"] - ref["1-step"]
    out["12-step_vs_avg"] = out["12-step"] - ref["12-step"]
    OUT.mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(OUT / "confirm_fold0.csv", index=False)
    return out


ADOPT_POOL, ADOPT_EXTRA = 3000, "none"
ADOPT_NAME = "Average of 4 (wide-pool Ridge)"


def adopt():
    """The adopted model: the project's average of Ridge, GBM, ETS and SARIMA, with the Ridge member trained on the
    top-3000 employers (by training volume) instead of the ten consultancies only. Everything else is unchanged.
    Saves forecasts, scores by task / fold / company, and the side-by-side with the Phase 3 average."""
    base = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    v = pd.read_csv(OUT / "variants" / f"{name_of(ADOPT_POOL, ADOPT_EXTRA)}.csv")
    wide = v[v.model == "Ridge"].assign(model="Ridge (wide pool)")
    ens = O.add_ensemble(v, base, "Ridge", gbm_from_variant=False).assign(model=ADOPT_NAME)
    adopted = pd.concat([wide, ens], ignore_index=True)
    adopted.round(3).to_csv(OUT / "adopted_predictions.csv", index=False)
    ref = base[base.model.isin(["Ridge", AVG])]
    both = pd.concat([ref, adopted], ignore_index=True)
    rows = []
    for (model, task, fold), g in both.groupby(["model", "task", "fold"]):
        rows.append({"model": model, "task": task, "fold": fold, "sMAPE": float(O.smape_rows(g.y.to_numpy(), g.yhat.to_numpy()).mean()),
                     "MAE": float(np.abs(g.y - g.yhat).mean())})
    by_fold = pd.DataFrame(rows)
    by_fold.round(3).to_csv(OUT / "adopted_scores_by_fold.csv", index=False)
    rows = []
    for (model, task, company), g in both.groupby(["model", "task", "Company"]):
        rows.append({"model": model, "task": task, "Company": company, "sMAPE": float(O.smape_rows(g.y.to_numpy(), g.yhat.to_numpy()).mean()),
                     "MAE": float(np.abs(g.y - g.yhat).mean())})
    by_co = pd.DataFrame(rows)
    by_co.round(3).to_csv(OUT / "adopted_scores_by_company.csv", index=False)
    summ = []
    for model in (AVG, ADOPT_NAME, "Ridge", "Ridge (wide pool)"):
        p = both[both.model == model]
        s1, s12 = p[p.task == "1-step"], p[p.task == "12-step"]
        y_co, y_pf = yearly_error(p)
        summ.append({"model": model, "next_month_sMAPE": float(O.smape_rows(s1.y.to_numpy(), s1.yhat.to_numpy()).mean()),
                     "next_month_MAE": float(np.abs(s1.y - s1.yhat).mean()),
                     "planning_monthly_sMAPE": float(O.smape_rows(s12.y.to_numpy(), s12.yhat.to_numpy()).mean()),
                     "planning_quarterly_sMAPE": quarterly_smape(p), "planning_yearly_sMAPE_per_company": y_co,
                     "planning_yearly_portfolio_error_%": y_pf})
    summary = pd.DataFrame(summ)
    summary.round(3).to_csv(OUT / "adopted_summary.csv", index=False)
    tests = []
    for task in ("1-step", "12-step"):
        c = O.paired_vs_baseline(adopted[adopted.model == ADOPT_NAME], base[base.model == AVG], task)
        tests.append({"task": task, **c})
    pd.DataFrame(tests).round(4).to_csv(OUT / "adopted_vs_phase3.csv", index=False)
    return summary, pd.DataFrame(tests)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare", "confirm", "adopt"])
    ap.add_argument("--pool", type=int, nargs="*", default=POOLS)
    ap.add_argument("--extra", nargs="*", default=list(O.EXTRAS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.pool, a.extra, a.force)
    elif a.cmd == "adopt":
        summ, tests = adopt()
        print(summ.round(2).to_string(index=False)); print(tests.round(3).to_string(index=False))
    elif a.cmd == "confirm":
        print(confirm().round(2).to_string(index=False))
    else:
        out = compare()
        show = out[out.model.isin(["Ridge", "Average of 4"])].sort_values(["model", "next_month_sMAPE"])
        pd.set_option("display.width", 250, "display.max_columns", 30)
        print(show[["variant", "next_month_sMAPE", "nm_delta", "nm_ci_low", "nm_ci_high", "nm_folds_better", "quarterly_sMAPE", "yearly_sMAPE_per_company"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
