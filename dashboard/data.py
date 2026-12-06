"""Data access for the dashboard. The app only reads files saved by Phases 1 to 7; it never trains a model."""
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import evaluate as E  # noqa: E402  (same metric definitions as the reported results)

RES = ROOT / "results"
AVG = "Average of Ridge, GBM, ETS, SARIMA"
ADOPTED = "Average of 4 (wide-pool Ridge)"      # Phase 9: the average with a Ridge trained on the top-3000 employers
NEXT_MONTH_MODELS = [ADOPTED, AVG, "Ridge", "Naive"]
HORIZON_MODELS = NEXT_MONTH_MODELS
LEVELS = ["Month", "Quarter", "Year (each company)", "Year (10 companies together)"]

FILES = {
    "panel": ROOT / "data/processed/panels/company_panel.csv",
    "preds": RES / "phase3/predictions.csv",
    "yearly": RES / "phase3/yearly_totals.csv",
    "sum1": RES / "phase3/summary_1step.csv",
    "sum12": RES / "phase3/summary_12step.csv",
    "stress": RES / "phase5/stress_forecasts.csv",
    "stress_company": RES / "phase5/by_company_ridge.csv",
    "scen": RES / "phase5/scenarios_table.csv",
    "calls": RES / "phase6/fy2026_call.csv",
    "routes": RES / "phase6/fy2026_routes.csv",
    "rules": RES / "phase6/rules.csv",
    "exposure": RES / "phase6/exposure.csv",
    "scores_b": RES / "phase6/scores_b.csv",
    "sens": RES / "phase6/sensitivity.csv",
    "risk": RES / "phase6/churn_top200_risk_fy2025.csv",
    "risk_top10": RES / "phase6/churn_top10_companies.csv",
    "churn_scores": RES / "phase6/churn_scores.csv",
    "churn_balance": RES / "phase6/churn_balance.csv",
    "cell_scores": RES / "phase6/cell_scores.csv",
    "adopted": RES / "optimization/adopted_predictions.csv",
    "adopted_summary": RES / "optimization/adopted_summary.csv",
    "base": RES / "baseline/predictions.csv",
    "planning_levels": RES / "planning/levels_compare.csv",       # Phase 9f: direct / top-down / blend tried at quarter and year level
    "ranges": RES / "planning/ranges.csv",                         # Phase 9f: 80 % ranges of the adopted average on the test years
    "ranges_summary": RES / "planning/ranges_summary.csv",
}


def _signature():
    """File modification times: a re-run of the pipeline changes them, so the cache below reloads."""
    return tuple((k, p.stat().st_mtime) for k, p in FILES.items())


@lru_cache(maxsize=1)
def _load(signature):
    d = {k: pd.read_csv(p) for k, p in FILES.items() if k != "panel"}
    ad = d["adopted"][d["adopted"].model == ADOPTED]
    d["preds"] = pd.concat([d["preds"], ad], ignore_index=True)           # the adopted model joins the Phase 3 forecasts
    y12 = ad[ad.task == "12-step"].groupby(["Company", "fold", "test_fy", "model"]).agg(y=("y", "sum"), yhat=("yhat", "sum"), n=("y", "size")).reset_index()
    y12["error_%"] = (y12.yhat - y12.y) / y12.y * 100
    d["yearly"] = pd.concat([d["yearly"], y12], ignore_index=True)
    base12 = d.pop("base")
    base12 = base12[(base12.task == "12-step") & base12.model.isin(HORIZON_MODELS)]
    d["plan12"] = pd.concat([base12, ad[ad.task == "12-step"]], ignore_index=True)[["Company", "Month", "fold", "horizon", "model", "y", "yhat"]]
    cp = pd.read_csv(FILES["panel"])
    d["history"] = cp[cp.level == "company_total"][["Company", "Month", "positions", "role"]].copy()
    return d


def load():
    return _load(_signature())


def companies(d):
    return list(d["scen"].Company)


def headline(d):
    """Numbers for the overview cards."""
    sc = d["stress_company"]
    a25, a26 = sc["Jul-Sep 2025"].sum(), sc["Jul-Sep 2026"].sum()
    ridge_fc = sc["Ridge expected"].sum()
    s1 = d["sum1"].sort_values("sMAPE").iloc[0]
    a1 = d["adopted"][(d["adopted"].model == ADOPTED) & (d["adopted"].task == "1-step")]
    a_smape = E.smape(a1.y.to_numpy(), a1.yhat.to_numpy())
    best_model, best_smape = (ADOPTED, float(a_smape)) if a_smape < s1.sMAPE else (s1.model, float(s1.sMAPE))
    return {"fy2025_total": float(d["scen"]["FY2025 actual"].sum()), "q_2025": float(a25), "q_2026": float(a26),
            "q_change_pct": float((a26 / a25 - 1) * 100), "ridge_q_forecast": float(ridge_fc),
            "ridge_too_high_pct": float((ridge_fc / a26 - 1) * 100),
            "recovers_total": float(d["scen"].recovers.sum()), "persists_total": float(d["scen"].persists.sum()),
            "best_model": best_model, "best_smape": best_smape,
            "naive_smape": float(d["sum1"].set_index("model").loc["Naive", "sMAPE"])}


def portfolio_history(d):
    """Monthly total of the ten consultancies (complete window and the Jul-Sep 2026 quarter)."""
    h = d["history"].groupby(["Month", "role"], as_index=False).positions.sum()
    h["date"] = pd.to_datetime(h.Month + "-01")
    return h.sort_values("date")


def history_for(d, company):
    h = d["history"][d["history"].Company == company].copy()
    h["date"] = pd.to_datetime(h.Month + "-01")
    return h.sort_values("date")


def test_predictions(d, company, model):
    p = d["preds"]
    p = p[(p.Company == company) & (p.task == "1-step") & (p.model == model)].copy()
    p["date"] = pd.to_datetime(p.Month + "-01")
    return p.sort_values("date")


def stress_for(d, company, model="Ridge"):
    s = d["stress"][(d["stress"].Company == company) & (d["stress"].model == model)].copy()
    s["date"] = pd.to_datetime(s.Month + "-01")
    return s.sort_values("date")


def yearly_for(d, company):
    y = d["yearly"]
    return y[(y.Company == company) & y.model.isin(NEXT_MONTH_MODELS)][["test_fy", "model", "y", "yhat", "error_%"]].sort_values(["test_fy", "model"])


def next_month_errors(d, company=None, models=("Naive", "Ridge", AVG, ADOPTED)):
    """MAE and sMAPE of the next-month forecasts over the three test years, with the project's own metric functions."""
    p = d["preds"]
    p = p[(p.task == "1-step") & p.model.isin(models)]
    if company is not None:
        p = p[p.Company == company]
    keys = ["model"] if company is not None else ["Company", "model"]
    rows = [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))),
             "MAE (positions)": E.mae(g.y.to_numpy(), g.yhat.to_numpy()), "sMAPE %": E.smape(g.y.to_numpy(), g.yhat.to_numpy())}
            for k, g in p.groupby(keys)]
    return pd.DataFrame(rows)


def horizon_errors(d, company=None):
    """Error of the same 12-month plan read at three levels (sMAPE %, test years FY2023-FY2025).
    Month: each forecast month. Quarter: monthly forecasts summed to 3-month blocks. Year: summed to the fiscal year,
    for each company, and (all ten only) for the ten together (mean absolute % error of their total).
    company=None averages over the ten companies."""
    p = d["plan12"]
    if company is not None:
        p = p[p.Company == company]
    rows = []
    for model, g in p.groupby("model"):
        g = g.assign(q=(g.horizon - 1) // 3)
        q = g.groupby(["Company", "fold", "q"]).agg(y=("y", "sum"), yhat=("yhat", "sum"))
        y = g.groupby(["Company", "fold"]).agg(y=("y", "sum"), yhat=("yhat", "sum"))
        rows += [(model, LEVELS[0], E.smape(g.y.to_numpy(), g.yhat.to_numpy())),
                 (model, LEVELS[1], E.smape(q.y.to_numpy(), q.yhat.to_numpy())),
                 (model, LEVELS[2], E.smape(y.y.to_numpy(), y.yhat.to_numpy()))]
        if company is None:
            t = y.groupby("fold").sum()
            rows.append((model, LEVELS[3], float((100 * (t.yhat - t.y).abs() / t.y).mean())))
    out = pd.DataFrame(rows, columns=["model", "level", "error"])
    out["level"] = pd.Categorical(out.level, LEVELS, ordered=True)
    return out.sort_values(["model", "level"]).reset_index(drop=True)


RANGE_LEVELS = ["Month", "Quarter", "Year"]


def range_coverage(d):
    """Share of the actual values that fell inside the 80 % range, test years FY2023-FY2025 (target is 80 %)."""
    s = d["ranges_summary"]
    s = s[s.fold == "all (folds 1-3)"].assign(level=lambda x: x.level.str.capitalize())
    return s.set_index("level").loc[RANGE_LEVELS, ["coverage", "n"]].reset_index()


def range_rows(d, company, level):
    """80 % range, forecast and actual for one company at the month / quarter / year level (FY2023-FY2025 plans)."""
    r = d["ranges"]
    r = r[(r.Company == company) & (r.level == level.lower())].sort_values(["test_fy", "period"]).copy()
    if level == "Year":
        r["label"] = "FY" + r.test_fy.astype(str)
    elif level == "Quarter":
        r["label"] = "FY" + r.test_fy.astype(str).str[2:] + " Q" + r.period.astype(str)
    else:
        r["label"] = "FY" + r.test_fy.astype(str).str[2:] + " M" + r.period.astype(str).str.zfill(2)
    return r


def planning_tried(d):
    """Quarter and year error of every Phase 9f idea next to the current way (monthly forecasts of the adopted average, summed)."""
    t = d["planning_levels"]
    t = t[t.folds.str.startswith("select")]
    q, y = t[t.level == "quarter"].set_index("model"), t[t.level == "year"].set_index("model")
    out = pd.DataFrame({"Quarter, each company (sMAPE %)": q.sMAPE, "Year, each company (sMAPE %)": y.sMAPE,
                        "Year, ten together (error %)": y["total_error_%"]})
    return out.sort_values("Year, each company (sMAPE %)").reset_index(names="Way of getting the quarter / year")


def hardest_companies(d, model="Ridge", n=2):
    """Companies with the highest next-month sMAPE for the given model."""
    e = next_month_errors(d, models=(model,))
    return list(e.sort_values("sMAPE %", ascending=False).Company.head(n))


def call_check(d):
    """How the firm FY2026 stack calls compare with the Jul-Sep 2026 quarter."""
    c = d["calls"]
    firm = c[c.call != "Uncertain"]
    hit = firm.call == firm.actual_quarter_label
    missed = firm[~hit]
    return {"n_firm": int(len(firm)), "n_match": int(hit.sum()),
            "missed": [(r.stack, r.call, r.actual_quarter_label, float(r.actual_JulSep_2026_vs_2025)) for r in missed.itertuples()]}


def churn_auc_range(d, model="Logistic regression"):
    s = d["churn_scores"]
    s = s[s.model == model].AUC
    return float(s.min()), float(s.max())
