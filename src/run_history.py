"""Phase 9b: does a longer training history help?  Same models, same test years, training starts earlier.

  python -m src.run_history run --start-fy 2016 --fold fold1      fit one (start, fold), save forecasts
  python -m src.run_history compare                               score every saved start against Phase 3 and the adopted model

Start FY2020 is the Phase 3 setup (a built-in check: it must reproduce the saved Phase 3 forecasts).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import history as H
from . import models as M
from . import optimize as O
from . import panels as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/history"
MODELS = ["Ridge", "Gradient Boosting", "ETS", "SARIMA"]
AVG = M.ENSEMBLE
KEY = ["Company", "Month", "fold", "test_fy", "task", "horizon"]


def _cfg_company():
    cfg = P.load_config(ROOT / "config.yaml")
    company = pd.read_csv(ROOT / cfg["data"]["panel_dir"] / "company_panel.csv")
    return cfg, company[company.level == "company_total"]


def run(start_fy, fold_name, seed=42):
    cfg, ct = _cfg_company()
    start = "2019-10" if start_fy == 2020 else H.fy_start(start_fy)
    comps, months, Y, off = H.long_series(cfg, ct, start=start)
    fold = next(f for f in cfg["folds"] if f["name"] == fold_name)
    M.FALLBACKS.clear()
    t = time.time()
    df = M.run_fold(Y, comps, months, fold, seed=seed, models=MODELS, offset=off)
    assert not M.FALLBACKS, M.FALLBACKS[:3]
    (OUT / "variants").mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(OUT / "variants" / f"start{start_fy}_{fold_name}.csv", index=False)
    print(f"start FY{start_fy} {fold_name}: {len(months)} months, {len(df):,} forecasts, {time.time() - t:.0f}s")


def load(start_fy):
    fs = sorted((OUT / "variants").glob(f"start{start_fy}_fold*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def compare():
    base = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    base_avg = base[base.model == AVG]
    ad = pd.read_csv(ROOT / "results/optimization/adopted_predictions.csv")
    ad = ad[ad.model == "Average of 4 (wide-pool Ridge)"]
    rows = []
    for fy in (2020, 2016, 2013, 2010):
        v = load(fy)
        if v is None or v.fold.nunique() < 3:
            continue
        for model in ("Ridge", AVG, "ETS", "SARIMA", "Gradient Boosting"):
            g = v[v.model == model]
            for task in ("1-step", "12-step"):
                x = g[g.task == task]
                r = {"start_fy": fy, "model": model, "task": task, "sMAPE": float(O.smape_rows(x.y.to_numpy(), x.yhat.to_numpy()).mean()),
                     "MAE": float(np.abs(x.y - x.yhat).mean())}
                ref = base[base.model == (model if model != AVG else AVG)]
                r.update({f"vs_phase3_{k}": val for k, val in O.paired_vs_baseline(g, ref, task).items()
                          if k in ("delta_sMAPE", "ci_low", "ci_high", "folds_better")})
                if model == AVG:
                    r.update({f"vs_adopted_{k}": val for k, val in O.paired_vs_baseline(g, ad, task).items()
                              if k in ("delta_sMAPE", "ci_low", "ci_high", "folds_better")})
                rows.append(r)
    out = pd.DataFrame(rows)
    out.round(3).to_csv(OUT / "history_compare.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--start-fy", type=int, required=True); r.add_argument("--fold", required=True)
    sub.add_parser("compare")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.start_fy, a.fold)
    else:
        pd.set_option("display.width", 250); print(compare().round(2).to_string())
