"""Phase 9c: 20 target companies instead of 10.

  python -m src.run_targets20 run --fold fold1 --part pooled      Ridge + Gradient Boosting trained on all 20 companies
  python -m src.run_targets20 run --fold fold1 --part ts          ETS + SARIMA for the ten extra companies (the first ten reuse Phase 3)
  python -m src.run_targets20 compare                             score everything
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from . import more_targets as T
from . import optimize as O
from . import panels as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/targets20"
AVG = M.ENSEMBLE
KEY = ["Company", "Month", "fold", "test_fy", "task", "horizon"]


def _load():
    cfg = P.load_config(ROOT / "config.yaml")
    ct = pd.read_csv(ROOT / cfg["data"]["panel_dir"] / "company_panel.csv")
    return cfg, ct[ct.level == "company_total"]


def run(fold_name, part, seed=42):
    cfg, ct = _load()
    all20, months, Y, c10, new = T.series20(cfg, ct)
    fold = next(f for f in cfg["folds"] if f["name"] == fold_name)
    M.FALLBACKS.clear()
    t = time.time()
    if part == "pooled":
        df = M.run_fold(Y, all20, months, fold, seed=seed, models=["Ridge", "Gradient Boosting"])
    else:
        df = M.run_fold({c: Y[c] for c in new}, new, months, fold, seed=seed, models=["ETS", "SARIMA"])
    assert not M.FALLBACKS, M.FALLBACKS[:3]
    OUT.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(OUT / f"{part}_{fold_name}.csv", index=False)
    print(f"{part} {fold_name}: {len(df):,} forecasts, {time.time() - t:.0f}s")


def assemble():
    """All forecasts for 20 companies: pooled Ridge/GBM from this run, ETS/SARIMA from Phase 3 (first ten) or this run (extra ten)."""
    cfg, _ = _load()
    c10 = [c["name"] for c in cfg["top10"]]
    pooled = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("pooled_fold*.csv"))], ignore_index=True)
    ts = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("ts_fold*.csv"))], ignore_index=True)
    base = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    parts = [pooled[pooled.model.isin(["Ridge", "Gradient Boosting", "Naive", "Seasonal naive", "3-month average"])],
             ts[ts.model.isin(["ETS", "SARIMA"])], base[base.model.isin(["ETS", "SARIMA"]) & base.Company.isin(c10)]]
    df = pd.concat(parts, ignore_index=True)
    mem = df[df.model.isin(["Ridge", "Gradient Boosting", "ETS", "SARIMA"])].copy(); mem["l"] = np.log1p(mem.yhat)
    cnt = mem.groupby(KEY).model.nunique()
    assert (cnt == 4).all(), "every forecast needs all four members"
    ens = mem.groupby(KEY).agg(y=("y", "first"), l=("l", "mean")).reset_index()
    ens["yhat"] = np.expm1(ens.l); ens["model"] = AVG
    return pd.concat([df, ens[df.columns]], ignore_index=True), c10


def compare():
    preds, c10 = assemble()
    preds.round(3).to_csv(OUT / "predictions20.csv", index=False)
    base = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    ad = pd.read_csv(ROOT / "results/optimization/adopted_predictions.csv")
    ad = ad[ad.model == "Average of 4 (wide-pool Ridge)"]
    rows = []
    for group, comps in (("first 10", c10), ("extra 10", [c for c in preds.Company.unique() if c not in c10]), ("all 20", list(preds.Company.unique()))):
        for task in ("1-step", "12-step"):
            for model in ("Naive", "Ridge", AVG):
                x = preds[(preds.model == model) & (preds.task == task) & preds.Company.isin(comps)]
                rows.append({"group": group, "task": task, "model": model, "sMAPE": float(O.smape_rows(x.y.to_numpy(), x.yhat.to_numpy()).mean()), "MAE": float(np.abs(x.y - x.yhat).mean())})
    scores = pd.DataFrame(rows)
    scores.round(3).to_csv(OUT / "scores20.csv", index=False)
    # does training on 20 help the first ten?  (paired, same companies and months)
    pv = []
    for model in ("Ridge", AVG):
        v = preds[(preds.model == model) & preds.Company.isin(c10)]
        for task in ("1-step", "12-step"):
            r = {"model": model, "task": task}
            r.update({f"vs_phase3_{k}": val for k, val in O.paired_vs_baseline(v, base[base.model == model], task).items() if k in ("delta_sMAPE", "ci_low", "ci_high", "folds_better")})
            if model == AVG:
                r.update({f"vs_adopted_{k}": val for k, val in O.paired_vs_baseline(v, ad, task).items() if k in ("delta_sMAPE", "ci_low", "ci_high", "folds_better")})
            pv.append(r)
    paired = pd.DataFrame(pv)
    paired.round(3).to_csv(OUT / "first10_paired.csv", index=False)
    return scores, paired


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--fold", required=True); r.add_argument("--part", choices=["pooled", "ts"], required=True)
    sub.add_parser("compare")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.fold, a.part)
    else:
        pd.set_option("display.width", 220)
        s, p = compare(); print(s.round(2).to_string()); print(p.round(2).to_string())
