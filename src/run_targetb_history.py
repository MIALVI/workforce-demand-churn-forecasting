"""Phase 9g runner (Target B with a longer training history).

  python -m src.run_targetb_history run --start-fy 2013      one start per call (route a + route b, 27 labels)
  python -m src.run_targetb_history dense --start-fy 2013    route b at 25 monthly origins (supporting check)
  python -m src.run_targetb_history compare                  score every saved start side by side
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import panels as P
from . import targetb as T
from . import targetb_history as H

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/targetb_history"
STARTS = [2020, 2016, 2013, 2010]


def run(start_fy):
    cfg = P.load_config(ROOT / "config.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    d, lab = H.run_start(cfg, start_fy)
    d.round(4).to_csv(OUT / f"predictions_start{start_fy}.csv", index=False)
    s = T.score_labels(d)
    s.round(4).to_csv(OUT / f"scores_start{start_fy}.csv", index=False)
    print(f"start FY{start_fy}: {len(d)} rows in {time.time() - t:.0f}s"); print(s.round(3).to_string(index=False))


def dense(start_fy):
    cfg = P.load_config(ROOT / "config.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    d = H.run_dense(cfg, start_fy)
    s = T.score_labels(d)
    s.round(4).to_csv(OUT / f"dense_start{start_fy}.csv", index=False)
    print(f"dense start FY{start_fy}: {len(d)} rows in {time.time() - t:.0f}s"); print(s.round(3).to_string(index=False))


def combined(d, model_a=T.M.ENSEMBLE, model_b="Logistic regression"):
    a, b = d[d.model == model_a], d[d.model == model_b]
    return T.combine_routes(a, b, model_a, model_b)


def compare():
    rows, agree = [], []
    for fy in STARTS:
        f = OUT / f"predictions_start{fy}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        s = T.score_labels(d).assign(start=f"FY{fy}", n_train_labels_last_fold=int(d[d.fold == "fold3"].n_train.dropna().max()) if d.n_train.notna().any() else np.nan)
        rows.append(s)
        c = combined(d)
        firm = c[c.call != "Uncertain"]
        dec_call = firm[firm.call == "Declining"]
        agree.append({"start": f"FY{fy}", "both_routes_agree": int(c.agree.sum()), "of": len(c),
                      "accuracy_when_agree": float((firm.call == firm.label).mean()) if len(firm) else np.nan,
                      "declining_calls": len(dec_call), "declining_calls_right": int((dec_call.label == "Declining").sum())})
    out = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(OUT / "compare_starts.csv", index=False)
    ag = pd.DataFrame(agree); ag.round(4).to_csv(OUT / "compare_agreement.csv", index=False)
    dn = []
    for fy in STARTS:
        f = OUT / f"dense_start{fy}.csv"
        if f.exists():
            dn.append(pd.read_csv(f).assign(start=f"FY{fy}"))
    if dn:
        pd.concat(dn).round(4).to_csv(OUT / "compare_dense.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(out.pivot_table(index="model", columns="start", values="accuracy").round(3).to_string())
    print(out.pivot_table(index="model", columns="start", values="macro_F1").round(3).to_string())
    print(ag.round(2).to_string(index=False))
    return out, ag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "dense", "compare"])
    ap.add_argument("--start-fy", type=int, default=2010)
    a = ap.parse_args()
    {"run": lambda: run(a.start_fy), "dense": lambda: dense(a.start_fy), "compare": compare}[a.cmd]()


if __name__ == "__main__":
    main()
