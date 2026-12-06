"""Phase 9 tests: the optimisation experiments follow the same no-leakage rules as Phases 3-4.

Pattern used throughout: change ONLY data that must not matter, then assert the output did not move
(and, where it should matter, that it did).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import models as M  # noqa: E402
from src import optimize as O  # noqa: E402
from src import panels as P  # noqa: E402
from src import run_optimize as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = P.load_config(str(ROOT / "config.yaml"))
E = O.build_entities(CFG)
FOLD1 = CFG["folds"][0]
COMPS = [c["name"] for c in CFG["top10"]]


def perturbed(E, after):
    """Same employers, but every array changed from month index `after` on (arrays are never edited in place)."""
    POS, FIL, NEW, LV, MKT = E.POS.copy(), E.FIL.copy(), E.NEW.copy(), E.LV.copy(), E.MKT.copy()
    mult = np.random.default_rng(1).uniform(0, 20, (E.n, 1))      # different for every employer, so rankings change too
    POS[:, after:] = POS[:, after:] * mult + 7; FIL[:, after:] += 5; NEW[:, after:] += 3; LV[:, :, after:] += 2; MKT[after:] *= 3
    return O.Entities(E.names, POS, FIL, NEW, LV, MKT)


def test_ten_consultancies_come_first_and_pool_always_contains_them():
    assert E.names[:10] == COMPS
    for n in (10, 30, 300, 3000):
        pool = O.pool_for_fold(E, 36, n)
        assert list(pool[:10]) == list(range(10)) and len(pool) == n and len(set(pool)) == n


def test_baseline_settings_reproduce_the_saved_phase3_forecasts():
    """pool=10, no extras must give the Phase 3 Ridge forecasts (so every variant is compared on equal terms)."""
    v = O.run_fold(E, CFG, FOLD1, 10, "none", ["Ridge"])
    b = pd.read_csv(ROOT / "results/phase3/predictions.csv")
    key = ["Company", "Month", "fold", "task", "horizon", "model"]
    m = v.merge(b[b.fold == "fold1"][key + ["yhat"]], on=key, suffixes=("_v", "_b"))
    assert len(m) == len(v) == 240
    assert np.abs(m.yhat_v - m.yhat_b).max() < 1e-3        # saved file is rounded to 3 decimals


def test_features_at_an_origin_ignore_every_later_month():
    for extra in O.EXTRAS:
        for o, h in ((35, 1), (35, 12), (47, 6), (59, 1)):
            E2 = perturbed(E, o + 1)
            idx = np.arange(0, 400)
            a, b = O.x_at(E, idx, o, h, extra), O.x_at(E2, idx, o, h, extra)
            assert np.array_equal(a, b), (extra, o, h)


def test_features_do_use_the_months_up_to_the_origin():
    """The perturbation test above is only meaningful if changing an earlier month does change the features."""
    for extra in O.EXTRAS:
        E2 = perturbed(E, 30)
        a, b = O.x_at(E, np.arange(50), 35, 1, extra), O.x_at(E2, np.arange(50), 35, 1, extra)
        assert not np.array_equal(a, b), extra


def test_pool_ranking_uses_training_months_only():
    t_end = 36
    E2 = perturbed(E, t_end)
    for n in (30, 300, 1000):
        assert np.array_equal(O.pool_for_fold(E, t_end, n), O.pool_for_fold(E2, t_end, n))


def test_training_rows_stop_before_the_test_year_and_only_target_later_months():
    for fold in CFG["folds"]:
        t_end = M.fold_bounds(fold)[0]
        pool = O.pool_for_fold(E, t_end, 300)
        for h in (1, 6, 12):
            for extra in ("none", "both", "mktseason"):
                X, C, y, t = O.build_train(E, pool, h, t_end, extra)
                assert t.max() < t_end and t.min() >= 11 + h
                assert len(X) == len(C) == len(y) == len(t)


def test_twelve_step_forecasts_do_not_depend_on_test_year_data():
    """Forecasts made at the end of the training year must not move when the test year's actuals change."""
    t_end, te0, _ = M.fold_bounds(FOLD1)
    E2 = perturbed(E, te0)
    a = O.run_fold(E, CFG, FOLD1, 100, "both", ["Ridge"])
    b = O.run_fold(E2, CFG, FOLD1, 100, "both", ["Ridge"])
    a12, b12 = a[a.task == "12-step"].reset_index(drop=True), b[b.task == "12-step"].reset_index(drop=True)
    assert np.allclose(a12.yhat.to_numpy(), b12.yhat.to_numpy())
    assert not np.allclose(a12.y.to_numpy(), b12.y.to_numpy())     # the actuals really were different


def test_one_step_forecast_for_the_first_test_month_uses_only_training_months():
    t_end, te0, _ = M.fold_bounds(FOLD1)
    E2 = perturbed(E, te0 + 1)         # change everything after the first test month
    a = O.run_fold(E, CFG, FOLD1, 30, "phase1", ["Ridge"])
    b = O.run_fold(E2, CFG, FOLD1, 30, "phase1", ["Ridge"])
    first = a[(a.task == "1-step")].Month.min()
    ka = a[(a.task == "1-step") & (a.Month == first)].sort_values("Company").yhat.to_numpy()
    kb = b[(b.task == "1-step") & (b.Month == first)].sort_values("Company").yhat.to_numpy()
    assert np.allclose(ka, kb) and first == "2022-10"


def test_ensemble_is_the_log_mean_of_its_four_members():
    base = pd.read_csv(ROOT / "results/baseline/predictions.csv")
    v = O.run_fold(E, CFG, FOLD1, 30, "none", ["Ridge"])
    ens = O.add_ensemble(v, base, "Ridge")
    key = ["Company", "Month", "fold", "task", "horizon"]
    ridge = v[v.model == "Ridge"].set_index(key).yhat
    parts = [ridge] + [base[base.model == m].set_index(key).yhat.reindex(ridge.index) for m in ("Gradient Boosting", "ETS", "SARIMA")]
    expect = np.expm1(np.mean([np.log1p(p) for p in parts], axis=0))
    got = ens.set_index(key).yhat.reindex(ridge.index).to_numpy()
    assert len(ens) == len(v) and np.allclose(got, expect)


def test_adopted_outputs_are_complete():
    p = pd.read_csv(ROOT / "results/optimization/adopted_predictions.csv")
    assert set(p.model) == {"Ridge (wide pool)", R.ADOPT_NAME}
    for model, g in p.groupby("model"):
        assert g.Company.nunique() == 10 and g.fold.nunique() == 3
        assert (g.task == "1-step").sum() == 360 and (g.task == "12-step").sum() == 360
    assert (p.yhat >= 0).all() and p.yhat.notna().all()
    s = pd.read_csv(ROOT / "results/optimization/adopted_summary.csv").set_index("model")
    assert s.loc[R.ADOPT_NAME, "next_month_sMAPE"] < s.loc[R.AVG, "next_month_sMAPE"]
    assert s.loc[R.ADOPT_NAME, "planning_monthly_sMAPE"] < s.loc[R.AVG, "planning_monthly_sMAPE"]
