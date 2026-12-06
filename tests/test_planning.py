"""Phase 9f tests: direct quarter/year models, top-down split, forecast ranges and the new feature sets.

Same pattern as the other phases: change ONLY data that must not matter, then assert the output did not move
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
from src import planning as PL  # noqa: E402
from src import run_optimize as RO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = P.load_config(str(ROOT / "config.yaml"))
E = O.build_entities(CFG)
FOLD1 = CFG["folds"][0]
COMPS = [c["name"] for c in CFG["top10"]]
ADOPTED = pd.read_csv(ROOT / "results/optimization/adopted_predictions.csv")
PLAN = ROOT / "results/planning"


def perturbed(E, after):
    """Same employers, every array changed from month index `after` on (nothing is edited in place)."""
    POS, FIL, NEW, LV, MKT = E.POS.copy(), E.FIL.copy(), E.NEW.copy(), E.LV.copy(), E.MKT.copy()
    mult = np.random.default_rng(1).uniform(0, 20, (E.n, 1))
    POS[:, after:] = POS[:, after:] * mult + 7; FIL[:, after:] += 5; NEW[:, after:] += 3; LV[:, :, after:] += 2; MKT[after:] *= 3
    return O.Entities(E.names, POS, FIL, NEW, LV, MKT)


# ---------------------------------------------------------------- direct quarterly / yearly models
def test_direct_training_windows_end_before_the_test_year():
    for fold in CFG["folds"]:
        t_end = M.fold_bounds(fold)[0]
        pool = O.pool_for_fold(E, t_end, 300)
        for level, period, h0, L in PL.WINDOWS:
            X, C, y, t = PL.build_train_window(E, pool, h0, L, t_end)
            assert t.max() < t_end and len(X) == len(C) == len(y) == len(t) and np.isfinite(X).all()


def test_window_features_use_only_months_up_to_the_origin():
    o = 40
    P2 = perturbed(E, o + 1)
    idx = np.arange(0, 60)
    for level, period, h0, L in PL.WINDOWS:
        assert np.array_equal(PL.x_window(E, idx, o, h0, L), PL.x_window(P2, idx, o, h0, L)), (level, period)


def test_direct_forecasts_ignore_the_test_year_but_the_actuals_follow_it():
    t_end = M.fold_bounds(FOLD1)[0]
    a = PL.direct_fold(E, CFG, FOLD1, pool_n=300)
    b = PL.direct_fold(perturbed(E, t_end), CFG, FOLD1, pool_n=300)
    assert np.allclose(a.yhat, b.yhat, rtol=1e-9)
    assert not np.allclose(a.y, b.y)                       # the test-year actuals did change, so the check is not empty
    assert len(a) == 10 * 5 and set(a.level) == {"quarter", "year"}


def test_direct_actuals_are_the_true_quarter_and_year_sums():
    a = PL.direct_fold(E, CFG, FOLD1, pool_n=300)
    t_end = M.fold_bounds(FOLD1)[0]
    i = COMPS.index("Wipro")
    for r in a[a.Company == "Wipro"].itertuples():
        lo, n = {1: (0, 3), 2: (3, 3), 3: (6, 3), 4: (9, 3)}.get(r.period, (0, 12)) if r.level == "quarter" else (0, 12)
        assert r.y == E.POS[i, t_end + lo:t_end + lo + n].sum()


# ---------------------------------------------------------------- summing, blending, top-down
def test_summed_quarters_add_up_to_the_year_and_match_a_manual_sum():
    s = PL.summed(ADOPTED, RO.ADOPT_NAME)
    q, y = s[s.level == "quarter"], s[s.level == "year"]
    assert q.groupby(["Company", "fold"]).period.nunique().eq(4).all() and len(y) == 30
    tot = q.groupby(["Company", "fold"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index().merge(y, on=["Company", "fold"], suffixes=("_q", "_y"))
    assert np.allclose(tot.y_q, tot.y_y) and np.allclose(tot.yhat_q, tot.yhat_y)
    d = ADOPTED[(ADOPTED.task == "12-step") & (ADOPTED.model == RO.ADOPT_NAME) & (ADOPTED.Company == "Infosys") & (ADOPTED.fold == "fold2")]
    assert abs(y[(y.Company == "Infosys") & (y.fold == "fold2")].yhat.iloc[0] - d.yhat.sum()) < 1e-6


def test_log_mean_of_identical_tables_is_that_table_and_blend_is_in_between():
    s = PL.summed(ADOPTED, RO.ADOPT_NAME)
    assert np.allclose(PL.log_mean([s, s, s], "x").yhat, s.yhat)
    r = PL.summed(ADOPTED, "Ridge (wide pool)")
    b = PL.log_blend(s, r, "b")
    lo, hi = np.minimum(s.yhat.to_numpy(), r.yhat.to_numpy()), np.maximum(s.yhat.to_numpy(), r.yhat.to_numpy())
    assert ((b.yhat >= lo - 1e-6) & (b.yhat <= hi + 1e-6)).all()


def test_top_down_keeps_the_total_and_uses_training_shares_only():
    s = PL.summed(ADOPTED, RO.ADOPT_NAME)
    td = PL.top_down(s, E, CFG, "td")
    k = ["fold", "level", "period"]
    assert np.allclose(s.groupby(k).yhat.sum().to_numpy(), td.groupby(k).yhat.sum().to_numpy())
    for f in CFG["folds"]:
        t_end = M.fold_bounds(f)[0]
        sh = PL.hist_shares(E, t_end)
        assert abs(sh.sum() - 1) < 1e-12 and (sh > 0).all()
        assert np.array_equal(sh, PL.hist_shares(perturbed(E, t_end), t_end))     # nothing from the test year
    mix = PL.top_down(s, E, CFG, "mix", mix=0.5)
    assert np.allclose(mix.yhat, 0.5 * td.yhat.to_numpy() + 0.5 * s.yhat.to_numpy())


# ---------------------------------------------------------------- forecast ranges
def _toy(res_by_fold):
    rows = []
    for f, res in res_by_fold.items():
        for i, r in enumerate(res):
            rows.append(("A", f, 2020, "year", 1, "m", float(np.expm1(np.log1p(1000.0) + r)), 1000.0))
    return pd.DataFrame(rows, columns=PL.KEY + ["model", "y", "yhat"])


def test_ranges_use_only_earlier_folds():
    base = {"f0": [-0.3, -0.1, 0.0, 0.1, 0.3], "f1": [0.0, 0.1, -0.1, 0.2, -0.2], "f2": [0.05, -0.05, 0.1, -0.1, 0.0]}
    r1 = PL.ranges(_toy(base), ["f0", "f1", "f2"])
    changed = dict(base, f2=[5.0, -5.0, 5.0, -5.0, 5.0])                  # only the LAST fold's own errors change
    r2 = PL.ranges(_toy(changed), ["f0", "f1", "f2"])
    assert set(r1.fold) == {"f1", "f2"}                                    # the first fold gets no range
    for f in ("f1", "f2"):
        a, b = r1[r1.fold == f], r2[r2.fold == f]
        assert np.allclose(a.lower, b.lower) and np.allclose(a.upper, b.upper)
    changed0 = dict(base, f0=[-1.0, -0.5, 0.0, 0.5, 1.0])                 # an earlier fold's errors change, so its ranges must move
    r3 = PL.ranges(_toy(changed0), ["f0", "f1", "f2"])
    assert not np.allclose(r1[r1.fold == "f1"].upper, r3[r3.fold == "f1"].upper)


def test_range_covered_flag_matches_the_bounds():
    r = PL.ranges(_toy({"f0": [-0.2, 0.0, 0.2, 0.4, -0.4], "f1": [0.0, 0.1, 5.0, -5.0, 0.05]}), ["f0", "f1"])
    assert (r.covered == ((r.y >= r.lower) & (r.y <= r.upper))).all()
    assert (r.lower < r.yhat).all() and (r.upper > r.yhat).all()
    assert r.covered.sum() == 3 and (~r.covered).sum() == 2


# ---------------------------------------------------------------- calendar / COVID / year-on-year feature sets
def test_new_feature_sets_only_add_columns_and_never_change_the_default_ones():
    idx = np.arange(0, 40)
    base = O.x_at(E, idx, 40, 3, "none")
    for ex, extra_cols in (("cal", 12), ("covid", 2), ("yoy", 2), ("calcovidyoy", 16)):
        X = O.x_at(E, idx, 40, 3, ex)
        assert X.shape == (40, 8 + extra_cols) and np.array_equal(X[:, :8], base), ex
    assert np.allclose(O.x_at(E, idx, 40, 3, "cal")[:, 8:].sum(1), 1.0)           # exactly one fiscal-month dummy is on


def test_new_feature_sets_use_only_months_up_to_the_origin():
    for o in (20, 40, 60):
        P2 = perturbed(E, o + 1)
        idx = np.arange(0, 80)
        for ex in O.CAL_EXTRAS:
            assert np.array_equal(O.x_at(E, idx, o, 3, ex), O.x_at(P2, idx, o, 3, ex)), (ex, o)


def test_covid_flags_mark_only_rows_whose_inputs_touch_march_to_september_2020():
    idx = np.arange(0, 3)

    def flags(o, h):
        return tuple(float(v) for v in O.x_at(E, idx, o, h, "covid")[0, 8:])
    assert flags(11, 1) == (1.0, 0.0)        # trailing year [0..11] holds the COVID months; the target's same month last year (index 0) does not
    assert flags(15, 1) == (1.0, 0.0)        # same month last year is index 4 (Feb 2020), just before the shock
    assert flags(16, 1) == (1.0, 1.0)        # same month last year is index 5 (Mar 2020)
    assert flags(22, 1) == (1.0, 1.0)        # trailing year [11..22] still holds Sep 2020; same month last year is index 11
    assert flags(23, 1) == (0.0, 0.0)        # both inputs are clear of March-September 2020
    for fold in CFG["folds"]:                # every test-fold origin is clear of both flags, so they only describe training rows
        o = M.fold_bounds(fold)[0] - 1
        assert all(flags(o, h) == (0.0, 0.0) for h in range(1, 13)), fold


# ---------------------------------------------------------------- saved results are consistent
def test_saved_features_none_equals_the_adopted_model_and_no_feature_set_is_adopted():
    f = pd.read_csv(PLAN / "features_compare.csv")
    s = pd.read_csv(ROOT / "results/optimization/adopted_summary.csv").set_index("model").loc[RO.ADOPT_NAME]
    n = f[(f.features == "none") & (f.folds == "select")].iloc[0]
    assert abs(n.next_month_sMAPE - s.next_month_sMAPE) < 0.01 and abs(n.plan_monthly_sMAPE - s.planning_monthly_sMAPE) < 0.01
    sel = f[(f.folds == "select") & (f.features != "none")]
    assert not ((sel.next_month_ci_high < 0) & (sel.next_month_folds_better >= 2)).any()      # the adoption rule is not met by any set


def test_saved_level_results_match_the_adopted_summary():
    l = pd.read_csv(PLAN / "levels_compare.csv")
    s = pd.read_csv(ROOT / "results/optimization/adopted_summary.csv").set_index("model").loc[RO.ADOPT_NAME]
    a = l[(l.model == "Summed adopted average") & l.folds.str.startswith("select")].set_index("level")
    assert abs(a.loc["quarter", "sMAPE"] - s.planning_quarterly_sMAPE) < 0.01
    assert abs(a.loc["year", "sMAPE"] - s.planning_yearly_sMAPE_per_company) < 0.01
    assert abs(a.loc["year", "total_error_%"] - s["planning_yearly_portfolio_error_%"]) < 0.01
    sel = l[l.folds.str.startswith("select")].set_index(["model", "level"]).sMAPE
    for m in ("Direct Ridge (wide pool)", "Top-down (total of adopted average)"):
        assert sel[(m, "quarter")] > sel[("Summed adopted average", "quarter")] and sel[(m, "year")] > sel[("Summed adopted average", "year")]


def test_saved_ranges_are_sane():
    r = pd.read_csv(PLAN / "ranges.csv")
    assert set(r.fold) == {"fold1", "fold2", "fold3"} and set(r.level) == {"month", "quarter", "year"}
    assert (r.lower <= r.yhat + 1e-6).all() and (r.upper >= r.yhat - 1e-6).all() and (r.covered == ((r.y >= r.lower) & (r.y <= r.upper))).all()
    cov = r.groupby("level").covered.mean()
    assert ((cov > 0.70) & (cov < 0.95)).all(), cov
    assert len(r[r.level == "year"]) == 30 and len(r[r.level == "quarter"]) == 120 and len(r[r.level == "month"]) == 360
