"""Phase 9b tests: the FY2010-FY2019 history only lengthens training; it never touches the test years."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import history as H  # noqa: E402
from src import models as M  # noqa: E402
from src import panels as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = P.load_config(str(ROOT / "config.yaml"))
CT = pd.read_csv(ROOT / CFG["data"]["panel_dir"] / "company_panel.csv")
CT = CT[CT.level == "company_total"]
COMPS, MONTHS0, Y0 = M.get_series(CT, CFG)
LCOMPS, LMONTHS, LY, OFF = H.long_series(CFG, CT)
FOLD1 = CFG["folds"][0]


def test_long_series_has_192_consecutive_months_and_no_gap_before_fy2020():
    assert len(LMONTHS) == 192 and OFF == 120
    assert LMONTHS == [str(p) for p in pd.period_range("2009-10", "2025-09", freq="M")]
    assert LMONTHS[OFF] == "2019-10" and LMONTHS[OFF - 1] == "2019-09"


def test_fy2020_onward_is_identical_to_the_phase_3_series():
    for c in COMPS:
        assert np.array_equal(LY[c][OFF:], Y0[c]), c
        assert (LY[c] >= 0).all()


def test_starting_in_fy2020_gives_the_phase_3_setup():
    comps, months, Y, off = H.long_series(CFG, CT, start="2019-10")
    assert off == 0 and months == MONTHS0
    assert all(np.array_equal(Y[c], Y0[c]) for c in comps)


def test_company_renames_are_merged_before_fy2020():
    old = H.old_company_totals(CFG)
    assert LY["Infosys"][:12].sum() > 50_000          # filed as "Infosys Technologies" until 2011
    assert LY["Capgemini America"][36:48].sum() > 40_000            # FY2013: iGate filings count toward Capgemini America
    assert LY["Tech Mahindra"][:24].sum() > 1_000     # Satyam
    assert set(old.Company) <= set(COMPS)


def test_fold_bounds_shift_with_the_offset():
    assert M.fold_bounds(FOLD1) == (36, 36, 48)
    assert M.fold_bounds(FOLD1, OFF) == (36 + OFF, 36 + OFF, 48 + OFF)


def test_twelve_step_forecasts_ignore_test_year_data_with_long_history():
    t_end = M.fold_bounds(FOLD1, OFF)[0]
    Yp = {c: LY[c].copy() for c in LCOMPS}
    rng = np.random.default_rng(3)
    for c in Yp:
        Yp[c][t_end:] = Yp[c][t_end:] * rng.uniform(0, 20) + 11
    a = M.run_fold(LY, LCOMPS, LMONTHS, FOLD1, models=["Ridge"], offset=OFF)
    b = M.run_fold(Yp, LCOMPS, LMONTHS, FOLD1, models=["Ridge"], offset=OFF)
    pick = lambda d: d[(d.model == "Ridge") & (d.task == "12-step")].sort_values(["Company", "Month"]).yhat.to_numpy()
    assert np.allclose(pick(a), pick(b))
    one = lambda d: d[(d.model == "Ridge") & (d.task == "1-step")].sort_values(["Company", "Month"]).yhat.to_numpy()
    assert not np.allclose(one(a), one(b))             # next-month forecasts DO use the actuals of earlier test months


def test_saved_comparison_reproduces_phase_3_for_start_fy2020():
    d = pd.read_csv(ROOT / "results/history/history_compare.csv")
    assert {2010, 2013, 2016, 2020} <= set(d.start_fy)
    base = d[(d.start_fy == 2020)]
    assert (base.vs_phase3_delta_sMAPE.abs() < 1e-6).all()
