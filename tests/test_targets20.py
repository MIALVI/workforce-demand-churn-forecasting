"""Phase 9c tests: forecasting 20 companies follows the same rules as the first ten."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import models as M  # noqa: E402
from src import more_targets as T  # noqa: E402
from src import panels as P  # noqa: E402
from src import run_targets20 as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = P.load_config(str(ROOT / "config.yaml"))
CT = pd.read_csv(ROOT / CFG["data"]["panel_dir"] / "company_panel.csv")
CT = CT[CT.level == "company_total"]
ALL20, MONTHS, Y, C10, NEW = T.series20(CFG, CT)
FOLD1 = CFG["folds"][0]


def test_twenty_distinct_companies_and_first_ten_series_are_unchanged():
    assert len(ALL20) == 20 and len(set(ALL20)) == 20 and C10 == [c["name"] for c in CFG["top10"]]
    _, _, Y0 = M.get_series(CT, CFG)
    assert all(np.array_equal(Y[c], Y0[c]) for c in C10)
    assert all(len(Y[c]) == 72 and (Y[c] >= 0).all() for c in ALL20)


def test_no_client_key_belongs_to_two_companies():
    keys = pd.read_csv(ROOT / CFG["data"]["monthly_file"], usecols=["Client Key"])["Client Key"].astype(str).unique()
    pats = [(c["name"], re.compile(c["pattern"])) for c in CFG["top10"] + CFG["extra_targets"]]
    clash = [k for k in keys if sum(bool(p.search(k)) for _, p in pats) > 1]
    assert not clash, clash[:5]


def test_extra_companies_were_active_in_the_training_years():
    for c in NEW:
        assert Y[c][:36].sum() >= 1000, c            # chosen on FY2020-FY2022 positions only


def test_pooled_twelve_step_forecasts_ignore_test_year_data_for_20_companies():
    t_end = M.fold_bounds(FOLD1)[0]
    Yp = {c: Y[c].copy() for c in ALL20}
    rng = np.random.default_rng(5)
    for c in Yp:
        Yp[c][t_end:] = Yp[c][t_end:] * rng.uniform(0, 20) + 9
    a = M.run_fold(Y, ALL20, MONTHS, FOLD1, models=["Ridge"])
    b = M.run_fold(Yp, ALL20, MONTHS, FOLD1, models=["Ridge"])
    pick = lambda d: d[(d.model == "Ridge") & (d.task == "12-step")].sort_values(["Company", "Month"]).yhat.to_numpy()
    assert len(pick(a)) == 20 * 12 and np.allclose(pick(a), pick(b))


def test_saved_forecasts_are_complete_and_the_average_has_four_members():
    p = pd.read_csv(ROOT / "results/targets20/predictions20.csv")
    avg = p[p.model == M.ENSEMBLE]
    one = avg[avg.task == "1-step"]
    assert len(one) == 20 * 36 and len(avg[avg.task == "12-step"]) == 20 * 36
    mem = p[p.model.isin(["Ridge", "Gradient Boosting", "ETS", "SARIMA"])]
    assert (mem.groupby(R.KEY).model.nunique() == 4).all()
