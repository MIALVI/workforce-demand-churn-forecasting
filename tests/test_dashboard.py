"""Checks for Phase 8 (dashboard): data loads, headline numbers match the saved results, every page runs without an error."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard import data as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "dashboard" / "app.py")
D10 = D.load()


def test_headline_matches_saved_results():
    h = D.headline(D10)
    assert round(h["q_2025"]) == 12894 and round(h["q_2026"]) == 5730 and round(h["fy2025_total"]) == 52250
    assert h["recovers_total"] > h["persists_total"] and abs(h["q_change_pct"] + 55.6) < 0.5
    assert h["best_smape"] < h["naive_smape"]
    assert h["best_model"] == D.ADOPTED and 28 < h["best_smape"] < 29.5         # Phase 9 model: 28.7% next-month sMAPE


def test_every_company_has_history_forecasts_and_a_scenario():
    assert len(D.companies(D10)) == 10
    for c in D.companies(D10):
        h = D.history_for(D10, c)
        assert (h.role == "window").sum() == 72 and (h.role == "stress_2026").sum() == 3
        assert len(D.stress_for(D10, c)) == 3 and len(D.test_predictions(D10, c, "Ridge")) == 36
        assert len(D.yearly_for(D10, c)) == 12            # 3 test years x (adopted, average of 4, Ridge, Naive)
        assert len(D.test_predictions(D10, c, D.ADOPTED)) == 36


def test_calls_cover_nine_stacks_with_valid_labels():
    c = D10["calls"]
    assert len(c) == 9 and set(c.call) <= {"Declining", "Stable", "Rising", "Uncertain"}
    assert ((D10["exposure"][["Declining", "Stable", "Rising", "Uncertain"]].sum(axis=1) - 1).abs() < 0.01).all()


@pytest.mark.parametrize("page", ["Overview", "Company forecast", "Month, quarter or year?", "Stack calls (Target B)", "Client risk (churn proxy)", "How to read this"])
def test_each_page_runs_without_error(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title and at.title[0].value


def test_company_page_works_for_every_company_and_model():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Company forecast").run()
    for c in D.companies(D10):
        at.selectbox[0].set_value(c).run()
        assert not at.exception, (c, [e.value for e in at.exception])
    for m in D.NEXT_MONTH_MODELS:
        at.main.radio[0].set_value(m).run()
        assert not at.exception


def test_horizon_errors_match_the_saved_adopted_summary_and_fall_with_the_level():
    e = D.horizon_errors(D10)
    s = D10["adopted_summary"].set_index("model").loc[D.ADOPTED]
    a = e[e.model == D.ADOPTED].set_index("level").error
    assert abs(a[D.LEVELS[0]] - s["planning_monthly_sMAPE"]) < 0.05 and abs(a[D.LEVELS[1]] - s["planning_quarterly_sMAPE"]) < 0.05
    assert abs(a[D.LEVELS[2]] - s["planning_yearly_sMAPE_per_company"]) < 0.05 and abs(a[D.LEVELS[3]] - s["planning_yearly_portfolio_error_%"]) < 0.05
    assert a[D.LEVELS[0]] > a[D.LEVELS[1]] > a[D.LEVELS[2]]
    assert set(e.model) == set(D.HORIZON_MODELS) and e.error.notna().all()


def test_horizon_errors_work_for_every_company():
    for c in D.companies(D10):
        e = D.horizon_errors(D10, c)
        assert set(e.level.astype(str)) == set(D.LEVELS[:3]) and len(e) == 3 * len(D.HORIZON_MODELS) and e.error.notna().all()


def test_horizon_page_works_for_every_company_and_model_choice():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Month, quarter or year?").run()
    assert not at.exception
    for c in ["All ten companies"] + D.companies(D10):
        at.selectbox[0].set_value(c).run()
        assert not at.exception, (c, [x.value for x in at.exception])
    at.multiselect[0].set_value(D.HORIZON_MODELS).run()
    assert not at.exception
    at.multiselect[0].set_value([]).run()
    assert not at.exception


def test_range_helpers_match_the_saved_ranges():
    cov = D.range_coverage(D10)
    assert list(cov.level) == D.RANGE_LEVELS and cov.coverage.between(0.70, 0.95).all() and (cov.n == [360, 120, 30]).all()
    size = {"Month": 36, "Quarter": 12, "Year": 3}
    for c in D.companies(D10):
        for lvl in D.RANGE_LEVELS:
            r = D.range_rows(D10, c, lvl)
            assert len(r) == size[lvl] and r.label.is_unique, (c, lvl)
            assert (r.lower <= r.yhat + 1e-6).all() and (r.upper >= r.yhat - 1e-6).all()


def test_planning_table_lists_the_current_way_and_every_phase_9f_idea():
    t = D.planning_tried(D10)
    ways = set(t["Way of getting the quarter / year"])
    assert {"Summed adopted average", "Direct Ridge (wide pool)", "Top-down (total of adopted average)", "Average of 4 with direct Ridge"} <= ways
    cur = t[t["Way of getting the quarter / year"] == "Summed adopted average"].iloc[0]
    s = D10["adopted_summary"].set_index("model").loc[D.ADOPTED]
    assert abs(cur["Quarter, each company (sMAPE %)"] - s["planning_quarterly_sMAPE"]) < 0.05
    assert abs(cur["Year, each company (sMAPE %)"] - s["planning_yearly_sMAPE_per_company"]) < 0.05
    assert t.notna().all().all()


def test_range_section_works_for_every_company_and_level():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Month, quarter or year?").run()
    assert not at.exception
    for c in D.companies(D10):
        at.selectbox[0].set_value(c).run()
        for lvl in D.RANGE_LEVELS:
            at.main.radio[0].set_value(lvl).run()
            assert not at.exception, (c, lvl, [x.value for x in at.exception])
