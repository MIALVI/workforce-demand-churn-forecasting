"""Phase 9g tests: Target B trained on a longer history (FY2010-FY2025).

Same pattern as the other phases: change ONLY data that must not matter, then assert the output did not move.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import panels as P  # noqa: E402
from src import targetb as T  # noqa: E402
from src import targetb_history as H  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = P.load_config(str(ROOT / "config.yaml"))
OUT = ROOT / "results/targetb_history"
LONG = H.long_stack_series(CFG, 2010)
SHORT = H.long_stack_series(CFG, 2020)


def test_long_series_has_192_complete_months_ending_sep_2025():
    groups, months, Y, total, off = LONG
    assert len(months) == 192 and months[0] == "2009-10" and months[-1] == "2025-09"
    assert months == [str(p) for p in pd.period_range("2009-10", "2025-09", freq="M")]
    assert off == 120 and months[off] == "2019-10"
    assert all(len(v) == 192 and (v >= 0).all() for v in Y.values())
    assert T.EXCLUDE not in groups


def test_fy2020_start_has_the_phase_6_window():
    groups, months, Y, total, off = SHORT
    assert off == 0 and len(months) == 72 and months[0] == "2019-10"
    assert groups == LONG[0]


def test_last_72_months_of_the_long_series_equal_the_fy2020_series():
    for g in SHORT[0]:
        assert np.allclose(LONG[2][g][120:], SHORT[2][g])
    assert np.allclose(LONG[3][120:], SHORT[3])


def test_shifted_origins_keep_the_phase_6_test_months():
    o = H.shifted_origins(120)
    assert o == {"fold1": 155, "fold2": 167, "fold3": 179}
    assert LONG[1][o["fold1"]] == "2022-09" and LONG[1][o["fold3"]] == "2024-09"


def test_classifier_training_rows_and_features_ignore_data_after_the_test_origin():
    groups, months, Y, total, off = LONG
    o = H.shifted_origins(off)["fold2"]
    X0, y0 = T.build_b_train(Y, groups, total, o)
    F0 = T.feats_b(Y, groups, total, o)
    Y2 = {g: v.copy() for g, v in Y.items()}
    for v in Y2.values():
        v[o + 1:] = v[o + 1:] * 7 + 500        # change everything after the test origin
    t2 = total.copy(); t2[o + 1:] = t2[o + 1:] * 7 + 5000
    X1, y1 = T.build_b_train(Y2, groups, t2, o)
    assert np.array_equal(X0, X1) and np.array_equal(y0, y1)
    assert np.array_equal(F0, T.feats_b(Y2, groups, t2, o))


def test_label_windows_of_every_training_row_end_before_the_test_origin():
    groups, months, Y, total, off = LONG
    o = H.shifted_origins(off)["fold1"]
    X, y = T.build_b_train(Y, groups, total, o)
    assert len(y) == (o - 11 - 11) * len(groups)          # origins 11 .. o-12
    Y2 = {g: v.copy() for g, v in Y.items()}
    for v in Y2.values():
        v[o + 1:] = 0                                      # the last training label window ends AT the origin month (o - 12 + 12)
    assert np.array_equal(y, T.build_b_train(Y2, groups, total, o)[1])
    for v in Y2.values():
        v[o] = 0                                           # mutation check: the origin month itself is inside the last window
    assert not np.array_equal(y, T.build_b_train(Y2, groups, total, o)[1])


def test_longer_history_gives_many_more_training_labels():
    n = {}
    for fy in (2020, 2010):
        groups, months, Y, total, off = H.long_stack_series(CFG, fy)
        n[fy] = len(T.build_b_train(Y, groups, total, H.shifted_origins(off)["fold3"])[1])
    assert n[2020] == (59 - 22) * 9 and n[2010] == (179 - 22) * 9 and n[2010] > 4 * n[2020]


def test_saved_fy2020_start_reproduces_phase_6_scores():
    new = pd.read_csv(OUT / "scores_start2020.csv").set_index("model")
    old = pd.read_csv(ROOT / "results/phase6/scores_b.csv").set_index("model")
    cols = ["n", "accuracy", "macro_F1", "Declining_precision", "Declining_recall"]
    pd.testing.assert_frame_equal(new.loc[old.index, cols], old[cols], atol=1e-3, check_dtype=False)


def test_saved_comparison_covers_four_starts_with_27_labels_each():
    c = pd.read_csv(OUT / "compare_starts.csv")
    assert sorted(c.start.unique()) == ["FY2010", "FY2013", "FY2016", "FY2020"]
    assert (c.n == 27).all()
    best = c.groupby("start").accuracy.max()
    assert (best.round(3) == 0.556).all()                  # no start beats the Phase 6 best accuracy
