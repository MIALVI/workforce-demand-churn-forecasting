# TESTING

Test plan and test report for **Workforce Demand and Client Churn Forecasting**.
It says what is tested, how to run it, which project rule each test protects, and what is **not** tested yet.
Owner: SQA. Keep it current: when a test is added, changed or removed, update sections 3, 4 and 7.

---

## 1. Scope

| Area | Covered by | Automated? |
|---|---|---|
| Data cleaning (Java combiner) | `combiner/tests/` synthetic-data test | Yes, but run by hand (not in `pytest`) |
| Modelling panels and features (Phase 1) | `tests/test_panels.py` | Yes |
| Baselines and metrics (Phase 2) | `tests/test_evaluate.py` | Yes |
| Learned models, walk-forward validation (Phases 3-4) | `tests/test_models.py` | Yes |
| 2026 stress test (Phase 5) | `tests/test_stress.py` | Yes |
| Target B, company-by-stack split, churn proxy (Phase 6) | `tests/test_phase6.py` | Yes |
| Revenue features (Phase 7) | `tests/test_revenue.py` | Yes |
| Accuracy optimization (Phase 9) | `tests/test_optimize.py` | Yes |
| Longer history (Phase 9b) | `tests/test_history.py` | Yes |
| 20 target companies (Phase 9c) | `tests/test_targets20.py` | Yes |
| Planning ideas: direct quarter/year models, top-down, calendar features, forecast ranges (Phase 9f) | `tests/test_planning.py` | Yes |
| Target B with a longer training history (Phase 9g) | `tests/test_targetb_history.py` | Yes |
| Dashboard (Phase 8) | `tests/test_dashboard.py` + manual checklist (section 6) | Partly |
| Notebooks (`notebooks/*.ipynb`) | Nobody | **No** (see section 8) |

Out of scope: the accuracy of the DOL source data itself, and the results of the models. The tests check that the method is correct (no leakage, right windows, right sums), not that the forecasts are good.

## 2. How to run

**Prerequisites**
- Python 3.11+ and `pip install -r requirements.txt`
- On a Mac without `pip` on the PATH: `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt` (the `venv/` folder is git-ignored); then `python -m pytest tests -q`
- The data and results committed in the repo: `data/processed/h1b/workforce_demand_monthly.csv.gz`, `data/processed/panels/*.csv`, `results/phase3`, `results/phase5`, `results/phase6`. The raw DOL files are **not** needed.

**Python suite** (from the project root, about 3 minutes)
```bash
python -m pytest tests -q
```
Expected result: `96 passed, 1 xfailed` (the xfail is explained in section 5). Some statsmodels `ConvergenceWarning` / `EstimationWarning` lines are normal; they are warnings, not failures.

One file only, or one test:
```bash
python -m pytest tests/test_models.py -q
python -m pytest tests/test_panels.py::test_gap_months_are_absent_not_zero -q
```

**Java combiner test** (synthetic data, about 1 minute; needs Java 11+)
```bash
python -I combiner/tests/gen_test_lca.py <tmp>/testdata <tmp>/expected.json
java -Xmx2g combiner/H1BCombiner.java <tmp>/testdata <tmp>/out
python -I combiner/tests/verify_test_lca.py <tmp>/out <tmp>/expected.json
```
Expected: every line `PASS`, last line `ALL PASS`. The expected values are hand-labelled, not produced by the Java rules, so this is an independent check.

**Order matters when results are rebuilt.** Tests in Phases 5, 6 and 8 read saved files. After changing a model, re-run in this order before testing:
`python -m src.panels` → `python -m src.run_models` → notebook 03 → `python -m src.run_stress` → notebook 04 → `python -m src.run_phase6`.

## 3. Test inventory (88 tests)

### `tests/test_panels.py` (Phase 1, 9 tests)
| Test | Checks |
|---|---|
| `test_market_total_matches_raw` | Market total per month equals the raw table sum |
| `test_stack_groups_add_up_to_total` | Stack groups add up to the market total |
| `test_company_stacks_add_up_to_company_total` | Company-by-stack cells add up to the company total |
| `test_gap_months_are_absent_not_zero` | Oct 2025 - Jun 2026 are missing rows, not zeros; 75 observed months |
| `test_lag_and_rolling_are_calendar_based` | Lags and rolling means use calendar months |
| `test_stress_rows_do_not_bridge_the_gap` | 2026 rows do not use gap months; policy flag set from Oct 2025 |
| `test_no_leakage_features_ignore_current_month` | Doubling a month changes its target but none of its own features |
| `test_top10_ranking_uses_training_years_only` | Top-10 order and reserves use FY2020-22 only |
| `test_no_candidate_outside_the_top10_ranks_above_the_tenth` | CGI / Zensar rank below the 10th company (**xfail**, section 5) |

### `tests/test_evaluate.py` (Phase 2, 5 tests)
| Test | Checks |
|---|---|
| `test_metrics_hand_values` | MAE, WAPE, sMAPE, MASE scale against hand-computed values |
| `test_baselines_use_only_earlier_months` | Naive, seasonal naive and 3-month average use earlier months only |
| `test_folds_test_years_follow_training_years_and_are_complete` | Each test year follows its training years and has 12 months |
| `test_no_stress_or_gap_months_in_scoring` | Scoring uses Oct 2022 - Sep 2025 only |
| `test_scores_complete_for_every_company_fold_model` | 10 companies x 3 folds x 3 baselines, no missing scores |

### `tests/test_models.py` (Phases 3-4, 5 tests)
| Test | Checks |
|---|---|
| `test_features_use_only_months_up_to_origin` | Features ignore every month after the forecast origin |
| `test_training_targets_end_before_the_test_year` | Training targets stop before the test year, for horizons 1, 6, 12 |
| `test_baselines_agree_with_phase2` | Phase 3 baselines equal the Phase 2 baselines |
| `test_changing_a_test_month_never_changes_its_own_forecast` | 12-step forecasts use nothing from the test year; a month never sees itself |
| `test_full_run_is_complete_and_nothing_fell_back` | Every model x task present, no fallbacks, ensemble = log-mean, yearly = sum of months |

### `tests/test_stress.py` (Phase 5, 5 tests)
| Test | Checks |
|---|---|
| `test_training_stops_in_september_2025_and_months_are_right` | Training ends Sep 2025; Jul-Sep 2026 are horizons 10-12 |
| `test_forecasts_do_not_depend_on_2026_actuals` | Changing the 2026 actuals changes scoring but no forecast |
| `test_seasonal_naive_is_july_to_september_2025` | Seasonal naive uses Jul-Sep 2025 |
| `test_intervals_are_ordered_and_scores_complete` | low <= forecast <= high; scores for every company and model |
| `test_scenarios_order_and_full_year_has_twelve_months` | "Drop persists" <= "hiring recovers"; full year has 12 months |

### `tests/test_phase6.py` (Phase 6, 7 tests)
| Test | Checks |
|---|---|
| `test_label_thresholds` | Rising / Stable / Declining cut-offs at +-10% (and +-5%, +-15%) |
| `test_labels_are_next_year_over_trailing_year` | 27 labels; growth = next 12 months / trailing 12 months; Software-Other excluded |
| `test_direct_classifier_training_is_purged_and_ignores_the_future` | Classifier training rows end before the test origin (purge) |
| `test_features_at_origin_ignore_later_months` | Target B features ignore months after the origin |
| `test_company_stack_cells_add_up_to_company_total` | Top-down split keeps the company total; shares add to 1 |
| `test_churn_features_use_only_the_current_and_past_years` | Changing next year changes only the churn label, not the features |
| `test_precision_at_top_is_computed_on_the_highest_scores` | Top-10% precision / recall on a hand example |

### `tests/test_revenue.py` (Phase 7, 4 tests)
| Test | Checks |
|---|---|
| `test_revenue_is_used_only_after_it_is_reported` | Revenue is used only 3 months after its fiscal year ends |
| `test_changing_future_revenue_does_not_change_earlier_features` | Future revenue never changes earlier features |
| `test_companies_with_a_public_series_are_tested_and_others_are_left_out` | Compunnel and TCS are left out; Infosys and Wipro are in |
| `test_every_revenue_row_has_a_source` | Every revenue figure has a source and is positive |

### `tests/test_optimize.py` (Phase 9, 10 tests)
| Test | Checks |
|---|---|
| `test_ten_consultancies_come_first_and_pool_always_contains_them` | The 10 target companies are always in every training pool, in config order |
| `test_baseline_settings_reproduce_the_saved_phase3_forecasts` | Pool 10 with no extra features gives the Phase 3 forecasts (difference below 0.001) |
| `test_features_at_an_origin_ignore_every_later_month` | Every feature set ignores months after the origin (perturbation test) |
| `test_features_do_use_the_months_up_to_the_origin` | The same perturbation on earlier months does change the features (the test can fail) |
| `test_pool_ranking_uses_training_months_only` | Employer ranking for the wide pool ignores the test year |
| `test_training_rows_stop_before_the_test_year_and_only_target_later_months` | No training row targets a month in the test year |
| `test_twelve_step_forecasts_do_not_depend_on_test_year_data` | 12-month forecasts are unchanged when test-year data is perturbed |
| `test_one_step_forecast_for_the_first_test_month_uses_only_training_months` | The first next-month forecast uses training months only |
| `test_ensemble_is_the_log_mean_of_its_four_members` | "Average of 4" equals the log-space mean of Ridge, GBM, ETS, SARIMA |
| `test_adopted_outputs_are_complete` | Adopted forecasts cover every company, month and fold, and beat the Phase 3 average on next-month and monthly planning sMAPE |

### `tests/test_targets20.py` (Phase 9c, 5 tests)
| Test | Checks |
|---|---|
| `test_twenty_distinct_companies_and_first_ten_series_are_unchanged` | 20 different companies; the first ten series equal the Phase 3 input; 72 months, no negatives |
| `test_no_client_key_belongs_to_two_companies` | No employer name is counted for two companies |
| `test_extra_companies_were_active_in_the_training_years` | Each extra company has 1,000+ positions in FY2020-FY2022 (selection uses training years only) |
| `test_pooled_twelve_step_forecasts_ignore_test_year_data_for_20_companies` | Perturbing test-year data leaves the 20-company 12-step forecasts unchanged |
| `test_saved_forecasts_are_complete_and_the_average_has_four_members` | 20 companies x 36 months for each task; every forecast has all four average members |

### `tests/test_history.py` (Phase 9b, 7 tests)
| Test | Checks |
|---|---|
| `test_long_series_has_192_consecutive_months_and_no_gap_before_fy2020` | Series run Oct 2009 to Sep 2025 with no missing month; Sep 2019 is followed by Oct 2019 |
| `test_fy2020_onward_is_identical_to_the_phase_3_series` | The FY2020-FY2025 part equals the Phase 3 input; no negative counts |
| `test_starting_in_fy2020_gives_the_phase_3_setup` | Starting at Oct 2019 gives exactly the Phase 3 series and offset 0 |
| `test_company_renames_are_merged_before_fy2020` | Infosys Technologies, iGate and Satyam filings land in the right company (mutation-checked) |
| `test_fold_bounds_shift_with_the_offset` | Training end and test months move by the number of added months |
| `test_twelve_step_forecasts_ignore_test_year_data_with_long_history` | Perturbing test-year data leaves 12-step forecasts unchanged, and does change next-month forecasts (mutation-checked) |
| `test_saved_comparison_reproduces_phase_3_for_start_fy2020` | Saved comparison shows zero difference for the FY2020 start |

### `tests/test_targetb_history.py` (Phase 9g, 9 tests)
| Test | Checks |
|---|---|
| `test_long_series_has_192_complete_months_ending_sep_2025` | FY2010 start gives 192 contiguous months (Oct 2009 to Sep 2025), offset 120, no negative counts, catch-all group excluded |
| `test_fy2020_start_has_the_phase_6_window` | FY2020 start gives the 72-month Phase 6 window with the same stack groups |
| `test_last_72_months_of_the_long_series_equal_the_fy2020_series` | Old and new monthly files join without changing the recent years |
| `test_shifted_origins_keep_the_phase_6_test_months` | Test origins move by 120 and still fall on Sep 2022 / 2023 / 2024 |
| `test_classifier_training_rows_and_features_ignore_data_after_the_test_origin` | Changing every value after the test origin leaves training rows, labels and test features unchanged |
| `test_label_windows_of_every_training_row_end_before_the_test_origin` | Last training label window ends at the origin month; mutation check: changing that month does change labels |
| `test_longer_history_gives_many_more_training_labels` | 333 labels with the FY2020 start against 1,413 with FY2010 at the last fold |
| `test_saved_fy2020_start_reproduces_phase_6_scores` | Saved FY2020-start scores equal `results/phase6/scores_b.csv` |
| `test_saved_comparison_covers_four_starts_with_27_labels_each` | Four starts, 27 labels each, best accuracy 55.6% at every start |

### `tests/test_planning.py` (Phase 9f, 15 tests)
| Test | Checks |
|---|---|
| `test_direct_training_windows_end_before_the_test_year` | Every quarterly and yearly training target ends before the test year, in every fold |
| `test_window_features_use_only_months_up_to_the_origin` | Direct-model features are unchanged when everything after the origin is perturbed |
| `test_direct_forecasts_ignore_the_test_year_but_the_actuals_follow_it` | Perturbing test-year data leaves the direct forecasts unchanged while the actuals do change |
| `test_direct_actuals_are_the_true_quarter_and_year_sums` | The "actual" columns equal the real 3-month and 12-month sums |
| `test_summed_quarters_add_up_to_the_year_and_match_a_manual_sum` | Four quarters add to the year; sums equal a manual sum of the adopted monthly forecasts |
| `test_log_mean_of_identical_tables_is_that_table_and_blend_is_in_between` | The log-mean and blend helpers behave on hand cases |
| `test_top_down_keeps_the_total_and_uses_training_shares_only` | Top-down keeps each total; shares add to 1 and ignore the test year; the 50/50 mix is exact |
| `test_ranges_use_only_earlier_folds` | A fold's range does not move when its own errors change, but moves when an earlier fold's errors change; the first fold gets no range |
| `test_range_covered_flag_matches_the_bounds` | The covered flag equals "actual between low and high" on a hand example |
| `test_new_feature_sets_only_add_columns_and_never_change_the_default_ones` | Calendar, COVID and year-on-year sets add columns after the 8 default ones; exactly one fiscal-month dummy is on |
| `test_new_feature_sets_use_only_months_up_to_the_origin` | The new feature sets ignore every month after the origin (perturbation test, three origins) |
| `test_covid_flags_mark_only_rows_whose_inputs_touch_march_to_september_2020` | COVID flags are on for the right training rows and off for every test-fold origin |
| `test_saved_features_none_equals_the_adopted_model_and_no_feature_set_is_adopted` | The "none" row equals the adopted summary; no feature set meets the adoption rule |
| `test_saved_level_results_match_the_adopted_summary` | Quarter and year numbers of the current way equal the adopted summary; direct and top-down are worse on both levels |
| `test_saved_ranges_are_sane` | Ranges bracket the forecast, the covered flag is right, coverage is between 70% and 95%, and the row counts are 360 / 120 / 30 |

### `tests/test_dashboard.py` (Phases 8-9f, 16 tests)
| Test | Checks |
|---|---|
| `test_headline_matches_saved_results` | Overview numbers equal the saved results (12,894 / 5,730 / 52,250); the best next-month model is the adopted Phase 9 model (sMAPE 28 to 29.5) |
| `test_every_company_has_history_forecasts_and_a_scenario` | Each company: 72 + 3 months of history, 36 next-month forecasts for each model (including the adopted one), 12 yearly rows (3 years x 4 models) and 3 stress forecasts |
| `test_calls_cover_nine_stacks_with_valid_labels` | 9 stack calls with valid labels; exposure shares add to 1 |
| `test_each_page_runs_without_error` (x6) | Every page opens without an exception |
| `test_horizon_errors_match_the_saved_adopted_summary_and_fall_with_the_level` | Month / quarter / year errors equal the saved adopted summary, and fall from month to quarter to year |
| `test_horizon_errors_work_for_every_company` | Every company has the three levels for every model, no missing values |
| `test_horizon_page_works_for_every_company_and_model_choice` | The "Month, quarter or year?" page renders for every company, all models and no model chosen |
| `test_company_page_works_for_every_company_and_model` | Every company and every model option renders |
| `test_range_helpers_match_the_saved_ranges` | Coverage table has month / quarter / year; every company has 36 / 12 / 3 range rows; low is not above the forecast and high is not below it |
| `test_planning_table_lists_the_current_way_and_every_phase_9f_idea` | The "tried" table has the current way and every Phase 9f idea, and the current way equals the adopted summary |
| `test_range_section_works_for_every_company_and_level` | The range section renders for every company at month, quarter and year level |

## 4. Traceability: project rule → test

The project rules come from `.agent.md` and `PROGRESS.md`. Each one should be enforced by at least one test.

| # | Project rule | Enforced by | Status |
|---|---|---|---|
| R1 | Walk-forward validation, never shuffled; test years follow training years | `test_folds_test_years_follow_training_years_and_are_complete`, `test_training_targets_end_before_the_test_year` | Covered |
| R2 | No leakage: features use only past months | `test_no_leakage_features_ignore_current_month`, `test_features_use_only_months_up_to_origin`, `test_changing_a_test_month_never_changes_its_own_forecast`, `test_features_at_origin_ignore_later_months`, `test_features_at_an_origin_ignore_every_later_month`, `test_pool_ranking_uses_training_months_only`, `test_twelve_step_forecasts_do_not_depend_on_test_year_data` | Covered |
| R3 | No label leakage in the direct Target B classifier (purge) | `test_direct_classifier_training_is_purged_and_ignores_the_future` | Covered |
| R4 | Company selection uses training years (FY2020-22) only | `test_top10_ranking_uses_training_years_only`, `test_no_candidate_outside_the_top10_ranks_above_the_tenth` | Partly: xfail, section 5 |
| R5 | Gaps are gaps, not zeros | `test_gap_months_are_absent_not_zero`, `test_stress_rows_do_not_bridge_the_gap` | Covered |
| R6 | FY2026 is a separate stress test, never in yearly results | `test_no_stress_or_gap_months_in_scoring`, `test_training_stops_in_september_2025_and_months_are_right`, `test_forecasts_do_not_depend_on_2026_actuals` | Covered |
| R7 | Fiscal year = Oct to Sep | `test_folds_test_years_follow_training_years_and_are_complete`, `test_labels_are_next_year_over_trailing_year` | Covered |
| R8 | Aggregates add up (stacks to total, cells to company) | `test_stack_groups_add_up_to_total`, `test_company_stacks_add_up_to_company_total`, `test_company_stack_cells_add_up_to_company_total` | Covered |
| R9 | No silent model fallbacks | `test_full_run_is_complete_and_nothing_fell_back`; runtime asserts in `run_all`, `run_stress`, `run_phase6` | Covered |
| R10 | External data (revenue) used only once it was public | `test_revenue_is_used_only_after_it_is_reported`, `test_changing_future_revenue_does_not_change_earlier_features` | Covered |
| R11 | Churn features known at the end of the year; label is next year | `test_churn_features_use_only_the_current_and_past_years` | Covered |
| R12 | Cleaning rules (dedupe, certified only, H-1B only, tech filter, name merge) | Java synthetic test (`verify_test_lca.py`) | Covered, manual run |
| R13 | Dashboard shows the saved results, not new numbers | `test_headline_matches_saved_results` | Covered |
| R15 | The optimized model is reproducible from code and starts from the Phase 3 result | `test_baseline_settings_reproduce_the_saved_phase3_forecasts`, `test_adopted_outputs_are_complete` | Covered |
| R16 | Older history only lengthens training; test years and Phase 3 inputs do not change | `test_fy2020_onward_is_identical_to_the_phase_3_series`, `test_twelve_step_forecasts_ignore_test_year_data_with_long_history`, `test_saved_comparison_reproduces_phase_3_for_start_fy2020` | Covered |
| R17 | New planning ideas (direct quarter/year, top-down, new features, ranges) use only data before the forecast; ranges use only earlier folds | `test_direct_training_windows_end_before_the_test_year`, `test_direct_forecasts_ignore_the_test_year_but_the_actuals_follow_it`, `test_top_down_keeps_the_total_and_uses_training_shares_only`, `test_ranges_use_only_earlier_folds`, `test_new_feature_sets_use_only_months_up_to_the_origin` | Covered (each fails when the rule is broken on purpose) |
| R14 | Results are reproducible from code | Nobody | **Gap** (section 8) |

## 5. Known failures

| Test | Why it fails | When to remove the mark |
|---|---|---|
| `test_no_candidate_outside_the_top10_ranks_above_the_tenth` (xfail) | On FY2020-22 positions, CGI Technologies and Zensar Technologies rank above Compunnel Software and Tech Mahindra (see `config.yaml`, `to_confirm`). The top 10 are not strictly the 10 largest. | When the advisor decides: either swap them in, or write the exclusion rule into `config.yaml` and the README, then drop the `xfail` mark. |

Java combiner synthetic test (section 2): on 2026-12-06, in a Linux VM with Java 11, three checks failed (`annual groups match`, `annual positions/filings/new match`, `position-weighted wage matches`; java=448 groups, expected=571). The same three fail with the combiner as committed on `main`, so they are not caused by the Phase 9b alias change. Cause not investigated; re-run on the team's Mac before the submission.

## 6. Manual dashboard checklist

Automated tests prove the pages load; they cannot judge how the pages look. Run `streamlit run dashboard/app.py` from the project root and tick each line before a release or demo.

- [ ] Every page in the sidebar opens with no red error box
- [ ] Month, quarter or year?: pick a company and 1 to 4 models; bars, labels and the table agree; the title matches the numbers
- [ ] Month, quarter or year?: the three range cards show coverage near 80%; pick one company and switch Month / Quarter / Year: dots and ticks sit on the lines; the "other ways" expander opens
- [ ] Overview: four KPI cards show numbers; both charts render; the four finding cards read correctly
- [ ] Company forecast: try at least 3 companies, each of the 3 models, and both time ranges
- [ ] Hovering a month shows one tooltip with actual, forecast and (for 2026) the 80% range
- [ ] The grey "No data" band sits over Oct 2025 - Jun 2026 and its label does not cover any line
- [ ] Stack calls: the call colours match the legend; the warning text names the right stacks
- [ ] Client risk: both sliders change the table; the risk bars fill 0 to 1
- [ ] How to read this: all four tabs open
- [ ] No text overlaps or is cut off at a normal laptop width (about 1366 px)

## 7. Test run log

Add one line per run that matters (before a merge, a demo or the submission).

| Date | Branch / commit | Environment | Result | By |
|---|---|---|---|---|
| 2026-12-03 | `umair` / `5a990c5` | Python 3.13, pandas 3.1.2, Streamlit 1.68.0, Altair 6.3.0 | 43 passed, 1 xfailed, 9 warnings (statsmodels convergence), 2 m 42 s | UmairKhan9 |
| 2026-12-06 | `main` / `14c6d50` + Phase 9 to 9d changes | Linux VM, Python 3.10, pandas 2.3.3 (run in groups) | 69 passed, 1 xfailed | MIALVI |
| 2026-12-06 | `main` / `2a403e3` + Phase 9f changes (uncommitted) | Linux VM, Python 3.10, pandas 2.3.3 (run in three groups) | 87 passed, 1 xfailed | MIALVI |
| 2026-12-07 | `main` / `5dd200b` + Phase 9g changes (uncommitted) | Linux VM, Python 3.10, pandas 2.3.3 (run in groups) | 96 passed, 1 xfailed (one run, 1 m 56 s) | MIALVI |

## 8. Known gaps (not tested yet)

Ordered by risk. Each one is a candidate GitHub issue.

1. **No CI.** Tests run only when someone remembers. Add a GitHub Actions workflow that runs `pytest` on every push and pull request.
2. **Results not reproducible from `src/` alone (R14).** `summary_1step.csv`, `summary_12step.csv`, `by_company_ridge.csv` and `scenarios_table.csv` are written only by notebooks 03 and 04, and nothing checks that the saved results match a fresh run.
3. **Saved panels can go stale.** Phase 6 and the dashboard read `data/processed/panels/*.csv`; no test compares them with `panels.build_all()`.
4. **Notebooks are not executed** by any test.
5. **Unpinned versions.** `requirements.txt` sets only minimum versions; the suite was last run on pandas 3.1 and Streamlit 1.68.
6. **The Java combiner test is manual** and not part of `pytest`.
7. **Slow suite.** Four test files each rebuild the panels from the 860k-row table on import; a shared `conftest.py` fixture would build them once.
8. **Tests depend on the real data.** There is no small synthetic dataset for fast unit tests.
9. **Determinism is not tested.** Nothing checks that the same seed gives the same forecasts twice.
10. **No input-data schema checks** (columns, types, non-negative counts, month range).

## 9. Adding a test

- Put it in the file for its phase (section 3), with a name that says what must hold: `test_<thing>_<expected behaviour>`.
- For a leakage rule, use the **perturbation pattern** already used in the suite: change only future data, then assert the earlier output did not change (and that the changed data *is* used where it should be).
- A test must be able to fail. Check it by breaking the code on purpose once.
- Add the test to section 3, and to section 4 if it enforces a project rule.
- If a test is expected to fail for a known reason, mark it `@pytest.mark.xfail(reason=...)` and list it in section 5; never delete it.
