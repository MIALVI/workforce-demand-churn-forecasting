# PROGRESS

Hand-over note for whoever (person or Claude thread) continues this project. Last updated: 2026-12-06.
Project: **Workforce Demand and Client Churn Forecasting for Consultancies** (R&D semester project, advisor: Sir Waqas).
Read this first, then `PROJECT_PLAN.md` (v3) and `README.md`.

## 1. Where we are
| Stage | Status |
|---|---|
| Data source chosen (US DOL H-1B LCA disclosure data) | Done. Kaggle LinkedIn postings were tried first and dropped (kept in `data/processed/kaggle_linkedin_attempt/`) |
| Combiner (`combiner/H1BCombiner.java`) | Done and tested (synthetic-data test in `combiner/tests/`) |
| Combined dataset FY2020 - FY2026 | Done. FY2020-FY2025 complete (12/12 months) after the two damaged files were replaced on 2026-11-29; FY2026 has Jul-Sep only |
| EDA notebook (`notebooks/00_eda.ipynb`) | Done: 13 sections, runs top to bottom with no errors |
| EDA findings (`results/EDA_FINDINGS.md`), feature profile (`results/raw_feature_profile.csv`) | Done |
| README as project report | Section 4 (Key results) and section 5 (Challenges) filled in for Phases 1-9; final read-through pending |
| Project plan | v3 (`PROJECT_PLAN.md`) |
| Phase 1: panels and features (`config.yaml`, `src/panels.py`, `notebooks/01_build_panel.ipynb`, `tests/test_panels.py`) | Done 2026-11-29: `data/processed/panels/`, 8 tests pass |
| Phase 2: baselines (`src/evaluate.py`, `notebooks/02_baselines.ipynb`, `results/phase2/`) | Done 2026-11-29: naive, seasonal naive, 3-month average on 3 walk-forward folds; best baseline sMAPE 36% |
| Phases 3-4: learned models and walk-forward validation (`src/models.py`, `notebooks/03_models_walkforward.ipynb`, `results/phase3/`) | Done 2026-11-29: Ridge, Lasso, Gradient Boosting, ETS, SARIMA and an average, next-month and yearly-planning tasks, 3 folds. Ridge and the average of four beat all baselines |
| Phase 5: 2026 stress test (`src/stress.py`, `notebooks/04_stress_test.ipynb`, `results/phase5/`) | Done 2026-11-29: Jul-Sep 2026 is 56% below Jul-Sep 2025; Ridge over-forecasts by 97%; two scenarios (22k to 44k for FY2026) |
| Phase 6: joint targets (`src/targetb.py`, `split.py`, `churn.py`, `run_phase6.py`, `notebooks/05_joint_targets.ipynb`, `results/phase6/`) | Done 2026-11-29: Target B (27 labels), company-by-stack split, churn proxy, hire/hold/reskill rule table; 7 tests |
| Phase 7: optional revenue (`src/revenue.py`, `data/external/revenue_annual.csv`, `notebooks/06_revenue.ipynb`, `results/phase7/`) | Done 2026-11-29: no gain from revenue (8 companies); not used in the final model |
| Phase 8: dashboard (`dashboard/app.py`, `dashboard/data.py`, `tests/test_dashboard.py`, `results/phase8/`) | Done 2026-11-29: Streamlit, 5 pages, reads saved results only; 9 tests (every page and every company runs) |
| Phase 9a: accuracy optimization (`src/optimize.py`, `src/run_optimize.py`, `notebooks/07_accuracy_optimization.ipynb`, `results/optimization/`, `results/baseline/`, `tests/test_optimize.py`) | Done 2026-12-06: wider training pool, extra features, Huber and ensemble variants compared with a paired bootstrap; adopted "Average of 4 (wide-pool Ridge)" (next month sMAPE 29.3 to 28.7, 12-month plan 33.7 to 31.8); confirmed on an extra FY2022 fold; 10 tests; dashboard shows it |
| Phase 9b: longer history (`src/history.py`, `src/run_history.py`, `results/history/`, `data/processed/h1b_fy2010_2019/`, `tests/test_history.py`) | Done 2026-12-06: FY2010-FY2019 files combined (12/12 months each, no gap before FY2020), renames merged, same models trained from FY2016, FY2013, FY2010. No gain, older starts are worse (average, next month: 29.3 / 29.8 / 30.6 / 31.8); window stays FY2020-FY2025; 7 tests |
| Phase 9c: 20 target companies (`src/more_targets.py`, `src/run_targets20.py`, `results/targets20/`, `tests/test_targets20.py`) | Done 2026-12-06: ten more IT services firms (chosen on FY2020-22 positions), pooled models trained on 20. Method beats naive on the new firms too; first-ten gain is small (Ridge plan 34.4 to 32.2, average plan 33.7 to 32.7) and does not beat the wide-pool model; 5 tests |
| Phase 9d: planning-level view (dashboard page "Month, quarter or year?", `dashboard/data.py` `horizon_errors`, 3 new dashboard tests) | Done 2026-12-06: same 12-month plan read at month / quarter / year; adopted model 31.8 / 26.9 / 19.2 % (10 together 15.6 %); pick a company and models; limits stated on the page. Pushed to `main` (commit 015f507); local run on a Mac uses a virtual environment (see README step 8); `venv/`, `.agents/` and `.claude/` are git-ignored |
| Phase 9f: planning ideas (`src/planning.py`, `src/run_planning.py`, `results/planning/`, `tests/test_planning.py`, notebook section 8, dashboard ranges + "tried" table) | Done 2026-12-06: direct quarter/year Ridge, top-down split, calendar / COVID / year-on-year features and 80% ranges tested with a fixed rule; none beats the adopted model (direct Ridge beats the same Ridge summed, not the adopted average); ranges contain 83% / 86% / 87% of actuals (month / quarter / year); 18 new tests (87 passed, 1 xfailed in total) |
| Phase 9g: Target B with a longer training history (`src/targetb_history.py`, `src/run_targetb_history.py`, `results/targetb_history/`, `tests/test_targetb_history.py`) | Done 2026-12-07: stack series rebuilt from FY2010 (192 months) and Target B retrained with starts FY2020 / FY2016 / FY2013 / FY2010 on the same 27 labels; best accuracy stays 55.6% at every start (macro-F1 0.389 for FY2020 down to 0.362); not adopted; 9 new tests (96 passed, 1 xfailed in total) |
| **Phase 9e** (final README read-through, submission checklist, contribution documents) | **Not started** |
| GitHub repo | Not created or pushed yet (team lead creates it; repo name: `workforce-demand-churn-forecasting`) |
| Contribution documents (one per member, named by roll number) | Not written |

## 2. Decisions already made (do not re-open without a reason)
- **Scope:** IT only (IT roles via the combiner's tech filter; IT consultancies at company level).
- **Two targets, two levels:**
  - **B, field demand:** Rising / Stable / Declining per stack, from the **whole IT market**.
  - **A, next required labour count:** regression for the **top 10 IT consultancies**.
- **Top 10 (ranked on FY2020-22 only, names merged):** Infosys 174,697; Cognizant 45,955; Tata Consultancy Services 28,411; Wipro 24,262; HCL America 18,924; Mastech Digital 17,218; Capgemini America 10,201; Accenture 9,633; Compunnel Software 5,322; Tech Mahindra 4,337. Reserves: Larsen & Toubro Infotech, Mphasis. Compunnel is private (no public revenue; swap for L&T Infotech if revenue is added).
- **Validation:** walk-forward (expanding window): train FY2020-22, predict 2023; add 2023, predict 2024; and so on. Never k-fold.
- **2026** (Jul-Sep only) is a separate policy-shift stress test (the 2025 H-1B $100,000 fee). Regularisation does not fix a distribution shift; use a flag feature, prediction intervals and scenarios.
- **Fiscal year** = Oct-Sep (`--year=fiscal`, default). **Time axis** = decision date, not received date (received dates can be years earlier).
- Gaps are **gaps, not zeros**. Incomplete windows are excluded from training and scoring, not filled with invented numbers.
- Raw quarterly xlsx files are not committed (GitHub 100 MB per-file limit); outputs are split or gzipped.

## 3. Known data problems and pending data work
1. ~~FY2020 Q3 and FY2022 Q2 truncated~~ **Fixed 2026-11-29:** both re-downloaded and verified against the DOL server file sizes; combiner re-run, FY2020-FY2025 all 12/12 months.
2. Oct 2025 - Jun 2026 is not in the DOL files we have; FY2026 has Jul-Sep only.
3. ~~Outdated Step 2 heading~~ **Fixed** in `H1BCombiner.java`. Also: the JDK XML entity limits are now lifted inside the combiner (six large files failed to parse without this).
4. Nov 2020 low (15,946 positions) is unexplained: a broad drop, no single company. Apr 2022 spike is mostly Infosys (39,894 of 100,599).
5. Stack and level come from keyword rules; `title_stack_audit.csv` should be reviewed with the advisor. 59-70% of positions are the generic `Software-Other`.

## 4. Key facts from the EDA (details in `results/EDA_FINDINGS.md`)
- Monthly table: 860,229 rows, 62,314 employers, 6 levels, 13 stacks. No missing values.
- Complete fiscal years: FY2020 to FY2025. (Other figures in this section predate the 2026-11-29 rebuild; refresh them from the notebook.)
- Seasonal: Mar-Jun holds about 42% of a year; the peak month moves (Apr FY2021, Jan FY2023, May FY2024, Jun FY2025).
- Concentrated: top 10 clients = 26-40% of positions per year; median client has 2 positions.
- Rising stacks: Data-AI 4.5% to 11.0% (FY2020 to FY2025), Data-Eng 2.9% to 5.0%; falling: IT-Analyst 11.2% to 2.7%.
- Senior share 43.6% to 34.7%; Junior 4.8% to 10.4%. Level is a proxy (Architect wage is below Senior).
- Big filers submit in bursts, so company series are lumpy.

## 5. Next steps (in order)
1. ~~Re-download the two damaged files~~ Done. Open: FY2026 Q1-Q3 files exist on the DOL page but are not downloaded; they would extend the 2026 stress test. **Also re-check the top-10 list** on the now-complete FY2020-22 data (with name merging) before Phase 1.
2. ~~Phase 1: panels and features~~ Done (see `notebooks/01_build_panel.ipynb`). Panels: `data/processed/panels/market_panel.csv`, `company_panel.csv`. Settings in `config.yaml`.
3. ~~Phase 2: baselines~~ Done. Bar to beat per company: `results/phase2/baseline_to_beat.csv`.
4. ~~Phases 3-4: learned models and walk-forward validation~~ Done (`python -m src.run_models`, results in `results/phase3/`). Plan numbering: Phase 5 = 2026 stress test, Phase 6 = joint targets (Target A by stack group, Target B rising/declining stacks), Phase 7 = optional revenue, Phase 8 = dashboard, Phase 9 = final README and submission.
5. ~~Phases 5-7: stress test, joint targets, revenue~~ Done (`python -m src.run_stress`, `python -m src.run_phase6`; revenue test runs inside `notebooks/06_revenue.ipynb`).
6. ~~Phase 8: dashboard~~ Done: `streamlit run dashboard/app.py`.
   **Phase 9a done:** accuracy optimization (`python -m src.run_optimize run|compare|confirm|adopt`).
   **Phase 9b done:** longer history tested, no gain (`python -m src.run_history`).
   **Phase 9c done:** 20 target companies tested (`python -m src.run_targets20`).
   **Phase 9d done:** dashboard page "Month, quarter or year?".
   **Phase 9f done:** planning ideas and forecast ranges (`python -m src.run_planning ...`).
   **Phase 9g done:** Target B with the whole decade of history, no gain (`python -m src.run_targetb_history run|dense|compare`).
   **Phase 9e next:** final README read-through, submission checklist, contribution documents.
7. Later: final README and submission (Phase 9), contribution documents.
8. ~~Fill the README "Key results" and "Challenges" tables~~ Done for Phases 1-8.

### FY2026 data: steps to add a fourth test year
Needed: the FY2026 Q1, Q2 and Q3 LCA disclosure files (Oct 2025 to Jun 2026) from the DOL OFLC performance page (`https://www.dol.gov/agencies/eta/foreign-labor/performance`, section LCA programs). The repository already has Jul-Sep 2026 (Q4). OFLC released Q3 on 2026-08-14 and Q4 later.
1. Download the three xlsx files and put them with the other quarterly files in the raw folder; run `java -Xmx8g combiner/H1BCombiner.java <raw_folder> <output_folder>`.
2. Check `combine_report.txt`: FY2026 should show 12 of 12 months.
3. Then, as a separate change: set `windows.complete_end` to `2026-09`, add a `fold4` (train FY2020-FY2025, test FY2026) to `config.yaml`, and make the 72-month constants in `src/models.py` and `src/optimize.py` follow the config (they are fixed at 72 today). Re-run Phases 3 to 9f and the tests. This also turns the FY2026 stress test into a normal fold.
Not done yet: it changes every saved result, so it needs the team's decision first.

## 6. Open decisions (need an answer from the team or advisor)
- Revenue: tested, no gain (Phase 7); keep it out? (Compunnel and TCS have no usable series.)
- Add earlier years (FY2018-19)?
- How to group small stacks (`Dev-other`)?
- Threshold for Declining (plan says +/-10%); Phase 6 shows the best model changes with +-5% / +-15%.
- Quarterly forecasting as its own target: Phase 9f tested a direct quarterly / yearly Ridge; it does not beat the summed adopted forecasts (quarter 30.9% against 26.9%). Keep the summed way as the headline?
- Add earlier years (FY2018-19)? Answered: FY2010-FY2019 were added and tested (Phase 9b); older training data made the models worse, so we do not use it.
- Target list: 10 companies (plan) or 20 (Phase 9c shows the method works for both; the extra ten are listed in `config.yaml`, `extra_targets`)? Which one is the headline?
- Phase 9 gain is small and several variants were compared; keep the adopted model as the headline, or keep Phase 3 as the headline and show Phase 9 as an extra?
- Dashboard tool: Streamlit chosen and built (Phase 8).
- Proposal items not yet in the plan: survival analysis (discrete-time hazard), MASE/WAPE/AUC/C-index, deep models (LSTM/DeepAR/PatchTST/TFT), layoffs data, organisation client data/bench. Which of these to add?

## 7. Working conventions (from the course feedback)
Apply these to every notebook:
1. Organise with numbered sections and markdown: each section has a question, a chart or table, and a "what we see" note.
2. Use one colour theme: blue = demand, grey = missing or out of scope, ordered levels on a blue ramp, one fixed colour per category; label directly; chart titles state the finding.
3. Understand each feature in detail first, then clean according to what it contains; link each cleaning rule to the feature behind it.

Other rules: selection of companies and any tuning use training years only (no leakage); README is the report and is updated as the work goes; replies and notes in English.

## 8. Where things are
| What | Path |
|---|---|
| Plan | `PROJECT_PLAN.md` |
| Report / README | `README.md` |
| Combiner and how-to | `combiner/` (`H1BCombiner.java`, `README_H1B.md`, `tests/`) |
| Modelling input | `data/processed/h1b/workforce_demand_monthly.csv.gz` |
| Other outputs and audit trail | `data/processed/h1b/` (`combine_report.txt`, yearly files, `title_stack_audit.csv`, ...) |
| EDA notebook | `notebooks/00_eda.ipynb` |
| EDA findings, feature profile, charts | `results/EDA_FINDINGS.md`, `results/raw_feature_profile.csv`, `results/eda/` |

Run: `java -Xmx8g combiner/H1BCombiner.java <raw_folder> <output_folder>` (about 5-6 minutes for 25 files), then `pip install -r requirements.txt` and open the notebook.
