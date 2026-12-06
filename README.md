# workforce-demand-churn-forecasting

**Workforce Demand and Client Churn Forecasting for Consultancies** (R&D semester project)

This README is the project report. It is updated as the work progresses: methodology, process, results and challenges.

> **Status:** data collection, cleaning, EDA and modelling are done. Phases 1-8 (panels, baselines, learned models, walk-forward validation, 2026 stress test, joint targets incl. Target B and the churn proxy, optional revenue test, stakeholder dashboard) are done; the final write-up (Phase 9) is next. Sections marked *(to be filled)* are completed as results arrive.

---

## 1. Problem and goal
IT consultancies hire ahead of demand and are hurt when demand drops (over-hiring, bench cost, layoffs). We forecast:

| Level | Question | Data | Target |
|---|---|---|---|
| **Whole IT market** | Which IT fields (stacks) are rising, stable or declining? | All IT employers | **B:** Rising / Stable / Declining (classification) |
| **Top 10 IT consultancies** | How many people will each need next? | Top 10 IT consultancies | **A:** next Resource Count (regression) |

Scope is IT only. Full plan, phases and decisions: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).

## 2. Data
- **Source:** US Department of Labor, H-1B Labor Condition Application (LCA) disclosure data, FY2020 - FY2026 (fiscal year = Oct to Sep). https://www.dol.gov/agencies/eta/foreign-labor/performance
- **Why this source:** the Kaggle LinkedIn postings dataset was tried first and was not suitable (no company-level, time-consistent counts). The attempt is kept in `data/processed/kaggle_linkedin_attempt/`.
- **Target table format:** `Client | Yearly Revenue | Year | Resource Count | Designation Level | Stack`. Yearly Revenue is `NA` (not in DOL data).
- **Final modelling table:** `data/processed/h1b/workforce_demand_monthly.csv.gz`, one row per **client x month x level x stack**: 860,229 rows, 62,314 employers, 6 levels, 13 stacks.
- **Coverage:** FY2020 to FY2025 are complete (12 of 12 months each; two damaged downloads were replaced on 29 Nov 2026). FY2026 has Jul-Sep only and is used as a policy-shift stress test.
- **Raw files** (about 2.5 GB) are not in the repo (GitHub 100 MB file limit). Download links and steps: `combiner/README_H1B.md`.

## 3. Methodology

### 3.1 Cleaning and structuring (`combiner/H1BCombiner.java`)
A Java 11 program reads the 25 raw quarterly Excel files as a stream and writes the clean tables. Every drop is logged in `data/processed/h1b/combine_report.txt`.

| Step | Technique | Effect |
|---|---|---|
| Empty rows | Ignore rows that only hold cell formatting | 5,085,782 rows ignored |
| Duplicates | Remove by `CASE_NUMBER` (quarterly files overlap) | 485,455 removed |
| Status | Keep `CERTIFIED` only | 244,424 withdrawn / denied removed |
| Visa class | Keep `H-1B` only (drop E-3, H-1B1) | 70,196 removed |
| Result | Certified H-1B records | 2,808,699 kept |
| Dates | Month from decision date; fiscal year Oct-Sep | |
| Employer names | Case, punctuation, legal suffixes (INC, LLC, LTD) and trailing US/USA removed | merges spellings |
| Positions | Blank or 0 worker positions counted as 1 | |
| Designation level | Job-title keyword, else DOL prevailing-wage level (I Junior, II Mid, III/IV Senior), else `Unspecified` | 6 levels |
| Stack | Title regex rules, else SOC occupation code, else generic title with IT SOC code | 13 stacks + Non-Tech |
| Tech filter | Non-tech roles removed | 856,884 records excluded |
| Wage | Converted to annual USD using the wage unit | position-weighted average per row |
| Structure | Aggregated to client x month x level x stack: Resource Count, LCA Filings, New Employment Positions | time series per client |

A synthetic-data test (`combiner/tests/`) checks the combiner against an independent verifier.

### 3.2 Missing data
- **No missing values** in the final table.
- **Missing months** (Apr-Jun 2020, Jan-Mar 2022, Oct 2025 - Jun 2026) are shown as gaps, never as zeros. Incomplete windows are excluded from training and scoring rather than filled with invented numbers.
- A client with no row in a month means no filing: a real zero, filled only inside complete windows when the panel is built.
- Wage statistics use only rows with 20,000 - 600,000 USD per year.
- Outliers (largest row 15,232 positions) are real bulk filings and are kept.

### 3.3 Exploratory data analysis (`notebooks/00_eda.ipynb`)
The notebook has 13 numbered sections in two parts, each with a question, a chart or table, and a "what we see" note.
- **Part A, understand and clean:** the data and its grain; every raw feature profiled (meaning, missing values, what we observed, cleaning decision; full table in `results/raw_feature_profile.csv`); the cleaning pipeline with exact counts; missing data, outliers and dirty names; the final table's data dictionary.
- **Part B, explore:** demand over time, seasonality, concentration, level and stack mix, new vs continued and wages, which companies to model (training years only, to avoid leakage), anomalies and quality checks, and a summary of what each finding means for modelling.

Conventions: features are understood before cleaning, and each cleaning rule points back to the feature behind it; one colour theme (blue = demand, grey = missing or out of scope, ordered levels on a blue ramp, one fixed colour per stack); every chart title states the finding. Written findings: [`results/EDA_FINDINGS.md`](results/EDA_FINDINGS.md); charts: `results/eda/`.

### 3.4 Modelling plan *(Phases 1-9 done; results in section 4)*
- **Validation:** walk-forward (expanding window). Train FY2020-2022, predict 2023; add 2023, predict 2024; and so on. Never k-fold, because it would use the future to predict the past.
- **Features:** lag 1, 3 and 12, rolling mean, month of year, level and stack mix, `post_sep_2025` policy flag.
- **Baselines:** naive, seasonal naive, moving average.
- **Models:** Ridge / Lasso, ETS / SARIMA, Gradient Boosting; Target B by forecast-derived label and a direct classifier.
- **Metrics:** MAE, sMAPE, prediction intervals (A); macro-F1, per-class precision and recall, confusion matrix (B).
- **2026 policy shift:** the 2025 H-1B fee proclamation is a distribution shift. Regularisation does not fix it, so we use a flag feature, intervals and a separate stress test.

## 4. Key results at a glance
EDA (see `results/EDA_FINDINGS.md`):
- Demand is strongly seasonal; the peak month moves between years (Apr FY2021, Jan FY2023, May FY2024, Jun FY2025).
- Top 10 clients (any employer) hold 26-41% of positions each year; the median client files 2 positions.
- Data-AI share grew from 4.3% (FY2020) to 11.0% (FY2025); IT-Analyst fell from 10.7% to 2.7%.
- Junior share rose from 6.1% to 10.4%; Senior fell from 40.7% to 34.7%.
- Top consultancies file nearly every month, so their series are clean enough to forecast, but big filers submit in bursts (Infosys alone is 40% of Apr 2022), so series are lumpy.

Modelling panels (Phase 1, `notebooks/01_build_panel.ipynb`):
- The 10 target consultancies filed 17.9% of all IT positions in FY2020, 22.8% in FY2021 and 9.6% in FY2025, so Target A describes these consultancies, not the whole market.
- Company series are lumpy (variation relative to the mean: Compunnel 0.2, Infosys 1.5, HCL America 2.8); about 38% of company-by-stack rows are zero, so Target A is judged on company totals.
- Gap months (Oct 2025 to Jun 2026) are left out, never filled with zeros; 8 integrity and leakage tests pass (`tests/test_panels.py`).

Baselines (Phase 2, `notebooks/02_baselines.ipynb`, walk-forward test years FY2023 to FY2025, one-step-ahead):
- Naive (last month) is the best baseline on average: sMAPE 36.3%, MAE about 271 positions, 49% of months within 25%. Seasonal naive: 38.1% / 408. 3-month average: 41.8% / 295.
- No single baseline wins everywhere: seasonal naive is best for 6 of the 10 companies, naive for 4; seasonal naive fails on burst filers (Infosys misses by about 2,750 positions a month).
- Learned models had to beat the best baseline per company (`results/phase2/baseline_to_beat.csv`).

Learned models (Phases 3-4, `notebooks/03_models_walkforward.ipynb`, same three folds, mean over 10 companies x 3 folds):
- **Next month:** sMAPE 36.3% for naive falls to 29.3% for the average of Ridge, Gradient Boosting, ETS and SARIMA, 30.2% for Lasso and 30.8% for Ridge (MAE about 271 to about 200 positions). Lasso and the average beat naive in 26 of 30 company-fold pairs (p < 0.001, paired test; indicative, as pairs are not fully independent).
- **Yearly planning (12 months ahead from September, summed to the fiscal year):** Ridge 34.4% and the average 33.7% against 45.8% (naive) and 38.1% (seasonal naive). Yearly company totals are off by 19% on average (median 12 to 16%); for the 10-company total Ridge is within 3% in FY2023 and FY2024 and 22% too low in FY2025.
- Simple linear models win: Gradient Boosting does not beat Ridge, and ETS and SARIMA do not beat naive clearly. Baselines still win for Compunnel, Mastech Digital, HCL America and Tech Mahindra (Ridge); Infosys stays the hardest (46 to 51% at best).

2026 stress test (Phase 5, `notebooks/04_stress_test.ipynb`, train FY2020-FY2025, forecast Jul-Sep 2026):
- The 10 consultancies filed 5,730 positions in Jul-Sep 2026 against 12,894 in Jul-Sep 2025 (-56%). Ridge forecast 11,287, **97% too high** (normal error is 20-30%); every model was too high, by 85% (Lasso) to 179% (naive). The drop is uneven: Infosys -86%, Wipro -73%, Cognizant -48%, Accenture -2%, Compunnel -3%.
- Intervals fitted on normal years (80%) are too narrow in a regime change. Two FY2026 scenarios (hiring recovers vs drop persists) give a 10-company range of about 22k to 44k positions against 52k in FY2025.

Joint targets (Phase 6, `notebooks/05_joint_targets.ipynb`, 3 origins, so only **27 Target B labels**: treat as indicative):
- **Target B** (Rising / Stable / Declining stack, +-10%): 7 Declining, 13 Stable, 7 Rising. Macro-F1: logistic regression 0.39, Ridge 0.38, average of four 0.35, "trend same as last year" 0.33, always Stable 0.22. Learned models are only slightly ahead of last year's trend, and the order of models changes with the threshold (+-5% / +-15%). Routes (a) forecast-then-label and (b) direct classifier agree on 20 of 27 labels (60% right when they agree, 29% when they disagree), so disagreement is flagged "Uncertain".
- **Partial check on Jul-Sep 2026:** the one firm FY2026 Declining call (Data-AI) is contradicted (Data-AI +58% vs Jul-Sep 2025); only 3 of the 6 firm calls match the quarter.
- **Company by stack** (top-down, adds up to the company total): beats "same as last year" per cell in FY2023 (31% vs 96% WAPE) and FY2024 (46% vs 78%) but not FY2025 (29% vs 18%); it fails when a company's mix moves (Cognizant FY2024).
- **Churn proxy** (client with 10+ positions drops to half or less next year; 18-32% of clients per year): AUC 0.68-0.74 and top-10% precision 52-59% (base rate 22-32%), against AUC 0.38-0.49 for simple baselines. Name changes count as churn (limit).
- **Hire / hold / reskill** is a rule table on the Target B call, not a validated prediction.

Accuracy optimization (Phase 9, `notebooks/07_accuracy_optimization.ipynb`, `src/optimize.py`, `results/optimization/`): we tried to cut the remaining error on the same three folds. The error is genuine variance (no zeros, no bias), so most levers did not help.
- **Tried:** training on more employers (top 10 to all 9,284 with at least 10 early positions), extra features (level mix, new-employment share, market level and momentum, company and market seasonality), Huber loss, other ensemble mixes. Each variant was scored against the Phase 3 result with a month-block bootstrap; a change was adopted only if it was better in at least 2 of 3 folds and the interval excluded zero.
- **Adopted: "Average of 4 (wide-pool Ridge)".** Same average of Ridge, Gradient Boosting, ETS and SARIMA, but the Ridge member is trained on the top 3,000 employers (the 10 consultancies keep their own one-hot columns). Next-month sMAPE 29.3% to 28.7% (paired change -0.6, interval -1.3 to +0.1, so **not** clearly different from zero; better in 3/3 folds); 12-month planning, monthly sMAPE 33.7% to 31.8% (-2.0, interval -3.2 to -0.7, better in 3/3 folds); quarterly 28.1% to 26.9%; 10-company yearly total error 17.7% to 15.6%.
- **Confirmed on an earlier fold** (train FY2020-21, test FY2022, not used for choosing): wide-pool averages score about 41% against 45.8% for the Phase 3 average, but naive (38.9%) is still ahead on that short history.
- **Honest limits:** the gain is small; many variants were compared, so some of it may be luck; MAE is slightly worse (198 to 201 positions); per-company yearly totals are not better (17.5% to 19.2%); Infosys is unchanged (51%); the wide-pool Ridge alone is worse than the Phase 3 Ridge. The dashboard shows the adopted model as the default next-month model; the 2026 forecasts still come from the Phase 5 Ridge.

Longer history (Phase 9b, `src/history.py`, `src/run_history.py`, `results/history/`): we added the DOL files for FY2010 to FY2019 (one file per year, 12 of 12 months each, joined to FY2020 with no gap) and trained the same models with the training window starting earlier. Test years (FY2023 to FY2025) did not change, and starting in FY2020 reproduces the Phase 3 forecasts exactly. Company renames before FY2020 were merged (Infosys Technologies to Infosys, Mastech Holdings to Mastech Digital, iGate and Capgemini Financial Services to Capgemini America, Satyam to Tech Mahindra).
- **Result: a longer history does not help; the further back, the worse.** Average of four, sMAPE: next month 29.3% (train from FY2020), 29.8% (FY2016), 30.6% (FY2013), 31.8% (FY2010); 12-month plan 33.7%, 35.1%, 36.7%, 39.8%. FY2010 is clearly worse (paired intervals above zero); FY2016 is not clearly different. The one exception is Gradient Boosting on the 12-month plan with FY2016 start (33.3% against 36.5%, better in 3 of 3 folds), which does not carry over to the average.
- **Why:** the old years are a different period (recession recovery, different cap conditions, and a very different mix of firms: Wipro and iGate were far larger in 2011 to 2015 than now), so the models learn patterns that no longer apply. Only the ten consultancies were tested with the longer history; down-weighting old years and the wide-pool model with long history were not tried. We keep FY2020 to FY2025 as the training window and the Phase 9 model as the best one.

Twenty companies (Phase 9c, `src/more_targets.py`, `src/run_targets20.py`, `results/targets20/`): we added ten more IT services firms (Deloitte, Kforce, Ernst & Young, CGI, Zensar, DXC (with CSC), IBM, LTIMindtree, Mphasis, Atos Syntel), chosen on FY2020-FY2022 positions only, and trained the pooled models on all 20. Same folds and test years.
- **The method carries over to the new firms:** for the extra ten, the average of four beats naive (next month 37.7% against 42.9%; 12-month plan 43.4% against 52.4%). Over all 20: 33.5% against 39.6% next month, 38.0% against 49.1% for the plan. The extra ten are harder (smaller, burstier series), so the group error is higher than for the first ten.
- **Does training on 20 help the first ten?** A little. Ridge: next month 30.8% to 29.9% (better in 3 of 3 folds, interval includes zero), 12-month plan 34.4% to 32.2% (3 of 3, interval below zero). The average of four: next month 29.3% to 29.2% (no real change), plan 33.7% to 32.7% (3 of 3, interval below zero). It does not beat the Phase 9 wide-pool model (29.2% and 32.7% against 28.7% and 31.8%), so the wide-pool model stays the best one.
- **Takeaway:** adding companies helps the pooled Ridge because it sees more patterns; the gain is the same kind as the wide-pool gain (the wide-pool model already trains on 3,000 employers). We did not test combining the two.

Planning level (Phase 9d, dashboard page "Month, quarter or year?"): the same 12-month plan read at three levels. For the adopted model the error falls from 31.8% by month to 26.9% by quarter and 19.2% by year (each company), and 15.6% for the yearly total of the ten companies (Naive: 45.8%, 42.2%, 28.8%, 26.4%). Quarter and year are the monthly forecasts added together, so the gain comes from smoothing the burst-driven noise of monthly filings. Models trained directly on quarters or years were tested later (Phase 9f below) and do not beat this way; only three test years back the yearly numbers, and the error stays far above 5% at every level. The page lets you pick a company and the models to compare.

Can the quarter and year be forecast better? (Phase 9f, `src/planning.py`, `src/run_planning.py`, `results/planning/`, notebook section 8): five ideas were tested on the same three test years plus an extra earlier year (FY2022) that no choice was based on, with a rule fixed beforehand (better in at least 2 of 3 folds and a bootstrap interval that excludes zero). (1) **Direct quarterly and yearly Ridge**: it beats the same Ridge summed from monthly forecasts (quarter 30.9% against 39.1%, year 24.3% against 39.4%), but not the adopted average (26.9% and 19.2%); using it inside the average of four gives the same level (27.2% and 19.2%). (2) **Top-down** (forecast the ten-company total, split it by last year's shares): worse (quarter 35.0%, year 26.6%). (4) **Calendar, COVID and year-on-year features**: no set passes the rule (next-month change -0.16 to +0.02 points, every interval includes zero; the 12-month plan gets slightly worse). (5) **Forecast ranges**: 80% ranges from earlier folds' errors contain 83% (month), 86% (quarter) and 87% (year) of the actual values, and are wide (high end about 3 times the low end for a month or quarter, about 2 times for a year); the dashboard page shows them per company. (3) **FY2026 data** (Oct 2025 to Jun 2026) is not in the repository, so no fourth test year was added; PROGRESS.md lists the steps. **Nothing from 9f changes the adopted model;** the useful new outputs are the ranges and the evidence that the summed adopted forecasts remain the best way to read the quarter and year.

Whole decade for Target B (Phase 9g, `src/targetb_history.py`, `src/run_targetb_history.py`, `results/targetb_history/`): the stack series were rebuilt from FY2010 to FY2025 (192 months) and Target B was retrained with the training start moved back to FY2016, FY2013 and FY2010, on the same 27 test labels (origins Sep 2022, Sep 2023, Sep 2024). **Best accuracy stays 55.6% at every start** (Always Stable: 48.1%), macro-F1 falls from 0.389 (FY2020 start) to 0.362 (FY2010), and the winning model changes (logistic regression for FY2020, random forest for FY2013 and FY2010; logistic regression drops to 29.6% with the full decade). The stack mix changed a lot (Software-Other 90% of positions in FY2010 against about 65% now, IT-Analyst 39% in FY2012 against under 3% now), so old labels do not transfer cleanly. A supporting check at 25 monthly origins (225 overlapping labels, classifier route only) shows the random forest with the long history at 63-64% accuracy against 57.8% for Always Stable and 42% with the FY2020 start, with about 53-56% of its Declining calls right; those labels overlap and four starts were compared, so it is not enough to adopt. **Nothing changes in the adopted Target B.**

Dashboard (Phase 8, `dashboard/app.py`): six pages (overview, company forecast with the 2026 range, month/quarter/year error view, stack calls with the hire/hold/reskill rule, client risk list, how to read this). It only reads the saved results, so it opens in seconds; run `streamlit run dashboard/app.py`. Charts in `results/phase8/`.

Revenue (Phase 7, optional, `notebooks/06_revenue.ipynb`, 8 companies with public revenue): adding parent-company annual revenue to Ridge does **not** help (next month MAE 221 to 226, p = 0.21; yearly planning 238 to 284, p = 0.018 worse). Revenue is not used in the final model.

## 5. Challenges and how we handled them
| Challenge | What happened | Fix |
|---|---|---|
| Kaggle LinkedIn data unusable | No consistent company-level counts over time | Switched to DOL H-1B data |
| Wrong assumption about Q4 files | We assumed Q4 holds the whole year; each file holds only its own quarter | Download all four quarters of every year; added a months-per-year coverage check |
| Overlapping and duplicate files | Some files repeat earlier cases | De-duplicate by case number |
| Huge files with blank rows | 50-290 MB files with ~500k formatted empty rows | Streaming reader, blank-row filter |
| Changing column names | The "H-1B dependent" column has 3 spellings | Alias table per field |
| Damaged downloads | FY2020 Q3 and FY2022 Q2 are truncated | Combiner skips and reports unreadable files; files to be re-downloaded |
| File size limits | GitHub allows 100 MB per file | Outputs split by year or gzipped; raw files excluded |
| Split company names | Amazon appears under 6+ keys | Merge names before choosing the top 10 |
| Product vs consulting companies | Ranking by size picks Amazon, Qualcomm, ServiceNow | Top 10 chosen from IT consultancies only |
| Older data (FY2010-FY2019) did not help | Company renames changed series (Infosys was Infosys Technologies, iGate became Capgemini); old years behave differently | Merged renames, tested training starts FY2010, FY2013, FY2016, FY2020 on the same folds; older starts were worse, so the window stays FY2020 to FY2025 |
| Remaining error after Phase 4 | Error is variance, not bias; few features or pools helped | Compared 20+ variants with a paired bootstrap, adopted only the wide-pool Ridge in the average (small gain), reported the rest as no gain |
| Policy shift in 2026 | New H-1B fee changes demand | Flag feature, intervals, separate stress test (it shows normal-year models over-forecast by 97%) |
| Few Target B labels | 9 stacks x 3 origins = 27 labels | Report as indicative, show threshold sensitivity, two routes plus an "Uncertain" flag |
| Label leakage in a direct classifier | A 12-month label looks into the test year | Purge: train only on origins whose label window ends before the test origin; tested |
| Churn is not observed | No contract data | Proxy (drop to half or less); name changes counted as churn and stated as a limit |
| Level is a proxy | Architect wage is below Senior | Report level as a title/wage proxy, not true seniority |

## 6. Repository layout
```
combiner/            Java combiner, how-to, synthetic tests
data/processed/h1b/  clean tables + combine_report.txt (audit trail)
data/processed/panels/ market_panel.csv, company_panel.csv (Phase 1)
config.yaml          settings for the whole pipeline (top 10, folds, features)
data/processed/h1b_fy2010_2019/  combined FY2010-FY2019 monthly table + one combine report per year (Phase 9b)
src/                 targetb_history.py + run_targetb_history.py (Phase 9g), planning.py + run_planning.py (Phase 9f), more_targets.py + run_targets20.py (Phase 9c), history.py + run_history.py (Phase 9b), panels.py, evaluate.py, models.py + run_models.py, stress.py + run_stress.py, targetb.py + split.py + churn.py + run_phase6.py, revenue.py, optimize.py + run_optimize.py; dashboard/ (app.py, data.py)
tests/               integrity and leakage tests
notebooks/           00_eda ... 03_models_walkforward, 04_stress_test, 05_joint_targets, 06_revenue, 07_accuracy_optimization (.ipynb)
results/             EDA_FINDINGS.md, raw_feature_profile.csv, eda/, phase1/ ... phase3/, phase5/ (stress test), phase6/ (Target B, split, churn), phase7/ (revenue), baseline/ (frozen Phase 3 scores), optimization/ (Phase 9), history/ (Phase 9b), targets20/ (Phase 9c), planning/ (Phase 9f), targetb_history/ (Phase 9g)
data/external/       revenue_annual.csv (public revenue figures with source URLs)
PROJECT_PLAN.md      full plan, phases, decisions
requirements.txt     Python dependencies
```

## 7. How to reproduce
1. Download all quarterly files FY2020 - latest from the DOL link above (steps in `combiner/README_H1B.md`).
2. `java -Xmx8g combiner/H1BCombiner.java <raw_folder> <output_folder>` (about 5-6 minutes for 25 files).
3. `pip install -r requirements.txt`, then open `notebooks/00_eda.ipynb`.
4. Models and results (about 2 minutes): `python -m src.run_models`, `python -m src.run_stress`, `python -m src.run_phase6`; tests: `python -m pytest tests`.
5. Accuracy optimization (Phase 9; each step can take several minutes): `python -m src.run_optimize run` (variants), `compare`, `confirm`, `adopt`; the adopted forecasts are in `results/optimization/adopted_predictions.csv`.
6. Longer history (Phase 9b): `python -m src.run_history run --start-fy 2016 --fold fold1` (one start and fold per call, about 80 s), then `python -m src.run_history compare`.
7. Twenty companies (Phase 9c): `python -m src.run_targets20 run --fold fold1 --part pooled` and `--part ts` for each fold, then `python -m src.run_targets20 compare`.
8. Planning ideas (Phase 9f, a minute in total): `python -m src.run_planning fold0`, `features`, `direct`, then `compare` (writes `results/planning/*.csv`).
9. Target B with a longer history (Phase 9g, about 3 minutes): `python -m src.run_targetb_history run --start-fy 2020` (also 2016, 2013, 2010), `dense --start-fy ...`, then `compare` (writes `results/targetb_history/*.csv`).
9. Dashboard: `streamlit run dashboard/app.py`. On a Mac where `pip` or `streamlit` is not found, use a virtual environment once: `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`, then `streamlit run dashboard/app.py` (open `http://localhost:8501`, page "Month, quarter or year?"). Next time only `source venv/bin/activate` is needed. `venv/` is git-ignored.

## 8. Limitations
- Counts are H-1B certified worker positions, a proxy for hiring demand and not total hiring.
- Stack and level come from keyword rules; about 59-70% of positions have generic titles (`Software-Other`).
- FY2020 and FY2022 are incomplete until the two files are re-downloaded; FY2026 covers Jul-Sep only.
- Yearly revenue is not in this source; the optional revenue test (Phase 7) uses public figures for 8 of 10 companies and finds no gain.

## 9. References
- US Department of Labor, Office of Foreign Labor Certification, LCA Programs disclosure data: https://www.dol.gov/agencies/eta/foreign-labor/performance
- Project plan: `PROJECT_PLAN.md`
