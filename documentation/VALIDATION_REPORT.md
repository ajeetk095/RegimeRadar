# Validation report
## Reproduced by test (offline)
- Notebook functions (`engle_granger_pairs_test`, `build_strategy1/2_positions`, `strategy_returns_from_positions`, `backtest_summary`, `bds_test_on_strategy_residuals`) are executed from the notebook source on the synthetic dataset and compared with the library: identical hedge ratio, ADF, z-scores, positions, returns, trade counts, summary metrics and BDS statistics (`tests/test_notebook_parity.py`).
- Hand-computed cost accounting, entry/exit rules, force-flat vs let-run, parameter recovery of cointegration, VIX rule, upload validation.
## Not reproduced here
- The notebook's real-data results (hedge ratio 3.6380, ADF -3.6085, S1 18.26% / 0.500 / -7.31% / 7 trades, S2 10.69% / 0.601 / -3.44% / 9 trades, 71.2% active). The build environment could not reach Yahoo/FRED. They appear in the app only as a static, labelled reference and are compared with a live run when the user runs the default settings on real gold data. Do that after deployment.
## Report vs notebook discrepancies (documented, not silently corrected)
1. Report §5.2 attributes ~95% inactivity to Strategy 1; it is Strategy 2's filter.
2. Report §5.3 quotes active-day std 0.71% -> 0.41%; the notebook printed 0.0075 -> 0.0041.
3. Figure captions say "rolling" z-score; notebook uses full-sample mean/std.
4. Q2 answer says "Sharpe ratio" where the hedge ratio/ADF statistic is meant.
5. Notebook prints -29% trade change while the summary says "traded 29% more often" (9 vs 7 is +29%).
6. Trade counts count position changes (round trip = 2).
7. Notebook cell 4 contained a hard-coded FRED key (redacted in the repo copy; rotate it).
