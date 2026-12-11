# Model documentation
See `RESEARCH_METHODOLOGY.md` for equations. Modules: `models/cointegration.py` (engle_granger, half_life, rolling_z), `models/regime.py` (fit_ms_ar, regime_summary, regime_filter), `models/bds_test.py`, `analytics/strategy.py`, `analytics/performance.py`.
Known modelling notes: the AR(1) fit consumes the first return, so probabilities start one day later; if the optimiser fails the app uses the VIX<threshold rule and shows a warning; the half-life uses an AR(1) on the spread.
