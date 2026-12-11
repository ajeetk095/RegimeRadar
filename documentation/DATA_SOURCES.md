# Data sources
| Mode | Source | Status label | Notes |
|---|---|---|---|
| Live | Yahoo Finance via yfinance (SPY, pair ETFs, ^VIX) | Latest / Historical | End-of-day, delayed; `end` is exclusive (2021-12-31 returns to 2021-12-30). |
| Live VIX fallback | FRED VIXCLS (API key if present, else public fredgraph.csv) | same | Only if Yahoo VIX fails. |
| Simulated | Port of the notebook's synthetic generator (seed 42) | SIMULATED | Not market data. 1304 business days vs 1258 real trading days. |
| Upload | User CSV | UPLOADED | Validated: dates, positivity, duplicates, size. |
Cleaning: sort, drop duplicate dates, forward-fill gaps, align VIX, minimum 500 rows. Quality report shown on the Data page. No values are ever substituted when a provider fails.
