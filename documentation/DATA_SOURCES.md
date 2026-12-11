# Data sources
| Mode | Source | Status label | Notes |
|---|---|---|---|
| Live | Yahoo Finance via yfinance (SPY, pair ETFs, ^VIX) | Latest / Historical | End-of-day, delayed; `end` is exclusive (2021-12-31 returns to 2021-12-30). |
| Live VIX fallback | FRED VIXCLS (API key if present, else public fredgraph.csv) | same | Only if Yahoo VIX fails. |
| Simulated | Port of the notebook's synthetic generator (seed 42) | SIMULATED | Not market data. 1304 business days vs 1258 real trading days. |
| Upload | User CSV | UPLOADED | Validated: dates, positivity, duplicates, size. |
Cleaning: sort, drop duplicate dates, forward-fill gaps, align VIX, minimum 500 rows. Quality report shown on the Data page. No values are ever substituted when a provider fails.

## Live Simulation page
Always Yahoo Finance (adjusted closes) with VIX from Yahoo, else FRED. Window end is tomorrow (yfinance end is exclusive) so the latest bar is included; daily bars may lag during market hours. Downloads are cached for 10 minutes. The 30-year request starts 30 years before today; the run begins on the first day all three tickers exist, and the page says so. Only FRED_API_KEY is read; EIA, Alpha Vantage, FMP, Polygon and OilPriceAPI keys belong to the commodity/risk project and are not used here.
