# Research methodology
1. OLS `P1 = a + b*P2 + e`; ADF on `e` (statsmodels `adfuller`, AIC lag). The Engle-Granger `coint` p-value (residual-based critical values) is also shown; it is more conservative than the plain ADF p-value the assignment requests.
2. z-score of the spread: full-sample mean/std (notebook default, look-ahead) or rolling window (option).
3. MS-AR: `MarkovAutoregression(k=2, order=1, switching AR and variance)` on SPY log returns. Low-vol regime = the lower estimated sigma. Smoothed (Kim smoother, look-ahead) or filtered (real-time) probabilities.
4. Strategy 1: long spread z<-2, short z>+2, exit at z crossing 0. Strategy 2: same, active only while P(Low-Vol)>threshold; default force-flat when the filter turns off (notebook), `let_run` option.
5. Returns: previous position x daily spread change / previous gross notional (|P1|+|beta||P2|); cost = bps x notional at each position change. "Number of Trades" counts position changes.
6. Metrics: cumulative return, Sharpe=mean/std*sqrt(252) (rf=0), max drawdown, trades, % time active.
7. BDS on AR(1) residuals of non-zero Strategy 1 returns; m=2..4, eps=0.5..2 sigma.
8. Hypothesis SUPPORTED only if Sharpe rises AND drawdown shrinks.
Extensions (clearly labelled): filtered probabilities, rolling z, let_run exit, threshold/cost sweeps, persistence-matched placebo regimes.
