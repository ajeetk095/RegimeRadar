"""
Student B, the Arbitrageur: Engle-Granger two-step cointegration test and hedge ratio.

Step 1: OLS  P1_t = alpha + beta * P2_t + e_t.   Step 2: ADF test on the residual spread e_t (Engle and Granger 1987).
The notebook z-scores the spread with its FULL-SAMPLE mean and standard deviation. That is kept as the default
(`full_sample`) so the submitted numbers reproduce; a `rolling` z-score is offered as a documented, look-ahead-free extension.
Note: ADF critical values on estimated residuals are strictly the Engle-Granger/MacKinnon values, which are more negative than
the plain ADF ones that statsmodels' `adfuller` prints. `coint_pvalue` below reports the proper residual-based p-value.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


def engle_granger(price1: pd.Series, price2: pd.Series, name1: str = "P1", name2: str = "P2") -> dict:
    y = price1.astype(float)
    x = price2.astype(float)
    ols = sm.OLS(y, sm.add_constant(x)).fit()
    alpha, beta = float(ols.params.iloc[0]), float(ols.params.iloc[1])
    spread = (y - (alpha + beta * x)).rename("spread")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(spread, autolag="AIC")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            eg_stat, eg_p, eg_crit = coint(y, x, trend="c", autolag="aic")
    except Exception:  # noqa: BLE001 - keep the notebook's quantities even if the extra test cannot run
        eg_stat, eg_p, eg_crit = np.nan, np.nan, [np.nan] * 3
    z = ((spread - spread.mean()) / spread.std()).rename("z_score")
    return {
        "alpha": alpha, "beta": beta, "r_squared": float(ols.rsquared), "spread": spread, "z_score": z,
        "adf_stat": float(adf_stat), "adf_pvalue": float(adf_p), "adf_lags": int(adf_lags), "adf_nobs": int(adf_nobs),
        "adf_crit": {k: float(v) for k, v in adf_crit.items()},
        "coint_stat": float(eg_stat), "coint_pvalue": float(eg_p), "coint_crit": [float(c) for c in eg_crit],
        "cointegrated_at_5pct": bool(adf_p < 0.05), "name1": name1, "name2": name2, "n_obs": int(len(y)),
    }


def half_life(spread: pd.Series) -> float:
    """Ornstein-Uhlenbeck half-life in trading days from  dS_t = a + b S_{t-1} + e  (half-life = -ln2 / ln(1+b)). NaN if not mean-reverting."""
    s = spread.dropna()
    ds = s.diff().dropna()
    lag = s.shift(1).loc[ds.index]
    b = sm.OLS(ds, sm.add_constant(lag)).fit().params.iloc[1]
    return float(-np.log(2) / np.log(1 + b)) if -1 < b < 0 else float("nan")


def rolling_z(spread: pd.Series, window: int) -> pd.Series:
    """Look-ahead-free z-score: each day uses only that day's and the previous window-1 observations."""
    m = spread.rolling(window, min_periods=window).mean()
    s = spread.rolling(window, min_periods=window).std()
    return ((spread - m) / s).rename("z_score")


def zscore_for(eg: dict, mode: str, window: int) -> pd.Series:
    if mode == "rolling":
        return rolling_z(eg["spread"], window)
    return eg["z_score"]
