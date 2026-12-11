"""
Student A, the Strategy Critic: BDS test (Brock, Dechert and Scheinkman 1996) on the AR(1) residuals of the baseline strategy's
daily returns. Fitting the AR(1) first removes the linear autocorrelation a threshold rule mechanically creates, so what remains
is non-linear dependence. Flat days (no position) are dropped, as in the notebook, because the test assumes a continuous series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import bds


def bds_on_strategy(returns: pd.Series, max_dim: int = 4, eps_multiples=(0.5, 1.0, 1.5, 2.0), min_obs: int = 100) -> dict:
    r = returns.replace([np.inf, -np.inf], np.nan).dropna()
    r = r[r != 0]
    if len(r) < min_obs:
        raise ValueError(f"Only {len(r)} non-zero return days; at least {min_obs} are needed for a meaningful BDS test.")
    X = sm.add_constant(r.shift(1).dropna())
    y = r.loc[X.index]
    ar = sm.OLS(y, X).fit()
    resid = ar.resid.rename("ar1_residual")
    sigma = float(resid.std())
    rows = []
    for k in eps_multiples:
        stat, pval = bds(resid.values, max_dim=max_dim, epsilon=k * sigma)
        stat, pval = np.atleast_1d(stat), np.atleast_1d(pval)
        for i, m in enumerate(range(2, max_dim + 1)):
            rows.append({"m": m, "epsilon_multiple": k, "bds_stat": float(stat[i]), "p_value": float(pval[i])})
    table = pd.DataFrame(rows)
    return {"ar_coef": float(ar.params.iloc[1]), "ar_pvalue": float(ar.pvalues.iloc[1]), "ar_r2": float(ar.rsquared),
            "residual": resid, "table": table, "n_obs": int(len(resid)),
            "share_rejecting": float((table["p_value"] < 0.05).mean()),
            "pivot": table.pivot(index="m", columns="epsilon_multiple", values="bds_stat")}
