"""
Student C, the Regime Detective: two-regime Markov-switching AR(1) model for SPY log returns (Hamilton 1989).

    r_t = mu_{S_t} + phi_{S_t} r_{t-1} + e_t,   e_t ~ N(0, sigma^2_{S_t}),   P(S_t = j | S_{t-1} = i) = p_ij

Smoothed probabilities P(S_t | all data) use the whole sample (Kim 1994 smoother) and therefore look into the future; the
filtered probabilities P(S_t | data through t) are what a live system could know. Both are returned so the difference can be shown.
If the optimiser fails, `fit_regime` raises `RegimeFitError` and the caller must use the assignment's VIX fallback explicitly.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


class RegimeFitError(RuntimeError):
    pass


def fit_ms_ar(returns: pd.Series, k_regimes: int = 2, order: int = 1):
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

    r = returns.dropna().astype(float)
    if len(r) < 250:
        raise RegimeFitError(f"Only {len(r)} return observations; the Markov-switching model needs at least 250.")
    mod = MarkovAutoregression(r.reset_index(drop=True), k_regimes=k_regimes, order=order, switching_ar=True, switching_variance=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = mod.fit(method="lbfgs", maxiter=1000, disp=False)
        except Exception as exc:  # noqa: BLE001
            raise RegimeFitError(f"Optimiser error: {type(exc).__name__}: {str(exc)[:120]}") from exc
    retvals = getattr(res, "mle_retvals", None)
    if isinstance(retvals, dict) and not retvals.get("converged", True):
        raise RegimeFitError("The optimiser did not report convergence.")
    if not np.isfinite(res.llf):
        raise RegimeFitError("Non-finite log-likelihood.")
    return res, r.index[order:]      # an AR(order) model consumes the first `order` observations


def _p(params: pd.Series, name: str, pos: int) -> float:
    try:
        return float(params[name])
    except (KeyError, TypeError):
        return float(params.iloc[pos])


def regime_summary(returns: pd.Series) -> dict:
    """Fit once and return parameters, probabilities and diagnostics. Low-vol regime is identified from the estimated sigmas."""
    res, idx = fit_ms_ar(returns)
    p = res.params
    const = [_p(p, "const[0]", 0), _p(p, "const[1]", 1)]
    ar = [_p(p, "ar.L1[0]", 2), _p(p, "ar.L1[1]", 3)]
    sig = [float(np.sqrt(_p(p, "sigma2[0]", 4))), float(np.sqrt(_p(p, "sigma2[1]", 5)))]
    low = 0 if sig[0] < sig[1] else 1
    high = 1 - low
    p00 = _p(p, "p[0->0]", 6)
    p10 = _p(p, "p[1->0]", 7)
    tm = np.asarray(res.regime_transition)[..., 0] if np.asarray(res.regime_transition).ndim == 3 else np.asarray(res.regime_transition)
    stay_prob = [float(tm[0, 0]), float(tm[1, 1])]       # tm[i, j] = P(S_t = i | S_{t-1} = j)
    smoothed = pd.Series(np.asarray(res.smoothed_marginal_probabilities[low]), index=idx, name="p_low_vol_smoothed")
    filtered = pd.Series(np.asarray(res.filtered_marginal_probabilities[low]), index=idx, name="p_low_vol_filtered")
    table = pd.DataFrame({
        "Daily mean return": [const[low], const[high]],
        "AR(1) coefficient": [ar[low], ar[high]],
        "Daily volatility": [sig[low], sig[high]],
        "Annualised volatility": [sig[low] * np.sqrt(252), sig[high] * np.sqrt(252)],
        "P(stay in regime)": [stay_prob[low], stay_prob[high]],
        "Expected duration (days)": [1 / (1 - stay_prob[low]), 1 / (1 - stay_prob[high])],
    }, index=["Low Volatility", "High Volatility"])
    return {"table": table, "smoothed_low": smoothed, "filtered_low": filtered, "low_state": int(low),
            "llf": float(res.llf), "aic": float(res.aic), "bic": float(res.bic), "nobs": int(res.nobs),
            "params": {k: float(v) for k, v in p.items()}, "pvalues": {k: float(v) for k, v in res.pvalues.items()},
            "transition_matrix": tm.tolist(), "p_stay_raw": [p00, p10]}


def regime_filter(p_low: pd.Series | None, vix: pd.Series | None, index: pd.DatetimeIndex, source: str, threshold: float,
                  vix_threshold: float) -> tuple[pd.Series, str]:
    """Boolean 'Strategy 2 may trade' series aligned to `index`, and a human-readable rule description."""
    if source == "ms_ar":
        if p_low is None:
            raise RegimeFitError("No regime probabilities are available (the Markov-switching fit failed).")
        on = p_low.reindex(index).ffill() > threshold
        return on.fillna(False).astype(bool).rename("filter_on"), f"P(Low-Vol) > {threshold:.0%} (Markov-switching AR)"
    if vix is None:
        raise RegimeFitError("The VIX fallback rule needs a VIX series, but none is loaded.")
    on = vix.reindex(index).ffill() < vix_threshold
    return on.fillna(False).astype(bool).rename("filter_on"), f"VIX < {vix_threshold:g} (assignment fallback)"
