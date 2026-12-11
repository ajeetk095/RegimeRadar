"""Post-mortem, evidence-based improvement claims and robustness analyses (extensions are labelled as such in the UI)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .strategy import positions_regime_filtered, returns_from_positions, summarize


def window_mask(index: pd.DatetimeIndex, window: tuple[str, str]) -> np.ndarray:
    return (index >= pd.Timestamp(window[0])) & (index <= pd.Timestamp(window[1]))


def post_mortem(run: dict, window: tuple[str, str]) -> dict:
    """Strategy 1 vs 2 inside a stress window (default 15 Feb - 15 May 2020), each rebased to 1 at the window start."""
    c1, c2 = run["sum1"]["cum"], run["sum2"]["cum"]
    m = window_mask(c1.index, window)
    if m.sum() < 5:
        raise ValueError("The post-mortem window has fewer than 5 trading days inside the loaded data.")
    r1, r2 = c1[m] / c1[m].iloc[0], c2[m] / c2[m].iloc[0]
    f = run["filter_on"][m]
    dd1 = float((r1 / r1.cummax() - 1).min())
    dd2 = float((r2 / r2.cummax() - 1).min())
    return {"cum1": r1, "cum2": r2, "filter": f, "mask": m, "inactive_share": float(1 - f.mean()),
            "s1_return": float(r1.iloc[-1] - 1), "s2_return": float(r2.iloc[-1] - 1), "s1_window_drawdown": dd1,
            "s2_window_drawdown": dd2, "n_days": int(m.sum())}


def improvement_claims(run: dict, pm: dict) -> dict:
    """The three evidence-based statements the assignment asks for, computed from this run (never typed in)."""
    s1, s2 = run["sum1"]["stats"], run["sum2"]["stats"]
    dd1, dd2 = s1["Maximum Drawdown (%)"], s2["Maximum Drawdown (%)"]
    dd_reduction = (abs(dd1) - abs(dd2)) / abs(dd1) if dd1 else float("nan")
    t1, t2 = s1["Number of Trades"], s2["Number of Trades"]
    trade_change = (t2 - t1) / t1 if t1 else float("nan")
    cost1, cost2 = float(run["ret1"]["cost_returns"].sum()), float(run["ret2"]["cost_returns"].sum())
    a1, a2 = run["ret1"]["returns"], run["ret2"]["returns"]
    v1, v2 = float(a1[a1 != 0].std()), float(a2[a2 != 0].std())
    return {"dd_reduction": dd_reduction, "dd1": dd1, "dd2": dd2, "trade_change": trade_change, "trades1": t1, "trades2": t2,
            "cost_drag1": cost1, "cost_drag2": cost2, "active_vol1": v1, "active_vol2": v2,
            "active_vol_change": (v2 - v1) / v1 if v1 else float("nan"),
            "sharpe_improved": s2["Annualized Sharpe Ratio"] > s1["Annualized Sharpe Ratio"],
            "drawdown_improved": dd2 > dd1, "return_lower": s2["Cumulative Return"] < s1["Cumulative Return"],
            "pm_inactive": pm["inactive_share"], "pm_s1": pm["s1_return"], "pm_s2": pm["s2_return"]}


def verdict(claims: dict) -> str:
    if claims["sharpe_improved"] and claims["drawdown_improved"]:
        return "SUPPORTED: higher Sharpe ratio AND smaller maximum drawdown than the always-on strategy."
    if claims["sharpe_improved"] or claims["drawdown_improved"]:
        return "PARTIALLY SUPPORTED: improvement on only one of the two target metrics."
    return "NOT SUPPORTED in this sample."


# ----------------------------------------------------------------------------------------------- robustness (extensions)
def _stats(pos2, price1, price2, beta, spread, cost_bps, rf, active):
    r = returns_from_positions(pos2, price1, price2, beta, spread, cost_bps)
    s = summarize(r["returns"], r["n_trades"], active, rf)["stats"]
    return s


def threshold_sweep(z, p_low, price1, price2, beta, spread, entry_z, exit_z, cost_bps, exit_mode, rf,
                    thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        f = (p_low.reindex(z.index).ffill() > th).fillna(False)
        pos = positions_regime_filtered(z, f, entry_z, exit_z, exit_mode)
        s = _stats(pos, price1, price2, beta, spread, cost_bps, rf, float(f.mean()))
        rows.append({"P(Low-Vol) threshold": th, **s})
    return pd.DataFrame(rows).set_index("P(Low-Vol) threshold")


def cost_sweep(z, filter_on, run_pos1, price1, price2, beta, spread, entry_z, exit_z, exit_mode, rf,
               costs=(0, 5, 10, 20, 30)) -> pd.DataFrame:
    from .strategy import positions_always_on
    rows = []
    p1 = positions_always_on(z, entry_z, exit_z)
    p2 = positions_regime_filtered(z, filter_on, entry_z, exit_z, exit_mode)
    for c in costs:
        s1 = summarize(returns_from_positions(p1, price1, price2, beta, spread, c)["returns"], 0, None, rf)["stats"]
        s2 = summarize(returns_from_positions(p2, price1, price2, beta, spread, c)["returns"], 0, None, rf)["stats"]
        rows.append({"Cost (bps)": c, "S1 Sharpe": s1["Annualized Sharpe Ratio"], "S2 Sharpe": s2["Annualized Sharpe Ratio"],
                     "S1 return": s1["Cumulative Return"], "S2 return": s2["Cumulative Return"],
                     "S1 max DD": s1["Maximum Drawdown (%)"], "S2 max DD": s2["Maximum Drawdown (%)"]})
    return pd.DataFrame(rows).set_index("Cost (bps)")


def placebo_filters(z, price1, price2, beta, spread, entry_z, exit_z, cost_bps, exit_mode, rf, p_stay_low: float,
                    p_stay_high: float, n: int = 300, seed: int = 11) -> dict:
    """Data-snooping check: draw random two-state Markov regime paths with the SAME persistence as the fitted model, run Strategy 2
    with each, and see how often chance alone gives a Sharpe ratio / drawdown at least as good as the real filter's."""
    rng = np.random.default_rng(seed)
    T = len(z)
    sh, dd = [], []
    for _ in range(n):
        s = np.empty(T, dtype=bool)
        state = rng.random() < (1 - p_stay_high) / ((1 - p_stay_low) + (1 - p_stay_high))   # stationary P(low)
        u = rng.random(T)
        for t in range(T):
            s[t] = state
            state = (u[t] < p_stay_low) if state else (u[t] >= p_stay_high)
        f = pd.Series(s, index=z.index)
        pos = positions_regime_filtered(z, f, entry_z, exit_z, exit_mode)
        st = _stats(pos, price1, price2, beta, spread, cost_bps, rf, float(f.mean()))
        sh.append(st["Annualized Sharpe Ratio"])
        dd.append(st["Maximum Drawdown (%)"])
    return {"sharpe": np.array(sh), "max_dd": np.array(dd)}
