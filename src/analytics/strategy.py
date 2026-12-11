"""
Strategy 1 (Always-On baseline) and Strategy 2 (Regime-Filtered), exactly as specified in the assignment and implemented in the
submitted notebook (`build_strategy1_positions`, `build_strategy2_positions`, `strategy_returns_from_positions`).

Conventions (identical to the notebook):
* position[t] is the END-OF-DAY position decided with the z-score at close of day t and held into day t+1;
* daily P&L = position[t-1] * (spread[t] - spread[t-1]), divided by the previous day's gross notional |P1| + |beta||P2|;
* a transaction cost of `cost_bps` of the previous day's notional is charged on every position CHANGE (an entry or an exit).
  Consequently "Number of Trades" counts position changes, so one completed round trip counts as 2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def positions_always_on(z: pd.Series, entry_z: float = 2.0, exit_z: float = 0.0) -> pd.Series:
    pos = np.zeros(len(z))
    state = 0
    zv = z.values
    for t in range(len(zv)):
        if state == 0:
            if zv[t] < -entry_z:
                state = 1
            elif zv[t] > entry_z:
                state = -1
        elif state == 1 and zv[t] >= exit_z:
            state = 0
        elif state == -1 and zv[t] <= exit_z:
            state = 0
        pos[t] = state
    return pd.Series(pos, index=z.index, name="position")


def positions_regime_filtered(z: pd.Series, filter_on: pd.Series, entry_z: float = 2.0, exit_z: float = 0.0,
                              exit_mode: str = "force_flat") -> pd.Series:
    """Same rule, but new trades need the filter ON. `force_flat` (notebook) closes any open trade the moment the filter turns OFF;
    `let_run` lets an open trade continue to its normal exit."""
    f = filter_on.reindex(z.index).fillna(False).values
    pos = np.zeros(len(z))
    state = 0
    zv = z.values
    for t in range(len(zv)):
        if not f[t] and (exit_mode == "force_flat" or state == 0):
            state = 0
        elif state == 0:
            if zv[t] < -entry_z:
                state = 1
            elif zv[t] > entry_z:
                state = -1
        elif state == 1 and zv[t] >= exit_z:
            state = 0
        elif state == -1 and zv[t] <= exit_z:
            state = 0
        pos[t] = state
    return pd.Series(pos, index=z.index, name="position")


def returns_from_positions(position: pd.Series, price1: pd.Series, price2: pd.Series, beta: float, spread: pd.Series,
                           cost_bps: float = 10.0) -> dict:
    position = position.reindex(price1.index).fillna(0)
    notional = (price1.abs() + abs(beta) * price2.abs()).shift(1)
    gross_pnl = position.shift(1).fillna(0) * spread.diff()
    trade_flag = position.diff().fillna(position.iloc[0]).ne(0)
    cost = trade_flag.astype(float) * (cost_bps / 10000.0) * notional.bfill()
    net = gross_pnl - cost
    daily = (net / notional).fillna(0.0)
    return {"returns": daily.rename("net_return"), "gross_returns": (gross_pnl / notional).fillna(0.0),
            "cost_returns": (cost / notional).fillna(0.0), "n_trades": int(trade_flag.sum()), "trade_flag": trade_flag}


def summarize(returns: pd.Series, n_trades: int, pct_time_active: float | None = None, rf: float = 0.0) -> dict:
    r = returns.fillna(0.0)
    cum = (1 + r).cumprod()
    excess = r - rf / 252
    sd = excess.std()
    dd = cum / cum.cummax() - 1.0
    out = {
        "Cumulative Return": float(cum.iloc[-1] - 1.0),
        "Annualized Sharpe Ratio": float(excess.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
        "Maximum Drawdown (%)": float(dd.min()),
        "Number of Trades": int(n_trades),
    }
    if pct_time_active is not None:
        out["% Time Active"] = float(pct_time_active)
    return {"stats": out, "cum": cum.rename("cumulative"), "drawdown": dd.rename("drawdown")}


def trade_log(position: pd.Series, returns: pd.Series) -> pd.DataFrame:
    """One row per episode (entry to exit). `Net return` sums the daily net returns from the entry day through the exit day, so
    it includes both transaction costs. An episode still open on the last day is flagged `open`."""
    pos = position.fillna(0).values
    idx = position.index
    rows, i, n = [], 0, len(pos)
    while i < n:
        if pos[i] != 0 and (i == 0 or pos[i - 1] != pos[i]):
            side = int(pos[i])
            j = i
            while j + 1 < n and pos[j + 1] == side:
                j += 1
            closed = j + 1 < n
            end = j + 1 if closed else j          # the exit is recorded on the day the position goes flat
            rows.append({"Entry date": idx[i].date(), "Exit date": idx[end].date() if closed else None,
                         "Side": "Long spread" if side == 1 else "Short spread", "Days held": int(end - i),
                         "Net return": float(returns.iloc[i:end + 1].sum()), "Status": "closed" if closed else "open"})
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows, columns=["Entry date", "Exit date", "Side", "Days held", "Net return", "Status"])


def run_both(z: pd.Series, filter_on: pd.Series, price1: pd.Series, price2: pd.Series, beta: float, spread: pd.Series,
             entry_z: float, exit_z: float, cost_bps: float, exit_mode: str, rf: float = 0.0) -> dict:
    p1 = positions_always_on(z, entry_z, exit_z)
    p2 = positions_regime_filtered(z, filter_on, entry_z, exit_z, exit_mode)
    r1 = returns_from_positions(p1, price1, price2, beta, spread, cost_bps)
    r2 = returns_from_positions(p2, price1, price2, beta, spread, cost_bps)
    active = float(filter_on.reindex(z.index).fillna(False).mean())
    s1 = summarize(r1["returns"], r1["n_trades"], 1.0, rf)
    s2 = summarize(r2["returns"], r2["n_trades"], active, rf)
    return {"pos1": p1, "pos2": p2, "ret1": r1, "ret2": r2, "sum1": s1, "sum2": s2, "pct_active": active,
            "filter_on": filter_on.reindex(z.index).fillna(False)}
