"""Single registry of figure and table numbers so captions and the written discussion always agree."""
FIGURES = {
    "prices": (1, "Adjusted close prices of the selected pair (USD)."),
    "spread": (2, "Spread of the pair after hedging with the estimated hedge ratio (USD)."),
    "zscore": (3, "Normalized spread (z-score) with the entry and exit levels."),
    "regime_price": (4, "SPY price coloured by the more probable volatility regime."),
    "regime_prob": (5, "Probability of the low-volatility regime against the activation threshold."),
    "bds": (6, "BDS z-statistics of Strategy 1 residuals by embedding dimension and neighbourhood size; |z| above 1.96 rejects independence at 5%."),
    "resid": (7, "Distribution of the AR(1) residuals of Strategy 1 daily returns."),
    "equity": (8, "Growth of $1 after transaction costs: Strategy 1 (always on) versus Strategy 2 (regime-filtered); shading marks days the filter was off."),
    "drawdown": (9, "Drawdown from the running peak for both strategies."),
    "filter": (10, "Regime-filter state of Strategy 2 (ON means trading is allowed)."),
    "postmortem": (11, "March 2020 post-mortem window: cumulative return, spread z-score and filter state."),
}
TABLES = {
    "perf": (1, "Performance statistics of both strategies after transaction costs."),
    "regime": (2, "Estimated parameters of each volatility regime."),
    "claims": (3, "Evidence behind the claimed improvements of the regime filter."),
}


def fig_label(key: str) -> str:
    return f"Figure {FIGURES[key][0]}"


def fig_caption(key: str) -> str:
    n, c = FIGURES[key]
    return f"Figure {n}. {c}"


def table_label(key: str) -> str:
    return f"Table {TABLES[key][0]}"


def table_caption(key: str) -> str:
    n, c = TABLES[key]
    return f"Table {n}. {c}"
