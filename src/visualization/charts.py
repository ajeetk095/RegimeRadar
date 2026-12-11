"""Plotly charts (dark theme). Every chart has a title, axis titles with units, a legend and hover detail."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG, GRID, TEXT = "#0B1220", "#1F2937", "#E5E7EB"
BLUE, GREEN, RED, AMBER, PURPLE, GREY = "#4FA3FF", "#34D399", "#F2545B", "#F5B841", "#A78BFA", "#9CA3AF"


def style(fig: go.Figure, title: str, subtitle: str = "", height: int = 380, ytitle: str = "", xtitle: str = "Date") -> go.Figure:
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{GREY}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(title=dict(text=t, x=0.01, y=0.97, xanchor="left", yanchor="top"), height=height, paper_bgcolor=BG,
                      plot_bgcolor=BG, font=dict(color=TEXT, family="IBM Plex Sans, sans-serif", size=12), hovermode="x unified",
                      margin=dict(l=60, r=24, t=88 if subtitle else 62, b=48),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=GRID, title_text=xtitle, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, title_text=ytitle, zeroline=False)
    return fig


def _off_runs(flag: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous runs where the regime filter is OFF."""
    off = (~flag.astype(bool)).values
    runs, start = [], None
    for i, v in enumerate(off):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((flag.index[start], flag.index[i - 1]))
            start = None
    if start is not None:
        runs.append((flag.index[start], flag.index[-1]))
    return runs


def shade_off(fig: go.Figure, flag: pd.Series, row=None, col=None) -> go.Figure:
    for a, b in _off_runs(flag)[:150]:
        kw = dict(x0=a, x1=b, fillcolor="rgba(242,84,91,0.12)", line_width=0, layer="below")
        fig.add_vrect(**kw, row=row, col=col) if row else fig.add_vrect(**kw)
    return fig


def pair_prices(px: pd.DataFrame, t1: str, t2: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=px.index, y=px[t1], name=t1, line=dict(color=AMBER, width=1.5), secondary_y=False)
    fig.add_scatter(x=px.index, y=px[t2], name=t2, line=dict(color=PURPLE, width=1.5), secondary_y=True)
    style(fig, f"{t1} vs {t2} price levels", "Each leg has its own axis so both are readable", 380, xtitle="Date")
    fig.update_yaxes(title_text=f"{t1} price (USD)", secondary_y=False, gridcolor=GRID)      # after style(), which resets axis titles
    fig.update_yaxes(title_text=f"{t2} price (USD)", secondary_y=True, showgrid=False)
    return fig


def single_price(s: pd.Series, name: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=s.index, y=s, name=name, line=dict(color=BLUE, width=1.4)))
    return style(fig, f"{name} price level", "", 320, f"{name} price (USD)")


def spread_chart(spread: pd.Series, beta: float, t1: str, t2: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=spread.index, y=spread, name="Spread", line=dict(color=BLUE, width=1.3)))
    fig.add_hline(y=float(spread.mean()), line=dict(color=GREY, dash="dash"), annotation_text="sample mean", annotation_position="top left")
    return style(fig, f"Cointegrating spread: {t1} − {beta:.3f} × {t2}", "OLS residual in USD (alpha removed)", 340, "Spread (USD)")


def z_chart(z: pd.Series, entry: float, exit_: float, pos: pd.Series | None = None, title="Normalised spread (z-score)") -> go.Figure:
    fig = go.Figure(go.Scatter(x=z.index, y=z, name="Z-score", line=dict(color=BLUE, width=1.3)))
    for lvl, nm in ((entry, f"+{entry:g} entry"), (-entry, f"−{entry:g} entry")):
        fig.add_hline(y=lvl, line=dict(color=RED, dash="dash", width=1), annotation_text=nm, annotation_position="top left")
    fig.add_hline(y=exit_, line=dict(color=GREY, dash="dot", width=1), annotation_text=f"exit {exit_:g}", annotation_position="bottom left")
    if pos is not None:
        for side, colr in ((1, GREEN), (-1, AMBER)):
            m = pos.reindex(z.index) == side
            fig.add_scatter(x=z.index[m.values], y=z[m.values], mode="markers", marker=dict(size=4, color=colr),
                            name="Long spread" if side == 1 else "Short spread")
    return style(fig, title, "Spread standardised with the chosen z-score method", 340, "Z-score (standard deviations)")


def regime_price(price: pd.Series, p_low: pd.Series, threshold: float | None = None) -> go.Figure:
    pl = p_low.reindex(price.index).ffill()
    high = (1 - pl) > 0.5
    fig = go.Figure()
    fig.add_scatter(x=price.index, y=price.where(~high), mode="markers", marker=dict(size=4, color=GREEN), name="Low-volatility regime")
    fig.add_scatter(x=price.index, y=price.where(high), mode="markers", marker=dict(size=4, color=RED), name="High-volatility regime")
    return style(fig, "SPY price coloured by the dominant regime", "Each day is coloured by the more probable regime (probability above 50%)",
                 380, "SPY price (USD)")


def regime_probability(p_low: pd.Series, threshold: float, label: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=p_low.index, y=1 - p_low, name="P(High-Volatility regime)", fill="tozeroy",
                               line=dict(color=RED, width=1), fillcolor="rgba(242,84,91,0.30)"))
    fig.add_hline(y=1 - threshold, line=dict(color=GREY, dash="dash"),
                  annotation_text=f"Strategy 2 switches off above {1 - threshold:.0%}", annotation_position="top left")
    fig.update_yaxes(range=[0, 1.05])
    return style(fig, f"High-volatility probability ({label})", "", 300, "Probability")


def equity_chart(cum1: pd.Series, cum2: pd.Series, filter_on: pd.Series | None = None, title="Cumulative growth of $1") -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=cum1.index, y=cum1, name="Strategy 1 (Always-On)", line=dict(color=BLUE, width=1.6))
    fig.add_scatter(x=cum2.index, y=cum2, name="Strategy 2 (Regime-Filtered)", line=dict(color=GREEN, width=1.6))
    if filter_on is not None:
        shade_off(fig, filter_on)
    return style(fig, title, "Red shading = Strategy 2 switched off (high-volatility regime)", 400, "Growth of $1 (after costs)")


def drawdown_chart(dd1: pd.Series, dd2: pd.Series) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=dd1.index, y=dd1 * 100, name="Strategy 1 (Always-On)", line=dict(color=BLUE, width=1.2), fill="tozeroy",
                    fillcolor="rgba(79,163,255,0.15)")
    fig.add_scatter(x=dd2.index, y=dd2 * 100, name="Strategy 2 (Regime-Filtered)", line=dict(color=GREEN, width=1.2), fill="tozeroy",
                    fillcolor="rgba(52,211,153,0.15)")
    return style(fig, "Drawdown from the running peak", "", 300, "Drawdown (%)")


def filter_state_chart(flag: pd.Series) -> go.Figure:
    fig = go.Figure(go.Scatter(x=flag.index, y=flag.astype(int), fill="tozeroy", line=dict(width=0, shape="hv"), name="Filter ON (may trade)",
                               fillcolor="rgba(52,211,153,0.35)", hovertemplate="%{x|%Y-%m-%d}: %{y}<extra></extra>"))
    fig.update_yaxes(range=[0, 1.1], tickvals=[0, 1], ticktext=["OFF", "ON"])
    return style(fig, "Strategy 2 regime-filter state", "ON = low-volatility regime, trading allowed", 240, "Filter")


def postmortem_charts(pm: dict, z: pd.Series, entry: float, exit_: float, window: tuple[str, str]) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.45, 0.35, 0.2],
                        subplot_titles=("Growth of $1 (rebased to the window start)", "Spread z-score", "Regime filter (ON = may trade)"))
    fig.add_scatter(x=pm["cum1"].index, y=pm["cum1"], name="Strategy 1 (Always-On)", line=dict(color=BLUE, width=1.6), row=1, col=1)
    fig.add_scatter(x=pm["cum2"].index, y=pm["cum2"], name="Strategy 2 (Regime-Filtered)", line=dict(color=GREEN, width=1.6), row=1, col=1)
    zz = z[pm["mask"]]
    fig.add_scatter(x=zz.index, y=zz, name="Spread z-score", line=dict(color=AMBER, width=1.3), row=2, col=1)
    for lvl in (entry, -entry):
        fig.add_hline(y=lvl, line=dict(color=RED, dash="dash", width=1), row=2, col=1)
    fig.add_hline(y=exit_, line=dict(color=GREY, dash="dot", width=1), row=2, col=1)
    f = pm["filter"]
    fig.add_scatter(x=f.index, y=f.astype(int), fill="tozeroy", line=dict(width=0, shape="hv"), fillcolor="rgba(52,211,153,0.35)",
                    name="Filter ON", row=3, col=1)
    style(fig, f"Post-mortem: {window[0]} to {window[1]}", "", 760)
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    fig.update_yaxes(title_text="Growth of $1", row=1, col=1)           # titles set after style(), which resets them
    fig.update_yaxes(title_text="z (std. dev.)", row=2, col=1)
    fig.update_yaxes(title_text="State", tickvals=[0, 1], ticktext=["OFF", "ON"], range=[0, 1.1], row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    return fig


def bds_chart(pivot: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for eps in pivot.columns:
        fig.add_bar(x=[f"m = {m}" for m in pivot.index], y=pivot[eps], name=f"ε = {eps:g}σ")
    fig.add_hline(y=1.96, line=dict(color=RED, dash="dash"), annotation_text="|z| = 1.96 (5% critical value)", annotation_position="top left")
    fig.update_layout(barmode="group")
    return style(fig, "BDS statistics on the AR(1) residuals of Strategy 1", "Larger than 1.96 rejects independence", 360, "BDS z-statistic",
                 "Embedding dimension")


def acf_like_hist(resid: pd.Series) -> go.Figure:
    fig = go.Figure(go.Histogram(x=resid, nbinsx=50, marker_color=BLUE, name="AR(1) residual"))
    return style(fig, "Distribution of the AR(1) residuals", "Fat tails and clustering are what the BDS test picks up", 300, "Count", "Residual (daily return)")


def sweep_chart(df: pd.DataFrame, cols: list[str], title: str, ytitle: str, xtitle: str, pct=False) -> go.Figure:
    fig = go.Figure()
    palette = [BLUE, GREEN, AMBER, PURPLE]
    for c, colr in zip(cols, palette):
        fig.add_scatter(x=df.index, y=df[c] * (100 if pct else 1), name=c, mode="lines+markers", line=dict(color=colr))
    return style(fig, title, "", 330, ytitle, xtitle)


def placebo_hist(values: np.ndarray, actual: float, title: str, xtitle: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=30, marker_color=GREY, name="Random regime paths"))
    fig.add_vline(x=actual, line=dict(color=GREEN, width=2), annotation_text="Actual regime filter", annotation_position="top")
    return style(fig, title, "Random two-state paths with the same persistence as the fitted regimes", 320, "Number of random paths", xtitle)
