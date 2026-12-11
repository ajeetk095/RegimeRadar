"""
Shared Streamlit UI: theme CSS, the global sidebar (data source, pair, dates, strategy rules, realism options, Refresh / Clear /
Reset), data-status banners, metric cards, and the loader that turns a selection into computed results without ever crashing a page.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, replace
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from ..data.providers import DataError, DataStatus
from ..services import model_service as ms
from ..utils.config import (APP_NAME, APP_SHORT, APP_TAGLINE, ASSIGNMENT_END, ASSIGNMENT_START, CHOICES, DEFAULT_SETTINGS, DISCLAIMER,
                            MODE_LIVE, MODE_SIM, MODE_UPLOAD, MODES, PAIR_LABELS, SETTING_SPECS, StrategySettings)

CSS = """
<style>
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
code, .mono { font-family: 'IBM Plex Mono', Consolas, monospace !important; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.rr-card { background:#111827; border:1px solid #1F2937; border-radius:10px; padding:14px 16px; height:100%; min-height:112px; }
.rr-card .lbl { color:#9CA3AF; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em; }
.rr-card .val { color:#E5E7EB; font-size:1.5rem; font-weight:600; font-family:'IBM Plex Mono', Consolas, monospace; margin-top:2px; }
.rr-card .sub { color:#9CA3AF; font-size:0.8rem; margin-top:2px; }
.pill { display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }
.banner { border-radius:8px; padding:10px 14px; margin:4px 0 14px 0; font-size:0.88rem; border:1px solid; }
.banner.sim { background:rgba(245,184,65,0.10); border-color:#F5B841; color:#F5D48A; }
.banner.live { background:rgba(52,211,153,0.08); border-color:#2F8F6B; color:#A7F3D0; }
.banner.hist { background:rgba(79,163,255,0.08); border-color:#2B6CB0; color:#BFDBFE; }
.banner.warn { background:rgba(242,84,91,0.10); border-color:#F2545B; color:#FCA5A5; }
.brand { font-weight:700; font-size:1.05rem; color:#E5E7EB; }
.brand span { color:#4FA3FF; }
.small-muted { color:#9CA3AF; font-size:0.82rem; }
div[data-testid="stMetricValue"] { font-family:'IBM Plex Mono', Consolas, monospace; }
</style>
"""


@dataclass(frozen=True)
class Selection:
    mode: str
    start: str
    end: str
    settings: StrategySettings
    upload: bytes | None = None

    @property
    def args(self):
        return (self.mode, self.start, self.end, self.settings, self.upload)


def page_setup(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"{title} · {APP_SHORT}", page_icon=icon, layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)


def clear_results() -> None:
    """Drop cached results and per-page transient state (chats, simulations); keep the user's selections."""
    try:
        st.cache_data.clear()
    except Exception:  # noqa: BLE001
        pass
    ms.clear_memory_caches()
    for k in list(st.session_state.keys()):
        if k.startswith(("pa_", "chat", "pending_q", "sim_")):
            del st.session_state[k]
    st.toast("Results, chats and saved outputs cleared.")


def reset_all() -> None:
    clear_results()
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.toast("All settings reset to the assignment defaults.")


def _defaults() -> None:
    ss = st.session_state
    ss.setdefault("sel_mode", MODE_LIVE)
    ss.setdefault("sel_pair", "gold")
    ss.setdefault("sel_start", date.fromisoformat(ASSIGNMENT_START))
    ss.setdefault("sel_end", date.fromisoformat(ASSIGNMENT_END))


def sidebar() -> Selection:
    _defaults()
    ss = st.session_state
    d = DEFAULT_SETTINGS
    with st.sidebar:
        st.markdown(f"<div class='brand'>{APP_NAME}</div><div class='small-muted'>MScFE 692 · GWP2</div>",
                    unsafe_allow_html=True)
        st.divider()
        mode = st.radio("Data source", list(MODES), key="sel_mode",
                        help="Live downloads end-of-day prices from Yahoo Finance (FRED for VIX if needed). Simulated is the notebook's "
                             "labelled synthetic fallback. Upload lets you test your own CSV.")
        upload_bytes = None
        if mode == MODE_UPLOAD:
            f = st.file_uploader("Prices CSV", type=["csv"], key="upload_file",
                                 help="Columns: Date, SPY, the two pair tickers, and optionally VIX. Max 5 MB.")
            if f is not None:
                upload_bytes = f.getvalue()
        pair = st.selectbox("ETF pair", list(PAIR_LABELS), format_func=PAIR_LABELS.get, key="sel_pair",
                            help="The assignment asks you to choose ONE pair. The submitted report analysed gold (GLD vs GDX).")
        if mode == MODE_SIM:
            lo, hi = date.fromisoformat(ASSIGNMENT_START), date.fromisoformat(ASSIGNMENT_END)
        else:
            lo, hi = date(2010, 1, 1), date.today()
        for k, dflt in (("sel_start", lo), ("sel_end", hi)):
            if not (lo <= ss[k] <= hi):
                ss[k] = min(max(ss[k], lo), hi)
        c1, c2 = st.columns(2)
        start = c1.date_input("Start", key="sel_start", min_value=lo, max_value=hi)
        end = c2.date_input("End", key="sel_end", min_value=lo, max_value=hi,
                            help="End is exclusive, as in Yahoo Finance; the assignment window 2017-01-01 to 2021-12-31 ends on 2021-12-30.")
        with st.expander("⚙ Strategy rules", expanded=False):
            st.caption("Defaults are the assignment's rules. Change any value and every page recomputes.")
            vals = {}
            for name, (label, lo_, hi_, step, help_) in SETTING_SPECS.items():
                if name in ("vix_threshold",) and ss.get("set_regime_source", d.regime_source) != "vix":
                    continue
                if name == "z_window" and ss.get("set_z_mode", d.z_mode) != "rolling":
                    continue
                dv = getattr(d, name)
                is_int = isinstance(dv, int)
                vals[name] = st.slider(label, int(lo_) if is_int else float(lo_), int(hi_) if is_int else float(hi_), dv,
                                       int(step) if is_int else float(step), key=f"set_{name}", help=help_)
            vals["regime_source"] = st.radio("Regime rule for Strategy 2", list(CHOICES["regime_source"]), key="set_regime_source",
                                             format_func=CHOICES["regime_source"].get,
                                             help="The VIX rule is the assignment's fallback when the Markov-switching model fails.")
        with st.expander("🔬 Realism options (extensions)", expanded=False):
            st.caption("These go beyond the assignment. The defaults reproduce the submitted notebook, including its look-ahead.")
            vals["prob_type"] = st.radio("Regime probability", list(CHOICES["prob_type"]), key="set_prob_type",
                                         format_func=CHOICES["prob_type"].get)
            vals["z_mode"] = st.radio("Spread z-score", list(CHOICES["z_mode"]), key="set_z_mode", format_func=CHOICES["z_mode"].get)
            vals["exit_mode"] = st.radio("When the filter turns off", list(CHOICES["exit_mode"]), key="set_exit_mode",
                                         format_func=CHOICES["exit_mode"].get)
        # sliders hidden by a condition fall back to their defaults
        fields = {k: vals.get(k, getattr(d, k)) for k in ("entry_z", "exit_z", "cost_bps", "active_threshold", "vix_threshold", "z_window",
                                                         "regime_source", "prob_type", "z_mode", "exit_mode")}
        settings = replace(d, pair=pair, **fields)
        if not settings.is_faithful:
            st.info("Settings differ from the submitted notebook. Results will not match its table.")
        b1, b2 = st.columns(2)
        if b1.button("↻ Refresh", width="stretch", help="Clears cached downloads and results, then recomputes from the provider."):
            clear_results()
            st.rerun()
        b2.button("🧹 Clear", width="stretch", on_click=clear_results, help="Clears results, chats and simulations (keeps your selections).")
        st.button("↺ Reset all settings", width="stretch", on_click=reset_all,
                  help="Restores the data source, pair, dates, every rule and every chat to the assignment defaults.")
        st.divider()
        st.caption(DISCLAIMER)
    return Selection(mode, str(start), str(end), settings, upload_bytes)


def load_bundle(sel: Selection) -> dict | None:
    """Compute results with progress feedback. Never crashes a page and never substitutes data on failure."""
    if pd.Timestamp(sel.start) >= pd.Timestamp(sel.end) or (pd.Timestamp(sel.end) - pd.Timestamp(sel.start)).days < 600:
        st.error("Choose a window of at least about two years: the regime model and rolling statistics need history.")
        return None
    try:
        with st.spinner("Loading data and running the strategies…"):
            return ms.run_pipeline(*sel.args)
    except (DataError, ValueError) as exc:
        st.markdown(f"<div class='banner warn'><b>Could not run the analysis.</b> {html.escape(str(exc)[:400])}</div>", unsafe_allow_html=True)
        st.info("No values have been substituted. Try **Refresh**, a shorter or different window, or explicitly switch the sidebar to "
                "**Simulated data** to explore the app's behaviour.")
        return None
    except Exception as exc:  # noqa: BLE001 - last line of defence for third-party numerical errors
        st.markdown(f"<div class='banner warn'><b>Unexpected error.</b> {type(exc).__name__}: {html.escape(str(exc)[:300])}</div>",
                    unsafe_allow_html=True)
        return None


def status_banner(b: dict) -> None:
    d = b["data"]
    last = d.prices.index.max().date()
    if d.status == DataStatus.SIMULATED:
        st.markdown("<div class='banner sim'><b>SIMULATED DATA.</b> These are synthetic series from the notebook's validation generator "
                    "(a cointegrated pair by construction). They are not market evidence; switch to Live data for real prices.</div>",
                    unsafe_allow_html=True)
    elif d.status == DataStatus.UPLOADED:
        st.markdown(f"<div class='banner hist'><b>USER-UPLOADED DATA</b> · last observation <b>{last}</b>. Quality depends on your file.</div>",
                    unsafe_allow_html=True)
    else:
        cls = "live" if d.status == DataStatus.LATEST else "hist"
        st.markdown(f"<div class='banner {cls}'><b>{d.status.value}</b> · last observation <b>{last}</b> · {d.source_label} · "
                    f"retrieved {d.retrieved_at}. Not real-time.</div>", unsafe_allow_html=True)
    if d.errors:
        st.warning("Optional series failed: " + "; ".join(f"{k}: {v[:140]}" for k, v in d.errors.items()))
    for w in b["warnings"]:
        if "Markov-switching model did not fit" in w or "unavailable" in w:
            st.warning(w)


def card(label: str, value: str, sub: str = "", color: str | None = None) -> str:
    style = f"style='color:{color}'" if color else ""
    return (f"<div class='rr-card'><div class='lbl'>{label}</div><div class='val' {style}>{value}</div><div class='sub'>{sub}</div></div>")


def show_data(df: pd.DataFrame, label: str = "Inspect underlying data", key: str | None = None) -> None:
    with st.expander(label):
        st.dataframe(df, width="stretch", height=280)
        st.download_button("Download CSV", df.to_csv().encode(), file_name=f"{(key or 'data')}.csv", mime="text/csv", key=f"dl_{key or label}")


def fmt(x, f="{:.3f}", na="—"):
    try:
        if x is None or pd.isna(x):
            return na
        return f.format(x)
    except (TypeError, ValueError):
        return na


QUICK_RANGES = {"1M": 30, "3M": 91, "6M": 182, "1Y": 365, "3Y": 3 * 365, "All": None}


def date_window_slider(idx: pd.DatetimeIndex, key: str, default: str = "All") -> tuple[pd.Timestamp, pd.Timestamp]:
    lo, hi = idx.min().date(), idx.max().date()
    ss = st.session_state

    def _apply_quick():
        days = QUICK_RANGES[ss[f"{key}_q"]]
        ss[key] = (lo if days is None else max(lo, hi - timedelta(days=days)), hi)

    st.radio("Quick range", list(QUICK_RANGES), index=list(QUICK_RANGES).index(default), horizontal=True, key=f"{key}_q",
             on_change=_apply_quick)
    if key in ss:
        a, b = ss[key]
        ss[key] = (min(max(a, lo), hi), min(max(b, lo), hi))
    d0 = lo if QUICK_RANGES[default] is None else max(lo, hi - timedelta(days=QUICK_RANGES[default]))
    v = st.slider("Display window", min_value=lo, max_value=hi, value=(d0, hi), key=key, format="YYYY-MM-DD")
    return pd.Timestamp(v[0]), pd.Timestamp(v[1])


def start_page(title: str, icon: str, page_id: str, need_bundle: bool = True):
    """Standard page opening: theme, sidebar, title, data load. When the analysis cannot run the page still ends with the assistant and
    footer, then stops, so a provider failure never leaves a blank page."""
    from .page_assistant import page_assistant
    from .profile import profile_footer
    page_setup(title, icon)
    sel = sidebar()
    st.title(f"{icon} {title}")
    if not need_bundle:
        return sel, None
    b = load_bundle(sel)
    if b is None:
        page_assistant(page_id, None)
        profile_footer()
        st.stop()
    status_banner(b)
    return sel, b


def reference_comparison(b: dict) -> pd.DataFrame | None:
    """Live results next to the figures printed by the submitted notebook. Only shown for the notebook's own settings and window."""
    from ..utils.config import NOTEBOOK_REFERENCE as R
    s, d = b["settings"], b["data"]
    if not s.is_faithful or s.pair != R["pair"] or d.status not in (DataStatus.LATEST, DataStatus.HISTORICAL):
        return None
    st1, st2 = b["run"]["sum1"]["stats"], b["run"]["sum2"]["stats"]
    eg = b["eg"]
    rows = [("Hedge ratio", R["hedge_ratio"], eg["beta"], "{:.4f}"), ("ADF statistic", R["adf_stat"], eg["adf_stat"], "{:.4f}"),
            ("S1 cumulative return", R["strategy1"]["cumulative_return"], st1["Cumulative Return"], "{:.2%}"),
            ("S1 Sharpe", R["strategy1"]["sharpe"], st1["Annualized Sharpe Ratio"], "{:.3f}"),
            ("S1 max drawdown", R["strategy1"]["max_drawdown"], st1["Maximum Drawdown (%)"], "{:.2%}"),
            ("S1 trades", R["strategy1"]["trades"], st1["Number of Trades"], "{:.0f}"),
            ("S2 cumulative return", R["strategy2"]["cumulative_return"], st2["Cumulative Return"], "{:.2%}"),
            ("S2 Sharpe", R["strategy2"]["sharpe"], st2["Annualized Sharpe Ratio"], "{:.3f}"),
            ("S2 max drawdown", R["strategy2"]["max_drawdown"], st2["Maximum Drawdown (%)"], "{:.2%}"),
            ("S2 trades", R["strategy2"]["trades"], st2["Number of Trades"], "{:.0f}"),
            ("% time active (S2)", R["pct_time_active"], st2["% Time Active"], "{:.1%}")]
    return pd.DataFrame([{"Metric": m, "Submitted notebook (printed)": f.format(a), "This run": f.format(c)} for m, a, c, f in rows])
