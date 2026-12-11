from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from src.services import model_service as ms
from src.utils.config import MODE_LIVE, StrategySettings
from src.data.providers import DataError
from src.visualization import charts as ch
from src.visualization.dashboards import card, fmt, show_data, start_page, status_banner
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel

sel, _ = start_page("Live Simulation", "📡", "live", need_bundle=False)

st.markdown("Runs the strategies on **real market data downloaded now** (Yahoo Finance; VIX from Yahoo or FRED). "
            "This page always uses live data, whatever the sidebar's data source says; the **pair and strategy rules come from the sidebar**.")
st.caption("Yahoo Finance daily prices are end-of-day and may lag by about 15 minutes or more during market hours, so this is the latest "
           "available data, not a tick-by-tick feed. A simulation here is a historical replay of the rules, not a forecast.")

rt = st.checkbox("Real-time-valid mode (filtered regime probabilities + rolling z-score)", value=True, key="live_rt",
                 help="The assignment's defaults use smoothed probabilities and a full-sample z-score, which peek at future data. "
                      "Switch this on for a signal that could have been computed on each day with only past data.")
settings: StrategySettings = replace(sel.settings, prob_type="filtered", z_mode="rolling") if rt else sel.settings
if not rt:
    st.warning("Real-time-valid mode is off: smoothed probabilities and full-sample statistics use hindsight, so today's signal below is not tradeable.")

today = date.today()
end_excl = (today + timedelta(days=1)).isoformat()          # yfinance end is exclusive, so this includes today's bar


def compute(start: str, key: str):
    try:
        with st.spinner("Downloading live data and running the simulation… (long windows can take up to a minute)"):
            b = ms.run_pipeline(MODE_LIVE, start, end_excl, settings)
        st.session_state[key] = {"bundle": b, "ran_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "requested_start": start}
        st.session_state.pop(key + "_err", None)
    except (DataError, ValueError) as exc:
        st.session_state[key + "_err"] = str(exc)[:500]
        st.session_state.pop(key, None)
    except Exception as exc:  # noqa: BLE001 - numerical failures inside third-party libraries
        st.session_state[key + "_err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        st.session_state.pop(key, None)


def show_error(key: str):
    if key + "_err" in st.session_state:
        st.markdown(f"<div class='banner warn'><b>Live data or model step failed.</b> {st.session_state[key + '_err']}</div>", unsafe_allow_html=True)
        st.info("No values have been substituted. Check the connection, try again in a minute, or add a FRED_API_KEY in the app secrets "
                "(used for the VIX fallback). You can still explore the app's behaviour with the sidebar's simulated data on the other pages.")


def pos_text(p: float) -> str:
    return "LONG spread" if p > 0 else "SHORT spread" if p < 0 else "FLAT"


def signal_panel(b: dict):
    run, d = b["run"], b["data"]
    t0, t1, t2 = d.tickers
    last = d.prices.index.max()
    z, f = float(b["z"].iloc[-1]), bool(run["filter_on"].iloc[-1])
    pl = None if b["p_low"] is None else float(b["p_low"].iloc[-1])
    st.subheader(f"Latest signal (as of the close of {last.date()})")
    c = st.columns(5)
    c[0].markdown(card("Spread z-score", fmt(z, "{:+.2f}"), f"Entry at |z| > {b['settings'].entry_z:g}"), unsafe_allow_html=True)
    c[1].markdown(card("P(Low-Vol regime)", "n/a (VIX rule)" if pl is None else f"{pl:.0%}", f"Filter ON above {b['settings'].active_threshold:.0%}"), unsafe_allow_html=True)
    c[2].markdown(card("Regime filter", "ON · calm" if f else "OFF · turbulent", "Strategy 2 may trade" if f else "Strategy 2 stays flat"), unsafe_allow_html=True)
    c[3].markdown(card("Strategy 1 position", pos_text(float(run["pos1"].iloc[-1])), "Held into the next session"), unsafe_allow_html=True)
    c[4].markdown(card("Strategy 2 position", pos_text(float(run["pos2"].iloc[-1])), "After the regime filter"), unsafe_allow_html=True)
    st.caption(f"LONG spread = long {t1}, short {fmt(b['eg']['beta'], '{:.2f}')} × {t2}; SHORT is the reverse. Rule-based output of a back-test model for study, "
               "not a trade recommendation. The hedge ratio is estimated on the whole loaded window, so it includes the latest bars.")
    if b["settings"].prob_type == "smoothed" or b["settings"].z_mode == "full_sample":
        st.warning("These settings use hindsight; the latest signal is not what you could have known at the time.")


def results(b: dict, key: str, requested_start: str, ran_at: str, long_history: bool):
    d, run = b["data"], b["run"]
    status_banner(b)
    first, last = d.prices.index.min().date(), d.prices.index.max().date()
    yrs = (pd.Timestamp(last) - pd.Timestamp(first)).days / 365.25
    st.caption(f"Run at {ran_at} (your local time) · data from {first} to {last} · {len(d.prices):,} trading days (~{yrs:.1f} years) · "
               f"source: {d.source_label} · regime rule: {b['rule']}")
    if long_history and pd.Timestamp(first) > pd.Timestamp(requested_start) + pd.Timedelta(days=30):
        st.warning(f"You asked for history from {requested_start}, but the first day on which SPY and both ETFs all have data is **{first}**, "
                   f"because one of the ETFs launched later. The simulation uses {yrs:.1f} years, not 30. Nothing was filled in for the earlier years.")
    for w in b["warnings"]:
        if "Smoothed" in w or "whole sample" in w:
            continue
        st.info(w)
    s1, s2 = run["sum1"]["stats"], run["sum2"]["stats"]
    c = st.columns(5)
    c[0].markdown(card("Sharpe: S1 → S2", f"{fmt(s1['Annualized Sharpe Ratio'])} → {fmt(s2['Annualized Sharpe Ratio'])}", "Annualised, rf = 0"), unsafe_allow_html=True)
    c[1].markdown(card("Max drawdown: S1 → S2", f"{s1['Maximum Drawdown (%)'] * 100:.1f}% → {s2['Maximum Drawdown (%)'] * 100:.1f}%", "Closer to 0 is better"), unsafe_allow_html=True)
    c[2].markdown(card("Return: S1 → S2", f"{s1['Cumulative Return'] * 100:.1f}% → {s2['Cumulative Return'] * 100:.1f}%", f"After {b['settings'].cost_bps:g} bps costs"), unsafe_allow_html=True)
    c[3].markdown(card("Trades: S1 → S2", f"{s1['Number of Trades']} → {s2['Number of Trades']}", "Position changes"), unsafe_allow_html=True)
    c[4].markdown(card("Strategy 2 active", f"{s2['% Time Active']:.1%}", "Share of days filter ON"), unsafe_allow_html=True)
    eg = b["eg"]
    if eg["adf_pvalue"] >= 0.05:
        st.warning(f"The spread is not clearly stationary over this window (ADF p = {eg['adf_pvalue']:.3f}). A single hedge ratio may not describe "
                   "the pair across all these years, so treat the strategy results with extra caution.")
    st.plotly_chart(ch.equity_chart(run["sum1"]["cum"], run["sum2"]["cum"], run["filter_on"]), width="stretch")
    st.plotly_chart(ch.drawdown_chart(run["sum1"]["drawdown"], run["sum2"]["drawdown"]), width="stretch")
    if b["p_low"] is not None:
        st.plotly_chart(ch.regime_probability(b["p_low"], b["settings"].active_threshold, b["settings"].prob_type), width="stretch")
    if long_history:
        st.subheader("Calendar-year breakdown")
        r1, r2 = run["ret1"]["returns"], run["ret2"]["returns"]
        yr = pd.DataFrame({"Strategy 1 return": (1 + r1).groupby(r1.index.year).prod() - 1, "Strategy 2 return": (1 + r2).groupby(r2.index.year).prod() - 1,
                           "Filter ON (share of days)": run["filter_on"].groupby(run["filter_on"].index.year).mean()})
        yr["Strategy 2 minus 1"] = yr["Strategy 2 return"] - yr["Strategy 1 return"]
        st.dataframe(yr.style.format("{:.2%}"), width="stretch")
        better = int((yr["Strategy 2 minus 1"] > 0).sum())
        st.caption(f"Strategy 2 beat Strategy 1 in {better} of {len(yr)} calendar years (partial first and last years included). "
                   "Yearly figures are a sanity check on consistency; they are not independent tests.")
    st.subheader("Results table")
    tbl = pd.DataFrame({"Strategy 1 (Always-On)": s1, "Strategy 2 (Regime-Filtered)": s2}).T
    st.dataframe(tbl.style.format({"Cumulative Return": "{:.2%}", "Annualized Sharpe Ratio": "{:.3f}", "Maximum Drawdown (%)": "{:.2%}",
                                   "Number of Trades": "{:.0f}", "% Time Active": "{:.1%}"}), width="stretch")
    show_data(tbl, "Download the results table", key + "_tbl")
    v = b["verdict"]
    if v:
        st.markdown(f"**Hypothesis verdict on this window:** {v}")
    st.caption("In-sample replay of fixed rules over one pair; costs are a flat bps charge with no borrow, slippage or capacity limits. Not investment advice.")


def tab_body(key: str, start: str, long_history: bool, auto_option: bool):
    c1, c2 = st.columns([1, 3])
    run_clicked = c1.button("▶ Run simulation", key=f"sim_btn_{key}", type="primary", width="stretch")
    if run_clicked:
        compute(start, f"sim_{key}")
    state = st.session_state.get(f"sim_{key}")
    if auto_option:
        auto = c2.checkbox("Auto-refresh every 10 minutes while this page is open", key=f"sim_auto_{key}")
    else:
        auto = False
        c2.caption("Long windows are re-downloaded only when you press the button.")

    def body():
        if auto and state:
            compute(start, f"sim_{key}")
        st_ = st.session_state.get(f"sim_{key}")
        show_error(f"sim_{key}")
        if not st_:
            if f"sim_{key}_err" not in st.session_state:
                st.info("Press **▶ Run simulation** to download the data and run both strategies.")
            return
        if auto_option:
            signal_panel(st_["bundle"])
        results(st_["bundle"], key, st_["requested_start"], st_["ran_at"], long_history)

    (st.fragment(run_every="10m")(body) if auto else body)()


tab1, tab2 = st.tabs(["📡 Latest market", "📜 30-year history to today"])
with tab1:
    years = st.select_slider("History used to fit the models (years back from today)", options=[3, 5, 7, 10], value=5, key="live_years",
                             help="The regime model and cointegration test need a few years of data; more years gives steadier estimates.")
    start_latest = (today - timedelta(days=int(years * 365.25))).isoformat()
    st.caption(f"Window: {start_latest} to today. The latest-signal panel shows where each strategy stands after the most recent close.")
    tab_body("latest", start_latest, False, True)
with tab2:
    start_30 = (today - timedelta(days=int(30 * 365.25))).isoformat()
    st.caption(f"Window: {start_30} (30 years ago) to today. Replays Strategy 1 and Strategy 2 across the dot-com bust, 2008, 2020 and the "
               "2022 rate shock, for as many of those years as all three tickers actually have data.")
    tab_body("history30", start_30, True, False)

_live_b = st.session_state.get("sim_latest", {}).get("bundle") or st.session_state.get("sim_history30", {}).get("bundle")
discussion_panel("live", _live_b)
page_assistant("live", _live_b)
profile_footer()
