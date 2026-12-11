import pandas as pd
import streamlit as st

from src.visualization import charts as ch
from src.visualization.dashboards import card, date_window_slider, fmt, reference_comparison, show_data, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.analytics.strategy import run_both
from src.analytics.performance import post_mortem, improvement_claims, verdict as verdict_fn
from src.models.regime import regime_filter
from src.utils.config import COVID_WINDOW
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Strategy Dashboard", "📊", "dash")
run, s = b["run"], b["settings"]
s1, s2 = run["sum1"]["stats"], run["sum2"]["stats"]
t0, t1, t2 = b["data"].tickers

v = b["verdict"] or "Post-mortem window not in the loaded data."
colr = "#34D399" if str(v).startswith("SUPPORTED") else "#F5B841" if str(v).startswith("PARTIAL") else "#F2545B"
st.markdown(f"### Hypothesis verdict: <span style='color:{colr}'>{v}</span>", unsafe_allow_html=True)
st.caption(f"Pair {t1}/{t2} · regime rule: {b['rule']} · SUPPORTED requires both a higher Sharpe and a smaller maximum drawdown.")

c = st.columns(5)
c[0].markdown(card("Sharpe: S1 → S2", f"{fmt(s1['Annualized Sharpe Ratio'])} → {fmt(s2['Annualized Sharpe Ratio'])}", "Annualised, rf = 0"), unsafe_allow_html=True)
c[1].markdown(card("Max drawdown: S1 → S2", f"{fmt(s1['Maximum Drawdown (%)'] * 100, '{:.2f}')}% → {fmt(s2['Maximum Drawdown (%)'] * 100, '{:.2f}')}%", "Closer to 0 is better"), unsafe_allow_html=True)
c[2].markdown(card("Return: S1 → S2", f"{fmt(s1['Cumulative Return'] * 100, '{:.2f}')}% → {fmt(s2['Cumulative Return'] * 100, '{:.2f}')}%", f"After {s.cost_bps:g} bps costs"), unsafe_allow_html=True)
c[3].markdown(card("Trades: S1 → S2", f"{s1['Number of Trades']} → {s2['Number of Trades']}", "Position changes (entry and exit)"), unsafe_allow_html=True)
c[4].markdown(card("Strategy 2 active", f"{s2['% Time Active']:.1%}", "Share of days filter allowed trading"), unsafe_allow_html=True)

st.divider()
lo, hi = date_window_slider(b["data"].prices.index, "dash_win")
m = (run["ret1"]["returns"].index >= lo) & (run["ret1"]["returns"].index <= hi)
cum1, cum2 = run["sum1"]["cum"][m], run["sum2"]["cum"][m]
dd1, dd2 = run["sum1"]["drawdown"][m], run["sum2"]["drawdown"][m]
opts = st.multiselect("Charts to show", ["Equity", "Drawdown", "Filter state", "Spread z-score"], default=["Equity", "Drawdown", "Filter state"])
if "Equity" in opts:
    figure(ch.equity_chart(cum1 / cum1.iloc[0], cum2 / cum2.iloc[0], run["filter_on"][m]), "equity")
if "Drawdown" in opts:
    figure(ch.drawdown_chart(dd1, dd2), "drawdown")
if "Filter state" in opts:
    figure(ch.filter_state_chart(run["filter_on"][m]), "filter")
if "Spread z-score" in opts:
    figure(ch.z_chart(b["z"][m], s.entry_z, s.exit_z, run["pos1"][m]), "zscore")
st.caption("The window only changes what is displayed; the results above use the full loaded period.")

st.subheader("Results table")
tbl = pd.DataFrame({"Strategy 1 (Always-On)": s1, "Strategy 2 (Regime-Filtered)": s2}).T
st.dataframe(tbl.style.format({"Cumulative Return": "{:.2%}", "Annualized Sharpe Ratio": "{:.3f}", "Maximum Drawdown (%)": "{:.2%}",
                               "Number of Trades": "{:.0f}", "% Time Active": "{:.1%}"}), width="stretch")
st.caption(table_caption("perf"))
show_data(tbl, "Inspect and download the results table", "results_table")

with st.expander("🧪 What-if: re-run with alternative rules (does not change the sidebar)"):
    st.caption("Tries different rules on the same data and regime probabilities. Nothing is saved.")
    w1, w2, w3 = st.columns(3)
    th = w1.slider("Activation threshold P(Low-Vol)", 0.5, 0.95, float(s.active_threshold), 0.05, key="sim_th")
    ez = w2.slider("Entry |z|", 1.0, 3.0, float(s.entry_z), 0.1, key="sim_ez")
    cb = w3.slider("Cost (bps per position change)", 0.0, 50.0, float(s.cost_bps), 1.0, key="sim_cb")
    if b["p_low"] is None and b["regime_source_used"] != "vix":
        st.warning("No regime probabilities available for what-if.")
    else:
        f, _ = regime_filter(b["p_low"], b["vix"], b["data"].prices.index, b["regime_source_used"], th, s.vix_threshold)
        px, eg = b["data"].prices, b["eg"]
        r2 = run_both(b["z"], f, px[t1], px[t2], eg["beta"], eg["spread"], ez, s.exit_z, cb, s.exit_mode, s.rf)
        w = pd.DataFrame({"Strategy 1": r2["sum1"]["stats"], "Strategy 2": r2["sum2"]["stats"]}).T
        st.dataframe(w.style.format({"Cumulative Return": "{:.2%}", "Annualized Sharpe Ratio": "{:.3f}", "Maximum Drawdown (%)": "{:.2%}",
                                     "Number of Trades": "{:.0f}", "% Time Active": "{:.1%}"}), width="stretch")
        st.plotly_chart(ch.equity_chart(r2["sum1"]["cum"], r2["sum2"]["cum"], r2["filter_on"], "What-if equity curves"), width="stretch")

ref = reference_comparison(b)
st.subheader("Comparison with the submitted notebook")
if ref is not None:
    st.caption("Left column: values printed by the group's notebook (real Yahoo data, run on 2026-08-17; static reference). Right: this run.")
    st.dataframe(ref, width="stretch", hide_index=True)
else:
    st.info("Shown only on live or historical data with the assignment's default settings and the gold pair. "
            "This run uses simulated/uploaded data, another pair, or customised settings, so it is not comparable.")

discussion_panel("dash", b)
page_assistant("dash", b)
profile_footer()
