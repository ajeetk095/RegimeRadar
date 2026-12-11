import pandas as pd
import streamlit as st

from src.visualization import charts as ch
from src.visualization.dashboards import card, date_window_slider, fmt, show_data, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.utils.config import NOTEBOOK_REFERENCE as R
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Cointegration: The Arbitrageur (Student B)", "🔗", "coint")
eg, t = b["eg"], b["data"].tickers
t1, t2 = t[1], t[2]

c = st.columns(4)
c[0].markdown(card("Hedge ratio β", fmt(eg["beta"], "{:.4f}"), f"{t1} = α + β·{t2} + ε"), unsafe_allow_html=True)
c[1].markdown(card("ADF statistic", fmt(eg["adf_stat"], "{:.3f}"), f"p = {fmt(eg['adf_pvalue'], '{:.4f}')} · lags {eg['adf_lags']}"), unsafe_allow_html=True)
c[2].markdown(card("Engle-Granger p", fmt(eg["coint_pvalue"], "{:.4f}"), "Residual-based critical values"), unsafe_allow_html=True)
c[3].markdown(card("Half-life", f"{fmt(b['half_life'], '{:.1f}')} d", "Days to close half the gap"), unsafe_allow_html=True)

if eg["adf_pvalue"] < 0.05:
    st.success(f"The ADF test rejects a unit root in the spread at 5% (p = {eg['adf_pvalue']:.4f}): the spread looks stationary.")
else:
    st.warning(f"The ADF test does not reject a unit root at 5% (p = {eg['adf_pvalue']:.4f}): no clear evidence the spread is stationary.")
if eg["cointegrated_at_5pct"] != (eg["adf_pvalue"] < 0.05):
    st.info("The plain ADF p-value (what the assignment asks for) and the Engle-Granger p-value (correct critical values for estimated residuals) "
            "disagree at 5%. The second is the more conservative test.")

st.subheader("Critical values (ADF on the spread)")
st.dataframe(pd.DataFrame({"ADF critical value": [eg["adf_crit"].get(k) for k in ("1%", "5%", "10%")],
                           "Engle-Granger critical value": list(eg["coint_crit"])}, index=["1%", "5%", "10%"]).style.format("{:.3f}"), width="stretch")

lo, hi = date_window_slider(b["data"].prices.index, "coint_win")
figure(ch.spread_chart(eg["spread"].loc[lo:hi], eg["beta"], t1, t2), "spread")
figure(ch.z_chart(b["z"].loc[lo:hi], sel.settings.entry_z, sel.settings.exit_z, None,
                  "Normalized spread: z-score (" + ("full-sample mean and std" if sel.settings.z_mode == "full_sample" else f"rolling {sel.settings.z_window}-day") + ")"), "zscore")
show_data(pd.DataFrame({"spread": eg["spread"], "z": b["z"]}), "Inspect and download spread and z-score", "spread")

st.caption("The hedge ratio and the default z-score use the whole sample, which is look-ahead for early dates. Switch the z-score to rolling in the sidebar to remove it.")
if sel.settings.is_faithful and sel.settings.pair == R["pair"]:
    st.caption(f"Submitted notebook (real data, printed): β = {R['hedge_ratio']}, ADF = {R['adf_stat']} (p = {R['adf_pvalue']}).")

discussion_panel("coint", b)
page_assistant("coint", b)
profile_footer()
