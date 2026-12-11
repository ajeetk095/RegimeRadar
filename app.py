import streamlit as st

from src.utils.config import APP_NAME, APP_TAGLINE, DISCLAIMER, MODE_LIVE
from src.visualization.dashboards import card, page_setup, sidebar
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel

page_setup("Home", "📈")
sel = sidebar()

st.title(f"📈 {APP_NAME}")
st.markdown(f"**{APP_TAGLINE}**")
st.caption("MScFE 692 Capstone Review · Group Work Project 2 · WorldQuant University")

st.markdown("""
**Hypothesis.** A classic cointegration pairs trade loses most when volatility spikes and relationships break. If the strategy
**stays inactive in high-volatility regimes**, identified by a two-state Markov-switching AR(1) model of SPY returns, its
risk-adjusted performance should improve (a higher Sharpe ratio and a smaller maximum drawdown), at the cost of some total return.
""")
c = st.columns(4)
c[0].markdown(card("Pair", sel.settings.pair.title(), "Change in the sidebar"), unsafe_allow_html=True)
c[1].markdown(card("Data source", sel.mode.split(" ")[0], "Sidebar"), unsafe_allow_html=True)
c[2].markdown(card("Window", f"{sel.start[:4]}–{sel.end[:4]}", f"{sel.start} to {sel.end}"), unsafe_allow_html=True)
c[3].markdown(card("Rules", "Assignment" if sel.settings.is_faithful else "Customised",
                   "Entry |z|>2, exit z=0, 10 bps, P(low)>60%" if sel.settings.is_faithful else "Differs from the notebook"),
              unsafe_allow_html=True)

st.subheader("Where to go")
st.markdown("""
| Page | What it answers |
|---|---|
| **Live Simulation** | Real market data: latest signal, and a 30-year history to today, each with a Run button. |
| **Strategy Dashboard** | Did the regime filter improve the pairs trade? One-screen verdict, equity and drawdown. |
| **Data and Pair Selection** | Which prices were used, where they came from, and are they clean? |
| **Cointegration (Student B)** | Hedge ratio, ADF test on the spread, half-life. |
| **Regime Detective (Student C)** | Markov-switching regimes, probabilities and the activation filter. |
| **Strategy Critic, BDS (Student A)** | Non-linear dependence left in the strategy's returns. |
| **Backtest Lab** | Full results table, trade logs, cost accounting and every rule adjustable. |
| **March 2020 Post-Mortem** | What the filter did during the COVID-19 crash. |
| **Robustness Lab** | Extensions: threshold and cost sweeps, random-regime placebo test. |
| **AI Copilot** | Ask questions; answers are grounded in the computed outputs. |
| **Report and Methodology** | Executive summary, methods, references, report-versus-notebook checks, limitations. |
""")
if sel.mode != MODE_LIVE:
    st.info("You are not on live data. Pick **Live (Yahoo Finance / FRED)** in the sidebar for market prices.")
st.caption(DISCLAIMER)

discussion_panel("home", None)
page_assistant("home", None)
profile_footer()
