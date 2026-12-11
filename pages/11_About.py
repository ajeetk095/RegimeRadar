import streamlit as st

from src.utils.config import APP_NAME, APP_SHORT, APP_TAGLINE, DISCLAIMER, TEAM
from src.visualization.dashboards import start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel

start_page(f"About {APP_SHORT}", "ℹ️", "about", need_bundle=False)
st.markdown(f"**{APP_NAME}: {APP_TAGLINE}**")
st.markdown("""
### Objective
Test whether a cointegration pairs trade improves, in risk-adjusted terms, when it is switched off during high-volatility regimes
identified by a Markov-switching model of SPY, and examine what happened during the March 2020 crash.

### Academic context
MScFE 692 Capstone Review, Group Work Project 2 (WorldQuant University), Group 16601. The assignment fixes SPY for the regime, one ETF pair
(this project's submitted analysis used gold: GLD vs GDX), the window 2017-01-01 to 2021-12-31, entry at |z| > 2, exit at z = 0, 10 bps costs and a
60% low-volatility probability threshold (VIX < 20 as the documented fallback).

### Team and attribution
This is group work. The app rebuilds the group's submitted notebook as an interactive tool and credits each member's component (Group 16601):
""")
for name, role in TEAM:
    st.markdown(f"- **{name}**: {role}")
st.markdown("""
### What this app adds to the notebook
Live data with provenance and quality checks, a CSV upload mode, every rule adjustable, filtered-probability and rolling z-score options that remove
look-ahead, a robustness lab (threshold and cost sweeps, placebo test), a grounded AI copilot, exports, and tests including a parity test against the
notebook's own functions on identical synthetic data.

### Technology
Python 3.11 · Streamlit · pandas / NumPy / SciPy · statsmodels · Plotly · yfinance · FRED · fpdf2 / openpyxl · OpenAI-compatible LLM API · pytest · GitHub Actions.

### Limitations
In-sample; one pair; one window; smoothed probabilities and full-sample statistics are look-ahead by default. See the Report and Methodology page.
""")
st.warning(DISCLAIMER)
discussion_panel("about", None)
page_assistant("about", None)
profile_footer()
