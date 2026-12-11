import pandas as pd
import streamlit as st

from src.analytics.summary import executive_summary
from src.visualization.dashboards import start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer

sel, b = start_page("Report and Methodology", "📘", "method")

st.header("Executive summary (generated from the current run)")
for para in executive_summary(b):
    st.markdown(para)

st.header("Methods")
st.dataframe(pd.DataFrame([
    ("Cointegration (Student B)", "OLS of the first ETF's price on the second; ADF test on the residual spread", "Engle and Granger (1987)"),
    ("Regime model (Student C)", "2-regime Markov-switching AR(1) on SPY returns with switching mean and variance; smoothed or filtered P(Low-Vol)", "Hamilton (1989); Kim (1994)"),
    ("Strategy 1", "Long spread when z < −2, short when z > +2, exit at z = 0", "Gatev et al. (2006)"),
    ("Strategy 2", "Strategy 1 active only when P(Low-Vol) > 60% (fallback: VIX < 20); open trades closed when the filter switches off", "Assignment brief"),
    ("Strategy critic (Student A)", "BDS test on AR(1) residuals of Strategy 1's non-zero daily returns, m = 2 to 4, ε = 0.5 to 2σ", "Brock, Dechert and Scheinkman (1996)"),
    ("Costs and metrics", "10 bps of notional per position change; Sharpe = mean/std × √252, rf = 0; maximum drawdown on the equity curve", "Assignment brief"),
], columns=["Component", "Specification", "Source"]), width="stretch", hide_index=True)

st.header("Consistency checks: submitted report versus submitted notebook")
st.caption("Found while rebuilding the notebook in this app. Documented, not silently corrected; the original files are preserved unchanged.")
st.dataframe(pd.DataFrame([
    ("§5.2 says Strategy 1 was inactive about 95% of the crash window", "The 95% is Strategy 2's filter being off; Strategy 1 has no filter", "Wording"),
    ("§5.3 says active-day return std fell from 0.71% to 0.41% (about 45%)", "Notebook printed 0.0075 → 0.0041", "Number differs from printed output"),
    ("Figure captions call the z-score 'rolling'", "Notebook uses full-sample mean and std (look-ahead); rolling is an option here", "Wording / look-ahead"),
    ("Q2 answer says 'Sharpe ratio' for the hedge ratio step", "The hedge ratio is the OLS slope; the ADF statistic tests the spread", "Wording"),
    ("Notebook claim prints a −29% trade change; summary says 'traded 29% more often'", "Strategy 2 made 9 trades versus 7 (sign convention of the claim)", "Wording"),
    ("Number of Trades 7 and 9", "Counts position changes, so one round trip counts as 2", "Definition"),
    ("Hard-coded FRED API key as default argument in notebook cell 4", "Removed in this repository's copy; the key should be rotated", "Security"),
], columns=["Report / notebook statement", "What the code shows", "Type"]), width="stretch", hide_index=True)

st.header("Limitations")
st.markdown("""
- In-sample, one pair, one five-year window containing one severe stress episode.
- Smoothed regime probabilities and the full-sample hedge ratio and z-score use future data. Filtered probabilities and rolling z-scores are available as options.
- Flat 10 bps cost on notional: no borrow fees, slippage, margin or capacity.
- The BDS test detects dependence but not its form; the sample of non-zero days is short.
- Yahoo Finance and FRED are end-of-day sources with a delay; nothing is real-time.
""")

st.header("References (MLA, as in the submitted report)")
st.markdown("""
Brock, William A., W. Davis Dechert, and Jose A. Scheinkman. "A Test for Independence Based on the Correlation Dimension." *Econometric Reviews*, vol. 15, no. 3, 1996, pp. 197–235.

Engle, Robert F., and Clive W. J. Granger. "Co-Integration and Error Correction: Representation, Estimation, and Testing." *Econometrica*, vol. 55, no. 2, 1987, pp. 251–276.

Gatev, Evan, William N. Goetzmann, and K. Geert Rouwenhorst. "Pairs Trading: Performance of a Relative-Value Arbitrage Rule." *The Review of Financial Studies*, vol. 19, no. 3, 2006, pp. 797–827.

Hamilton, James D. "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle." *Econometrica*, vol. 57, no. 2, 1989, pp. 357–384.

Johansen, Soren. "Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models." *Econometrica*, vol. 59, no. 6, 1991, pp. 1551–1580.

Kim, Chang-Jin. "Dynamic Linear Models with Markov-Switching." *Journal of Econometrics*, vol. 60, no. 1-2, 1994, pp. 1–22.

WorldQuant University. *MScFE 692 Capstone Review: Module 5, Non-Linear Market Dynamics and Statistical Arbitrage; Module 6, Regulatory Impact and Real-World Modeling.* 2025.
""")

page_assistant("method", b)
profile_footer()
