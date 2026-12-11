import streamlit as st

from src.visualization import charts as ch
from src.visualization.dashboards import date_window_slider, show_data, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.utils.config import NOTEBOOK_REFERENCE as R
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Regime Detective (Student C)", "🕵", "regime")
reg, s = b["regime"], b["settings"]
t0 = b["data"].tickers[0]

if reg.get("error"):
    st.warning(f"The Markov-switching model did not converge: {reg['error']}. The assignment's documented fallback ({b['rule']}) is used for Strategy 2.")
else:
    st.subheader("Fitted two-regime Markov-switching AR(1) model of SPY returns")
    t = reg["table"]
    st.dataframe(t.T.style.format("{:.4g}"), width="stretch")
    st.caption(table_caption("regime"))
    c = st.columns(3)
    c[0].metric("Log-likelihood", f"{reg['llf']:.1f}")
    c[1].metric("AIC / BIC", f"{reg['aic']:.1f} / {reg['bic']:.1f}")
    c[2].metric("Observations", reg["nobs"])
    st.caption(f"Regime rule for Strategy 2: {b['rule']}")
    if s.is_faithful and s.pair == R["pair"]:
        m = R["msar"]
        st.caption(f"Submitted notebook (real data, printed): low-vol {m['low_vol_annualised']:.2%} and high-vol {m['high_vol_annualised']:.2%} annualised, "
                   f"P(stay low) {m['p_low_low']}.")

lo, hi = date_window_slider(b["data"].prices.index, "reg_win")
px = b["data"].prices[t0].loc[lo:hi]
if b["p_low"] is not None:
    p = b["p_low"].loc[lo:hi]
    figure(ch.regime_price(px, p, s.active_threshold), "regime_price")
    figure(ch.regime_probability(p, s.active_threshold, "smoothed" if s.prob_type == "smoothed" else "filtered"), "regime_prob")
    if reg.get("smoothed_low") is not None and not reg.get("error"):
        st.caption("Smoothed = uses the whole sample (look-ahead); filtered = only data up to each day. Choose the probability type in the sidebar.")
    show_data(reg["smoothed_low"].to_frame().join(reg["filtered_low"]), "Inspect and download regime probabilities", "regime_probs")
elif b["vix"] is not None:
    st.plotly_chart(ch.single_price(b["vix"].loc[lo:hi], "VIX"), width="stretch")
    st.info(f"Strategy 2 uses the VIX rule: active when VIX < {s.vix_threshold:g}.")

discussion_panel("regime", b)
page_assistant("regime", b)
profile_footer()
