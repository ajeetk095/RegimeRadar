import numpy as np
import streamlit as st

from src.services import model_service as ms
from src.visualization import charts as ch
from src.visualization.dashboards import start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Robustness Lab (extension)", "🛡", "robust")
st.info("These checks go **beyond the assignment**. They test whether the result is fragile; they do not prove the strategy will work.")

rb = ms.robustness(b)
if "threshold" in rb:
    st.subheader("Activation-threshold sweep (Strategy 2)")
    st.dataframe(rb["threshold"].style.format({"Cumulative Return": "{:.2%}", "Annualized Sharpe Ratio": "{:.3f}", "Maximum Drawdown (%)": "{:.2%}",
                                               "Number of Trades": "{:.0f}", "% Time Active": "{:.1%}"}), width="stretch")
    st.plotly_chart(ch.sweep_chart(rb["threshold"], ["Annualized Sharpe Ratio"], "Sharpe ratio by threshold", "Sharpe", "P(Low-Vol) threshold"), width="stretch")
else:
    st.info("Threshold sweep needs Markov-switching probabilities (not available in this run).")
st.subheader("Transaction-cost sweep")
st.dataframe(rb["cost"].style.format({c: "{:.3f}" for c in rb["cost"].columns if "Sharpe" in c} | {c: "{:.2%}" for c in rb["cost"].columns if "Sharpe" not in c}), width="stretch")
st.plotly_chart(ch.sweep_chart(rb["cost"], ["S1 Sharpe", "S2 Sharpe"], "Sharpe ratio by cost", "Sharpe", "Cost (bps)"), width="stretch")

st.subheader("Random-regime placebo test")
st.caption("Random two-state paths with the same persistence as the fitted regimes drive Strategy 2. If the real filter is rarely matched, chance is an unlikely explanation.")
n = st.slider("Number of random paths", 50, 500, 100, 50, key="sim_placebo_n")
if st.button("Run placebo test", key="sim_placebo_run"):
    with st.spinner("Simulating regime paths…"):
        st.session_state["sim_placebo"] = ms.placebo(b, n)
        st.session_state["sim_placebo_actual"] = (b["run"]["sum2"]["stats"]["Annualized Sharpe Ratio"], b["run"]["sum2"]["stats"]["Maximum Drawdown (%)"])
pl = st.session_state.get("sim_placebo")
placebo_text = None
if pl is not None:
    a_sh, a_dd = st.session_state["sim_placebo_actual"]
    sh = pl["sharpe"][~np.isnan(pl["sharpe"])]
    st.plotly_chart(ch.placebo_hist(sh, a_sh, "Sharpe ratio of random filters", "Sharpe ratio"), width="stretch")
    st.plotly_chart(ch.placebo_hist(pl["max_dd"] * 100, a_dd * 100, "Maximum drawdown of random filters", "Max drawdown (%)"), width="stretch")
    st.write(f"Random filters matched or beat the real filter's Sharpe ratio in **{(sh >= a_sh).mean():.0%}** of paths and its drawdown in "
             f"**{(pl['max_dd'] >= a_dd).mean():.0%}** of paths (n = {len(pl['sharpe'])}). A low share is evidence against pure luck, not proof.")
    placebo_text = (f"**Placebo test.** Random filters with the same persistence matched or beat the real filter's Sharpe ratio in {(sh >= a_sh).mean():.0%} of {len(pl['sharpe'])} paths "
                    f"and its drawdown in {(pl['max_dd'] >= a_dd).mean():.0%}; a low share argues against pure luck but does not prove skill.")
elif pl is None and "sim_placebo_actual" in st.session_state:
    st.warning("Placebo test needs Markov-switching regimes, which are not available in this run.")

discussion_panel("robust", b, {"rb": rb, "placebo": placebo_text})
page_assistant("robust", b)
profile_footer()
