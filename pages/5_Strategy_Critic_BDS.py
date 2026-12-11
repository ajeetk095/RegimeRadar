import pandas as pd
import streamlit as st

from src.visualization import charts as ch
from src.visualization.dashboards import card, fmt, show_data, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.utils.config import NOTEBOOK_REFERENCE as R
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Strategy Critic: BDS test (Student A)", "🔍", "bds")
bd = b["bds"]
if bd is None:
    st.warning("The BDS test could not run: " + "; ".join(w for w in b["warnings"] if "BDS" in w))
else:
    c = st.columns(4)
    c[0].markdown(card("AR(1) coefficient", fmt(bd["ar_coef"], "{:.4f}"), f"p = {fmt(bd['ar_pvalue'], '{:.3g}')}"), unsafe_allow_html=True)
    c[1].markdown(card("AR(1) R²", fmt(bd["ar_r2"], "{:.4f}"), "Linear structure removed"), unsafe_allow_html=True)
    c[2].markdown(card("Residuals", str(bd["n_obs"]), "Non-zero strategy days"), unsafe_allow_html=True)
    c[3].markdown(card("Rejecting i.i.d.", f"{bd['share_rejecting']:.0%}", "Of m × ε combinations, 5% level"), unsafe_allow_html=True)
    if bd["share_rejecting"] > 0.5:
        st.info("Most combinations reject independence: non-linear dependence remains in the residuals. This says the return series is not "
                "i.i.d., not what the dependence is or that it can be traded.")
    else:
        st.info("Few combinations reject independence: little evidence of non-linear dependence in this sample.")
    figure(ch.bds_chart(bd["pivot"]), "bds")
    figure(ch.acf_like_hist(bd["residual"]), "resid")
    st.dataframe(bd["table"].style.format({"bds_stat": "{:.3f}", "p_value": "{:.4f}"}), width="stretch", hide_index=True)
    show_data(bd["table"], "Download the BDS table", "bds")
    if sel.settings.is_faithful and sel.settings.pair == R["pair"]:
        st.caption(f"Submitted notebook (real data, printed): AR(1) coefficient {R['ar1_coef']}, {R['bds_share_rejecting']:.0%} of combinations reject.")
st.caption("Flat days (no position) are dropped, as in the notebook, because the BDS test assumes a continuous series. The sample is short, so read p-values with care.")

discussion_panel("bds", b)
page_assistant("bds", b)
profile_footer()
