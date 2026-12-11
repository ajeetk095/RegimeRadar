import pandas as pd
import streamlit as st

from src.visualization import charts as ch
from src.visualization.dashboards import card, fmt, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.utils.config import NOTEBOOK_REFERENCE as R
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("March 2020 Post-Mortem", "🦠", "postmortem")
pm, s = b["pm"], b["settings"]
if pm is None:
    st.warning("The post-mortem window (" + " to ".join(b["covid_window"]) + ") is not inside the loaded data. Widen the dates in the sidebar to include it.")
else:
    c = st.columns(4)
    c[0].markdown(card("Filter OFF", f"{pm['inactive_share']:.0%}", "Share of window days Strategy 2 was flat-able"), unsafe_allow_html=True)
    c[1].markdown(card("Strategy 1 return", f"{pm['s1_return']:.2%}", "Window only"), unsafe_allow_html=True)
    c[2].markdown(card("Strategy 2 return", f"{pm['s2_return']:.2%}", "Window only"), unsafe_allow_html=True)
    c[3].markdown(card("Window drawdown", f"{fmt(pm['s1_window_drawdown'] * 100, '{:.2f}')}% / {fmt(pm['s2_window_drawdown'] * 100, '{:.2f}')}%", "S1 / S2"), unsafe_allow_html=True)
    figure(ch.postmortem_charts(pm, b["z"], s.entry_z, s.exit_z, b["covid_window"]), "postmortem")
    cl = b["claims"]
    st.subheader("Evidence-based claims (computed, not hard-coded)")
    rows = [("Maximum drawdown", f"{cl['dd1']:.2%} → {cl['dd2']:.2%}", f"{cl['dd_reduction']:.0%} smaller" if cl["dd_reduction"] == cl["dd_reduction"] else "n/a"),
            ("Number of trades", f"{cl['trades1']} → {cl['trades2']}", f"{cl['trade_change']:+.0%}"),
            ("Transaction-cost drag", f"{cl['cost_drag1']:.3%} → {cl['cost_drag2']:.3%}", ""),
            ("Std. dev. of active-day returns", f"{cl['active_vol1']:.4f} → {cl['active_vol2']:.4f}", f"{cl['active_vol_change']:+.0%}")]
    st.dataframe(pd.DataFrame(rows, columns=["Metric (S1 → S2)", "Values", "Change"]), width="stretch", hide_index=True)
    st.caption(table_caption("claims"))
    st.caption("A single stress episode: avoiding it does not prove the filter works in general.")
    if s.is_faithful and s.pair == R["pair"]:
        c1 = R["covid"]
        st.caption(f"Submitted notebook (real data, printed): filter inactive {c1['inactive_share']:.0%}, S1 {c1['s1_return']:+.2%}, S2 {c1['s2_return']:+.2%}. "
                   "Note: the submitted report text attributes the 95% inactivity to Strategy 1; it was Strategy 2's filter.")
    st.info("On smoothed probabilities the model 'knew' the regime with hindsight. Switch to **Filtered** probabilities in the sidebar to see a real-time version.")

discussion_panel("postmortem", b)
page_assistant("postmortem", b)
profile_footer()
