import pandas as pd
import streamlit as st

from src.visualization import charts as ch
from src.visualization.dashboards import date_window_slider, show_data, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Data and Pair Selection", "🗂", "data")
d = b["data"]
t0, t1, t2 = d.tickers

st.markdown(f"**Source:** {d.source_label} · **Status:** {d.status.value} · **Retrieved:** {d.retrieved_at}")
st.subheader("Series metadata")
st.dataframe(pd.DataFrame(d.metas), width="stretch", hide_index=True)

st.subheader("Data quality")
q = d.quality
c = st.columns(4)
c[0].metric("Rows", q["rows"])
c[1].metric("Missing cells", q["missing_cells"])
c[2].metric("Duplicate dates", q["duplicate_dates"])
c[3].metric("Non-positive prices", q["non_positive_prices"])
st.caption(f"First {q['first_date']} · last {q['last_date']} · monotonic index {q['monotonic_index']} · "
           f"calendar gaps over 5 days: {len(q['gaps_over_5_days'])}" + (f" · VIX rows {q.get('vix_rows')}" if q.get("vix_rows") else ""))
if q["gaps_over_5_days"]:
    st.warning("Gaps over 5 days: " + ", ".join(map(str, q["gaps_over_5_days"][:8])))

lo, hi = date_window_slider(d.prices.index, "data_win")
px = d.prices.loc[lo:hi]
figure(ch.pair_prices(px, t1, t2), "prices")
st.plotly_chart(ch.single_price(px[t0], t0), width="stretch")
show_data(d.prices, "Inspect and download the prices", "prices")
if d.vix is not None:
    st.plotly_chart(ch.single_price(d.vix.loc[lo:hi], "VIX"), width="stretch")
st.caption("Yahoo Finance and FRED publish end-of-day values with a delay; nothing here is real-time.")

discussion_panel("data", b)
page_assistant("data", b)
profile_footer()
