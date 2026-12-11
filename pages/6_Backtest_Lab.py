import pandas as pd
import streamlit as st

from src.services import export_service as ex
from src.visualization import charts as ch
from src.visualization.dashboards import show_data, start_page
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel, figure
from src.utils.figures import table_caption

sel, b = start_page("Backtest Lab", "🧪", "backtest")
run, s = b["run"], b["settings"]
s1, s2 = run["sum1"]["stats"], run["sum2"]["stats"]

st.markdown(f"**Rules:** long the spread when z < −{s.entry_z:g}, short when z > +{s.entry_z:g}, exit at z = {s.exit_z:g}; "
            f"{s.cost_bps:g} bps of notional charged at every position change; Strategy 2 active only when {b['rule']}; "
            f"on filter-off: **{s.exit_mode.replace('_', ' ')}**. Change any rule in the sidebar.")
tbl = pd.DataFrame({"Strategy 1 (Always-On)": s1, "Strategy 2 (Regime-Filtered)": s2}).T
st.dataframe(tbl.style.format({"Cumulative Return": "{:.2%}", "Annualized Sharpe Ratio": "{:.3f}", "Maximum Drawdown (%)": "{:.2%}",
                               "Number of Trades": "{:.0f}", "% Time Active": "{:.1%}"}), width="stretch")
st.caption(table_caption("perf"))
st.caption("Number of Trades counts every position change, so one round trip counts as two (entry and exit).")

figure(ch.equity_chart(run["sum1"]["cum"], run["sum2"]["cum"], run["filter_on"]), "equity")
figure(ch.drawdown_chart(run["sum1"]["drawdown"], run["sum2"]["drawdown"]), "drawdown")
figure(ch.filter_state_chart(run["filter_on"]), "filter")

st.subheader("Cost accounting")
cd1, cd2 = float(run["ret1"]["cost_returns"].sum()), float(run["ret2"]["cost_returns"].sum())
c = st.columns(2)
c[0].metric("Total cost drag, Strategy 1", f"{cd1:.3%}")
c[1].metric("Total cost drag, Strategy 2", f"{cd2:.3%}")

st.subheader("Trade logs")
tab1, tab2 = st.tabs(["Strategy 1", "Strategy 2"])
for tab, log in ((tab1, b["log1"]), (tab2, b["log2"])):
    with tab:
        if log.empty:
            st.info("No trades.")
        else:
            st.dataframe(log.style.format({"Net return": "{:.3%}"}), width="stretch", hide_index=True)
            st.download_button("Download CSV", log.to_csv(index=False).encode(), file_name="trades.csv", mime="text/csv", key=f"dl_{id(log)}")

st.subheader("Export")
meta = ex.metadata_block("RegimeRadar: back-test", f"{b['start']} to {b['end']}", [s.pair], b["data"].source_label,
                         b["data"].status.value, "Engle-Granger pairs trade; Markov-switching regime filter",
                         [f"Rules: {s}", f"Regime rule: {b['rule']}"])
daily = pd.DataFrame({"S1 return": run["ret1"]["returns"], "S2 return": run["ret2"]["returns"], "S1 equity": run["sum1"]["cum"],
                      "S2 equity": run["sum2"]["cum"], "filter_on": run["filter_on"]})
e1, e2, e3 = st.columns(3)
e1.download_button("CSV (daily)", ex.to_csv_bytes(daily, meta), "backtest_daily.csv", "text/csv")
try:
    e2.download_button("Excel", ex.to_excel_bytes({"Summary": tbl.reset_index(), "Daily": daily.reset_index(), "S1 trades": b["log1"], "S2 trades": b["log2"]}, meta),
                       "backtest.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    e3.download_button("PDF", ex.to_pdf_bytes("RegimeRadar: back-test", meta, {"Summary": tbl.reset_index()}), "backtest.pdf", "application/pdf")
except Exception as exc:  # noqa: BLE001
    st.warning(f"Excel/PDF export unavailable: {type(exc).__name__}")

discussion_panel("backtest", b)
page_assistant("backtest", b)
profile_footer()
