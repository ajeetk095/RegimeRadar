import pandas as pd
import streamlit as st

from src.analytics import narrative as nv
from src.services import export_service as ex
from src.utils.figures import FIGURES, TABLES, fig_caption, table_caption
from src.visualization.dashboards import start_page
from src.visualization.discussion import discussion_panel
from src.visualization.page_assistant import page_assistant
from src.visualization.profile import profile_footer

sel, b = start_page("Report and Methodology", "📘", "method")
st.caption("Every paragraph below is generated from the current run, so it updates when the data, pair or settings change. "
           "The interview answers are drafts to rewrite in your own words; the assignment treats them as individual work.")


def block(paras):
    for p in paras:
        st.markdown(p)


st.header("1. Executive summary (non-technical)")
exec_paras = nv.executive_summary(b)
block(exec_paras)

st.header("2. Results and discussion")
st.caption(f"{table_caption('perf')} See the Strategy Dashboard and Backtest Lab pages for the table and {', '.join(f'Figure {FIGURES[k][0]}' for k in ('equity', 'drawdown', 'filter'))}.")
disc_paras = nv.results_discussion(b)
block(disc_paras)
st.subheader("March 2020 post-mortem")
pm_paras = nv.postmortem_discussion(b)
block(pm_paras)
st.subheader("Recommendation")
rec_paras = nv.recommendation(b)
block(rec_paras)

st.header("3. Component interpretations")
comp = {"Student A: the strategy critic (BDS test)": nv.student_a(b), "Student B: the arbitrageur (Engle-Granger)": nv.student_b(b),
        "Student C: the regime detective (Markov-switching)": nv.student_c(b)}
for name, paras in comp.items():
    with st.expander(name, expanded=False):
        block(paras)

st.header("4. Methods and theoretical justification")
st.dataframe(pd.DataFrame([
    ("Cointegration (Student B)", "OLS of the first ETF's price on the second; ADF test on the residual spread", "Engle and Granger (1987)"),
    ("Regime model (Student C)", "2-regime Markov-switching AR(1) on SPY returns with switching mean and variance; smoothed or filtered P(Low-Vol)", "Hamilton (1989); Kim (1994)"),
    ("Strategy 1", "Long spread when z < -2, short when z > +2, exit at z = 0", "Gatev et al. (2006)"),
    ("Strategy 2", "Strategy 1 active only when P(Low-Vol) > 60% (fallback: VIX < 20); open trades closed when the filter switches off", "Assignment brief"),
    ("Strategy critic (Student A)", "BDS test on AR(1) residuals of Strategy 1's non-zero daily returns, m = 2 to 4, eps = 0.5 to 2 sigma", "Brock et al. (1996)"),
    ("Costs and metrics", "10 bps of notional per position change; Sharpe = mean/std x sqrt(252), rf = 0; maximum drawdown on the equity curve", "Assignment brief"),
], columns=["Component", "Specification", "Source"]), width="stretch", hide_index=True)
for title, text in nv.THEORY:
    st.markdown(f"**{title}.** {text}")

st.header("5. Consistency checks: submitted report versus submitted notebook")
st.caption("Found while rebuilding the notebook in this app. Documented, not silently corrected; the original files are preserved unchanged.")
st.dataframe(pd.DataFrame([
    ("§5.2 says Strategy 1 was inactive about 95% of the crash window", "The 95% is Strategy 2's filter being off; Strategy 1 has no filter", "Wording"),
    ("§5.3 says active-day return std fell from 0.71% to 0.41% (about 45%)", "Notebook printed 0.0075 → 0.0041", "Number differs from printed output"),
    ("Figure captions call the z-score 'rolling'", "Notebook uses full-sample mean and std (look-ahead); rolling is an option here", "Wording / look-ahead"),
    ("Q2 answer says 'Sharpe ratio' for the hedge ratio step", "The hedge ratio is the OLS slope; the ADF statistic tests the spread", "Wording"),
    ("Notebook prints a −29% trade change; summary says 'traded 29% more often'", "Strategy 2 made 9 trades versus 7 (sign convention of the claim)", "Wording"),
    ("Number of Trades 7 and 9", "Counts position changes, so one round trip counts as 2", "Definition"),
    ("Hard-coded FRED API key as default argument in notebook cell 4", "Removed in this repository's copy; the key should be rotated", "Security"),
], columns=["Report / notebook statement", "What the code shows", "Type"]), width="stretch", hide_index=True)

st.header("6. Limitations")
st.markdown("""
- In-sample, one pair, one five-year window containing one severe stress episode.
- Smoothed regime probabilities and the full-sample hedge ratio and z-score use future data. Filtered probabilities and rolling z-scores are available as options.
- Flat 10 bps cost on notional: no borrow fees, slippage, margin or capacity.
- The BDS test detects dependence but not its form; the sample of non-zero days is short.
- Yahoo Finance and FRED are end-of-day sources with a delay; nothing is real-time.
""")

st.header("7. Interview preparation (draft talking points)")
st.caption("Answer two questions: the one for your role, plus one other (the general question is open to everyone). Each answer is one or two paragraphs of plain speech.")
iv = nv.interview(b)
for q, who, paras in iv:
    with st.expander(f"{who}: {q[:90]}…"):
        st.markdown(f"**Question.** {q}")
        block(paras)

st.header("8. Figures and tables index")
st.dataframe(pd.DataFrame([(fig_caption(k),) for k in FIGURES] + [(table_caption(k),) for k in TABLES], columns=["Caption"]), width="stretch", hide_index=True)

st.header("9. References (MLA)")
for r in nv.REFERENCES:
    st.markdown(r)
st.markdown('WorldQuant University. *MScFE 692 Capstone Review: Group Work Project 2, The Regime-Aware Pairs Trader.* 2025.')

# --- downloadable report text
md = ["# RegimeRadar: report draft generated from the current run", f"_Data: {b['data'].source_label} ({b['data'].status.value}); window {b['start']} to {b['end']}._", "",
      "## Executive summary", *exec_paras, "", "## Results and discussion", *disc_paras, "", "### March 2020 post-mortem", *pm_paras, "", "### Recommendation", *rec_paras, ""]
for name, paras in comp.items():
    md += [f"## {name}", *paras, ""]
md += ["## Theoretical justification"] + [f"**{t}.** {x}" for t, x in nv.THEORY] + ["", "## Interview preparation (draft)"]
for q, who, paras in iv:
    md += [f"**{who}.** {q}", *paras, ""]
md += ["## Figures and tables"] + [fig_caption(k) for k in FIGURES] + [table_caption(k) for k in TABLES] + ["", "## References"] + nv.REFERENCES
text = "\n\n".join(md)
st.download_button("⬇ Download report text (Markdown)", text.encode("utf-8"), "regimeradar_report.md", "text/markdown")
try:
    meta = ex.metadata_block("RegimeRadar report draft", f"{b['start']} to {b['end']}", [b["settings"].pair], b["data"].source_label, b["data"].status.value,
                             "Engle-Granger pairs trade; Markov-switching regime filter", [f"Regime rule: {b['rule']}"])
    st.download_button("⬇ Download report text (PDF, no figures)", ex.to_pdf_bytes("RegimeRadar report draft", meta, {}, [t.replace("**", "").replace("*", "") for t in md]),
                       "regimeradar_report.pdf", "application/pdf")
except Exception as exc:  # noqa: BLE001
    st.warning(f"PDF export unavailable: {type(exc).__name__}")
st.caption("Figures are in the app pages (use the chart camera icon to save them); numbers in the text match the captions.")

discussion_panel("method", None)
page_assistant("method", b)
profile_footer()
