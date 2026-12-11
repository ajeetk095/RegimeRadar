"""Plain-language executive summary generated from the computed bundle. Every number is taken from the run; nothing is hard-coded."""
from __future__ import annotations


def executive_summary(b: dict) -> list[str]:
    run, cl, pm, s = b["run"], b["claims"], b["pm"], b["settings"]
    s1, s2 = run["sum1"]["stats"], run["sum2"]["stats"]
    t1, t2 = b["data"].tickers[1], b["data"].tickers[2]
    sim = b["data"].status.value.upper().startswith("SIMULATED")
    out = []
    if sim:
        out.append("**These figures come from a synthetic dataset and say nothing about real markets.**")
    out.append(f"We tested a classic pairs trade on {t1} and {t2} and asked whether staying out of the market during turbulent periods "
               f"improves it. The always-on version returned {s1['Cumulative Return']:.1%} with a worst peak-to-trough loss of "
               f"{abs(s1['Maximum Drawdown (%)']):.1%}; the version that trades only in calm markets returned {s2['Cumulative Return']:.1%} "
               f"with a worst loss of {abs(s2['Maximum Drawdown (%)']):.1%}.")
    if cl:
        out.append(f"Return per unit of risk (Sharpe ratio) moved from {s1['Annualized Sharpe Ratio']:.2f} to {s2['Annualized Sharpe Ratio']:.2f}. "
                   f"Verdict on the hypothesis: **{b['verdict']}**")
        if cl["return_lower"]:
            out.append("The calm-market version earned less in total: it gives up some return for a smoother ride.")
    if pm:
        out.append(f"During the March 2020 crash window the filter kept the strategy on the sidelines for {pm['inactive_share']:.0%} of days; "
                   f"over that window the always-on version returned {pm['s1_return']:.1%} and the filtered version {pm['s2_return']:.1%}.")
    cav = []
    if s.prob_type == "smoothed":
        cav.append("the calm/turbulent labels were produced with hindsight")
    if s.z_mode == "full_sample":
        cav.append("the trading signal used whole-period averages")
    cav.append("only one pair and one five-year window were tested")
    out.append("Caveats: " + "; ".join(cav) + ". Treat the result as an upper bound, not a forecast. This is research, not investment advice.")
    return out
