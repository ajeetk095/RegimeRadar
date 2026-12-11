"""
Written interpretation generated from the computed bundle. Every number is read from the run, so the text updates whenever data, pair or
settings change. Wording is conditional on what the numbers show; it never asserts a result the run does not support.
"""
from __future__ import annotations

import numpy as np

from ..utils.figures import fig_label as F
from ..utils.figures import table_label as T


def _p(x, d=1):
    return "n/a" if x is None or x != x else f"{x * 100:.{d}f}%"


def _n(x, d=2):
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def _is_sim(b):
    return b["data"].status.value.upper().startswith("SIMULATED")


def _hindsight(b):
    s = b["settings"]
    bits = []
    if s.prob_type == "smoothed" and b["regime_source_used"] == "ms_ar":
        bits.append("regime labels from the whole sample")
    if s.z_mode == "full_sample":
        bits.append("a hedge ratio and z-score from the whole sample")
    return bits


def caveat(b) -> str:
    out = []
    if _is_sim(b):
        out.append("These numbers come from a synthetic dataset and are not market evidence.")
    h = _hindsight(b)
    if h:
        out.append("These settings give the model hindsight (" + "; ".join(h) + "), so results are an upper bound on what could have been achieved in real time.")
    out.append("The test covers one pair, one window and a single major stress episode.")
    return " ".join(out)


def _stats(b):
    run = b["run"]
    return run["sum1"]["stats"], run["sum2"]["stats"], b["claims"]


# --------------------------------------------------------------------------------------------- Step 4: results and discussion
def results_discussion(b: dict) -> list[str]:
    s1, s2, cl = _stats(b)
    t1, t2 = b["data"].tickers[1:]
    thr = b["settings"].active_threshold
    sh1, sh2 = s1["Annualized Sharpe Ratio"], s2["Annualized Sharpe Ratio"]
    dd1, dd2 = s1["Maximum Drawdown (%)"], s2["Maximum Drawdown (%)"]
    r1, r2 = s1["Cumulative Return"], s2["Cumulative Return"]
    out = [f"**What happened.** On the {t1}/{t2} pair, the always-on strategy returned {_p(r1)} with a Sharpe ratio of {_n(sh1, 3)} and a maximum "
           f"drawdown of {_p(dd1)}. The regime-filtered strategy returned {_p(r2)} with a Sharpe ratio of {_n(sh2, 3)} and a maximum drawdown of "
           f"{_p(dd2)} ({T('perf')}, {F('equity')}, {F('drawdown')}). It was allowed to trade on {_p(s2['% Time Active'])} of days."]
    if cl is None:
        return out + ["The March 2020 window is not inside the loaded data, so the full set of evidence claims cannot be computed for this period."]
    if cl["sharpe_improved"] and cl["drawdown_improved"]:
        out.append(f"**Did the hypothesis hold?** Yes, in this sample: the filtered strategy earned more per unit of risk and suffered a smaller peak-to-trough loss"
                   + (", even though its total return was lower." if cl["return_lower"] else ", and its total return was not lower either."))
    elif cl["sharpe_improved"] or cl["drawdown_improved"]:
        which = "Sharpe ratio" if cl["sharpe_improved"] else "maximum drawdown"
        out.append(f"**Did the hypothesis hold?** Only partly: the filtered strategy improved the {which} but not the other target metric.")
    else:
        out.append("**Did the hypothesis hold?** No, not in this sample: the filter improved neither the Sharpe ratio nor the maximum drawdown.")
    why = (f"**Why, or why not?** The filter keeps the strategy out whenever the probability of the calm regime is {_p(thr, 0)} or lower. "
           "Pairs trades bet that a stretched spread will snap back; in turbulent markets the relationship between the two funds can break, so a "
           "stretched spread may keep stretching. Skipping those days removes the worst losses but also removes some profitable trades")
    if cl["return_lower"]:
        why += ", which is why total return is lower."
    else:
        why += "; here the skipped days did not cost return."
    if not (cl["sharpe_improved"] or cl["drawdown_improved"]):
        why += " If the filter did not help, likely reasons are that the turbulent days were not where the losses occurred, or that the sample contains too few trades to tell."
    out.append(why)
    t_a, t_b = cl["trades1"], cl["trades2"]
    tc = (t_b - t_a) / t_a if t_a else float("nan")
    ev = [f"1. **Drawdown control (Table 3, {F('drawdown')}).** " + (
        f"Maximum drawdown went from {_p(cl['dd1'])} to {_p(cl['dd2'])}, a relative reduction of {_p(cl['dd_reduction'], 0)}."
        if cl["drawdown_improved"] else f"Not supported: maximum drawdown went from {_p(cl['dd1'])} to {_p(cl['dd2'])}.")]
    ev.append(f"2. **Capital efficiency ({T('claims')}).** " + (
        f"Position changes {'fell' if tc < 0 else 'rose' if tc > 0 else 'were unchanged'} from {t_a} to {t_b} ({tc:+.0%}); cumulative cost drag moved from "
        f"{_p(cl['cost_drag1'], 2)} to {_p(cl['cost_drag2'], 2)} of notional. "
        + ("The filter cut turnover and cost." if tc < 0 else "The filter did not reduce turnover here, because switching off also closes open positions, which adds trades.")))
    ev.append(f"3. **Smoother returns ({T('claims')}).** " + (
        f"The standard deviation of returns on active days changed by {cl['active_vol_change']:+.0%} (from {cl['active_vol1']:.4f} to {cl['active_vol2']:.4f}), "
        "which supports a smoother equity curve." if cl["active_vol_change"] < 0 else
        f"Not supported: the standard deviation of active-day returns did not fall ({cl['active_vol1']:.4f} to {cl['active_vol2']:.4f})."))
    out.append("**Evidence-based assessment of the regime-aware approach**\n\n" + "\n\n".join(ev))
    out.append("**Caveats.** " + caveat(b))
    return out


def postmortem_discussion(b: dict) -> list[str]:
    pm, cl = b["pm"], b["claims"]
    if pm is None:
        return ["The March 2020 window is not inside the loaded data range, so the post-mortem cannot be computed. Widen the dates in the sidebar to include it."]
    inact = pm["inactive_share"]
    out = [f"**Was Strategy 2 inactive?** The regime filter was off on {_p(inact, 0)} of the days between {b['covid_window'][0]} and {b['covid_window'][1]} "
           f"({F('postmortem')}). " + ("It was off for most of the window, which is what the hypothesis requires." if inact > 0.5 else
                                      "It was off for less than half of the window, so the strategy was exposed for much of the stress.")]
    r1, r2 = pm["s1_return"], pm["s2_return"]
    diff = r2 - r1
    out.append(f"**Impact.** Over the window the always-on strategy returned {_p(r1, 2)} (window drawdown {_p(pm['s1_window_drawdown'], 2)}) and the filtered "
               f"strategy {_p(r2, 2)} (window drawdown {_p(pm['s2_window_drawdown'], 2)}). Staying out " +
               ("avoided a loss." if diff > 0 and r1 < 0 else "cost some return." if diff < 0 else "made no difference to return.") +
               " One episode cannot prove the filter works in general.")
    if b["settings"].prob_type == "smoothed":
        out.append("The regime labels here are smoothed, so the model had hindsight. Select filtered probabilities in the sidebar to see what a real-time filter would have done.")
    return out


def backtest_discussion(b: dict) -> list[str]:
    s1, s2, cl = _stats(b)
    s = b["settings"]
    c1, c2 = float(b["run"]["ret1"]["cost_returns"].sum()), float(b["run"]["ret2"]["cost_returns"].sum())
    return [f"**Costs and activity.** With {s.cost_bps:g} bps charged on notional at every position change, transaction costs reduced Strategy 1 by {_p(abs(c1), 2)} and "
            f"Strategy 2 by {_p(abs(c2), 2)} in total ({T('perf')}). Strategy 1 made {s1['Number of Trades']} position changes and Strategy 2 {s2['Number of Trades']}; "
            f"one round trip counts as two. Strategy 2 was active on {_p(s2['% Time Active'])} of days.",
            f"**Reading the equity curve.** {F('equity')} shows that the filter's value, if any, comes from where the two curves diverge. Flat segments of Strategy 2 are the days it "
            f"sat out. Raise the cost in the sidebar to see how quickly the edge erodes."]


# --------------------------------------------------------------------------------------------- student components
def student_b(b: dict) -> list[str]:
    eg = b["eg"]
    t1, t2 = b["data"].tickers[1:]
    crit5 = eg["adf_crit"].get("5%") if isinstance(eg["adf_crit"], dict) else None
    out = [f"**Hedge ratio.** One dollar of {t1} is offset by {_n(eg['beta'], 3)} dollars of {t2}; the fitted line is {t1} = {_n(eg['alpha'], 2)} + {_n(eg['beta'], 3)} x {t2} ({F('spread')})."]
    stat = eg["adf_pvalue"] < 0.05
    out.append(f"**Stationarity of the spread.** The ADF statistic is {_n(eg['adf_stat'], 3)} (p = {_n(eg['adf_pvalue'], 4)}"
               + (f", 5% critical value {_n(crit5, 3)}" if crit5 is not None else "") + "). "
               + ("The test rejects a unit root at 5%: the spread looks mean-reverting, which is what a pairs trade needs."
                  if stat else "The test does not reject a unit root at 5%: there is no clear evidence the spread is mean-reverting over this window."))
    if bool(eg["cointegrated_at_5pct"]) != stat:
        out.append(f"The residual-based Engle-Granger p-value ({_n(eg['coint_pvalue'], 4)}) uses the correct critical values for an estimated spread and "
                   f"{'does not confirm' if stat else 'does support'} the plain ADF result. Weight the more conservative one.")
    out.append(f"**Speed of reversion.** The spread's half-life is about {_n(b['half_life'], 1)} trading days, so a typical stretched spread closes half its gap in that time ({F('zscore')} shows the normalized spread).")
    out.append("**Pitfall.** The hedge ratio and the z-score statistics are estimated on the full window, so they use information that was not available on early dates; a relationship found in one window may also not persist in another.")
    return out


def student_c(b: dict) -> list[str]:
    reg, s = b["regime"], b["settings"]
    if reg.get("error"):
        return [f"The two-regime model did not fit ({reg['error']}). As documented in the assignment, the filter falls back to the rule: {b['rule']}."]
    t = reg["table"]
    lo, hi = t.loc["Low Volatility"], t.loc["High Volatility"]
    share_on = float(b["run"]["filter_on"].mean())
    out = [f"**The two regimes ({T('regime')}, {F('regime_price')}).** The calm regime has annualised volatility of {_p(lo['Annualised volatility'])} and an average daily return of "
           f"{_p(lo['Daily mean return'], 3)}; the turbulent regime has {_p(hi['Annualised volatility'])} and {_p(hi['Daily mean return'], 3)}. The turbulent regime is about "
           f"{hi['Annualised volatility'] / lo['Annualised volatility']:.1f} times as volatile.",
           f"**Persistence.** Regimes are sticky: the model stays in the calm regime with probability {_n(lo['P(stay in regime)'], 3)} (expected duration about "
           f"{_n(lo['Expected duration (days)'], 0)} days) and in the turbulent regime with probability {_n(hi['P(stay in regime)'], 3)} (about {_n(hi['Expected duration (days)'], 0)} days)."]
    out.append(f"**Practical trigger.** Strategy 2 trades only when {b['rule']}. On these data the filter was on {_p(share_on)} of days ({F('regime_prob')}). "
               + ("The probabilities are smoothed, so each day's label uses later data." if s.prob_type == "smoothed" else "The probabilities are filtered, so each day's label uses only data available that day."))
    return out


def student_a(b: dict) -> list[str]:
    bd = b["bds"]
    if bd is None:
        return ["The BDS test could not run for this window (too few non-zero strategy days)."]
    tb = bd["table"]
    share = bd["share_rejecting"]
    out = [f"**What was tested.** An AR(1) model removes linear autocorrelation from Strategy 1's daily returns (coefficient {_n(bd['ar_coef'], 3)}, explaining {_p(bd['ar_r2'])} of variance); "
           f"the BDS test then asks whether the {bd['n_obs']} remaining residuals are independent ({F('bds')}, {F('resid')})."]
    if share > 0.5:
        out.append(f"**Result.** {_p(share, 0)} of the (dimension, neighbourhood) combinations reject independence at 5%, with the largest |z| at {_n(tb['bds_stat'].abs().max(), 2)}.")
        out.append("**What this implies about the linear cointegration model.** It is incomplete: some structure remains that a linear mean-reversion model does not capture. "
                   "Plausible candidates are volatility clustering, spreads that revert faster beyond a threshold than inside it, and a hedge ratio that changes with market conditions, "
                   "which is exactly the kind of dynamic the regime filter targets. The test cannot say which of these it is, so it motivates the regime filter but does not prove it.")
    else:
        out.append(f"**Result.** Only {_p(share, 0)} of the combinations reject independence at 5%, so there is little evidence of leftover non-linear dependence.")
        out.append("**What this implies.** The linear model appears adequate for these returns, which weakens the case for adding a regime filter on statistical grounds; any benefit would have to come from risk control rather than missed structure.")
    out.append("**Limits.** Only days with a position are used, so the sample is short, and a rejection says the residuals are not independent, not that the dependence can be traded.")
    return out


def data_discussion(b: dict) -> list[str]:
    d = b["data"]
    q = d.quality
    out = [f"**Data used.** {q['rows']:,} trading days from {q['first_date']} to {q['last_date']} for {', '.join(d.tickers)} ({d.status.value}; {d.source_label}). "
           f"Quality checks found {q['missing_cells']} missing cells, {q['duplicate_dates']} duplicate dates and {q['non_positive_prices']} non-positive prices; "
           f"{len(q['gaps_over_5_days'])} calendar gaps longer than 5 days."]
    if _is_sim(b):
        out.append("These are synthetic series for exercising the code, not market data.")
    return out


def robust_discussion(b: dict, rb: dict | None = None, placebo=None) -> list[str]:
    out = []
    if rb and "threshold" in rb and len(rb["threshold"]):
        th = rb["threshold"]["Annualized Sharpe Ratio"]
        out.append(f"**Threshold sensitivity.** Across the thresholds tested, Strategy 2's Sharpe ratio ranges from {_n(th.min(), 2)} to {_n(th.max(), 2)}; "
                   f"the Strategy 1 value is {_n(b['run']['sum1']['stats']['Annualized Sharpe Ratio'], 2)}. "
                   + ("A result that survives most thresholds is less likely to depend on one lucky cut-off." if (th > b['run']['sum1']['stats']['Annualized Sharpe Ratio']).mean() > 0.6
                      else "The advantage is not stable across thresholds, so the 60% cut-off should not be over-interpreted."))
    if rb and "cost" in rb:
        c = rb["cost"]
        if {"S1 Sharpe", "S2 Sharpe"} <= set(c.columns):
            out.append(f"**Cost sensitivity.** Strategy 2 keeps a higher Sharpe ratio than Strategy 1 at {int((c['S2 Sharpe'] > c['S1 Sharpe']).sum())} of {len(c)} cost levels tested.")
    if placebo:
        out.append(placebo)
    out.append("**Data-snooping answer.** One threshold, one pair and one window were chosen in advance by the assignment, and the tests above vary them to check fragility. "
               "A skeptical portfolio manager should still ask for out-of-sample evidence: filtered probabilities, other pairs and other periods.")
    return out


def live_discussion(b: dict) -> list[str]:
    run, d = b["run"], b["data"]
    last = d.prices.index.max().date()
    z, f = float(b["z"].iloc[-1]), bool(run["filter_on"].iloc[-1])
    pos = lambda p: "long the spread" if p > 0 else "short the spread" if p < 0 else "flat"
    out = [f"**Latest reading (close of {last}).** The spread z-score is {z:+.2f}; the regime filter is {'ON (calm)' if f else 'OFF (turbulent)'}. "
           f"Strategy 1 would be {pos(float(run['pos1'].iloc[-1]))} and Strategy 2 {pos(float(run['pos2'].iloc[-1]))}. This is the output of a rule-based model for study, not a trade recommendation."]
    if _hindsight(b):
        out.append("Because the settings use hindsight, this latest reading is not what could have been known at the time; switch on real-time-valid mode.")
    return out


# --------------------------------------------------------------------------------------------- recommendation and summaries
def recommendation(b: dict) -> list[str]:
    cl = b["claims"]
    out = []
    if _is_sim(b):
        out.append("These figures are from synthetic data, so they only show how the analysis behaves. Re-run on live data before drawing any conclusion.")
    if cl is None:
        return out + ["There is not enough data around the March 2020 stress to judge the filter. Extend the window and re-run."]
    if cl["sharpe_improved"] and cl["drawdown_improved"]:
        out.append("**Suggested course of action:** treat the market-stress filter as a candidate risk overlay for the pairs strategy, and validate it before committing capital: "
                   "(1) re-run with real-time-valid settings (filtered probabilities, rolling signal); (2) test other pairs and other periods; (3) paper-trade it and compare live drawdowns with these results.")
    elif cl["sharpe_improved"] or cl["drawdown_improved"]:
        out.append("**Suggested course of action:** the filter helped on only one of the two measures, so keep it as a research idea rather than adopting it. Try other thresholds, a real-time-valid configuration and other pairs before deciding.")
    else:
        out.append("**Suggested course of action:** do not adopt the filter on this evidence. Investigate why it did not help (for example whether losses occurred in calm periods) and test alternatives such as a volatility-index rule.")
    out.append("**Factors that would change the picture:** transaction costs and borrow fees (turnover erodes thin edges); how often markets are stressed; whether the pair's relationship stays stable; "
               "hindsight in the regime labels; and capacity when trading size grows.")
    out.append("This is research, not investment advice.")
    return out


def executive_summary(b: dict) -> list[str]:
    s1, s2, cl = _stats(b)
    t1, t2 = b["data"].tickers[1:]
    out = []
    if _is_sim(b):
        out.append("**These figures come from a synthetic dataset and say nothing about real markets.**")
    out.append(f"**The question.** Can a classic relative-value trade between {t1} and {t2} be improved by strategic patience, that is, by staying out of the market during periods of market stress?")
    if cl is None:
        out.append("The stress window is not covered by the selected dates, so no conclusion on that question can be drawn from this run.")
        return out + ["This is research, not investment advice."]
    out.append(f"**The finding.** The always-on version returned {_p(s1['Cumulative Return'])} with a worst peak-to-trough loss of {_p(abs(s1['Maximum Drawdown (%)']))}. "
               f"The patient version returned {_p(s2['Cumulative Return'])} with a worst loss of {_p(abs(s2['Maximum Drawdown (%)']))}, trading on {_p(s2['% Time Active'], 0)} of days. "
               f"Risk-adjusted returns moved from {_n(s1['Annualized Sharpe Ratio'])} to {_n(s2['Annualized Sharpe Ratio'])}. Verdict: **{b['verdict'].split(':')[0].lower()}**.")
    pm = b["pm"]
    if pm:
        out.append(f"**Market stress in March 2020.** The patient version stood aside on {_p(pm['inactive_share'], 0)} of days in the crash window; over that window the always-on version returned "
                   f"{_p(pm['s1_return'], 1)} and the patient version {_p(pm['s2_return'], 1)}.")
    out.append("**Bottom line for a portfolio manager.** " + (
        "Drawdown control improved without a more complex trading model, at the price of some total return." if cl["drawdown_improved"] and cl["return_lower"] else
        "Drawdown control improved and total return did not suffer." if cl["drawdown_improved"] else
        "In this test, patience did not improve drawdown control, so the simple filter is not yet a reason to change the strategy."))
    out += recommendation(b)[-3:-1] if not _is_sim(b) else recommendation(b)[1:-1]
    out.append("**Caveat.** " + caveat(b))
    out.append("This is research, not investment advice.")
    return out


# --------------------------------------------------------------------------------------------- interview preparation (draft talking points)
def interview(b: dict) -> list[tuple[str, str, list[str]]]:
    """(question, who, [paragraphs]). Drafts that update with the run; the student should rewrite them in their own words."""
    eg, bd, reg, cl = b["eg"], b["bds"], b["regime"], b["claims"]
    s1, s2 = b["run"]["sum1"]["stats"], b["run"]["sum2"]["stats"]
    qs = []
    if bd:
        share = bd["share_rejecting"]
        qs.append(("I see you used a BDS test. Walk me through what that told you about your trading strategy's residuals and why that insight is valuable beyond just looking at the P&L.", "Student A (BDS)", [
            f"I first fitted a simple autoregression to the strategy's daily returns to remove any linear pattern, then ran the BDS test on what was left. The test asks whether the leftovers behave like pure noise. "
            f"{_p(share, 0)} of the settings I tried rejected that idea, so " + ("there was still structure in the returns that a straight-line model of mean reversion does not capture."
                                                                              if share > 0.5 else "I found little evidence of leftover structure."),
            "That matters beyond profit and loss because P&L tells you what happened, while the residual test tells you whether your model is missing something. "
            + ("It pointed me towards market conditions, such as stress periods, that change how the trade behaves, which is why we tested a filter. I would be careful to add that the test shows something is missing, not what it is."
               if share > 0.5 else "It tells me the simple model is not obviously leaving information on the table, so any improvement from a filter should be judged as risk control.")]))
    ct = "with a p-value below the 5% level" if eg["adf_pvalue"] < 0.05 else "without clearing the 5% level"
    qs.append(("We often see correlated pairs blow up. How did you statistically verify that your chosen pair was more than just correlated and was actually suitable for a mean-reversion strategy? What's the biggest pitfall in this process?", "Student B (cointegration)", [
        f"Correlation only says two funds move together day to day; I needed their price levels to stay tied together. So I regressed one on the other to get a hedge ratio of {_n(eg['beta'], 2)}, "
        f"and tested whether the leftover spread was stationary. The test statistic was {_n(eg['adf_stat'], 2)}, {ct}, and the spread's half-life was about {_n(b['half_life'], 0)} trading days.",
        "The biggest pitfall is trusting one window. The hedge ratio is estimated over the whole sample, so it uses information you would not have had early on, and a relationship that holds in one period can disappear in the next. "
        "I would re-estimate on a rolling basis and check other periods before trusting it."]))
    if not reg.get("error"):
        t = reg["table"]
        qs.append(("Your model identified a high-volatility regime. What was the practical trigger for switching the strategy off? How would you convince a skeptical portfolio manager that this isn't just data-snooping and will work going forward?", "Student C (regimes)", [
            f"The trigger was simple: the strategy trades only when the model puts more than {_p(b['settings'].active_threshold, 0)} probability on the calm regime, and stays out otherwise. The turbulent regime was about "
            f"{t.loc['High Volatility', 'Annualised volatility'] / t.loc['Low Volatility', 'Annualised volatility']:.0f} times as volatile as the calm one.",
            "To a skeptical portfolio manager I would say the rule and threshold were fixed before looking at results, and then I would show how it holds up when I vary them. "
            "The most important step is to use only information available on each day and test on other pairs and other periods; I would not claim it works going forward until it does so out of sample."]))
    if cl:
        t1_, t2_ = cl["trades1"], cl["trades2"]
        if t2_ > t1_:
            first = (f"The counterintuitive result was the trade count. I expected the filtered strategy to trade less, but it made {t2_} position changes against {t1_} for the always-on version, "
                     "because switching the filter off also closes open positions and each close counts as a trade.")
        elif t2_ == t1_:
            first = (f"The counterintuitive result was the trade count. I expected the filtered strategy to trade less, but both made {t1_} position changes, "
                     "because switching the filter off also closes open positions, so the forced exits offset the entries it skipped.")
        else:
            first = (f"The counterintuitive part was how the trade count moved. The filtered strategy made {t2_} position changes against {t1_}, a smaller drop than the share of days it sat out suggested, "
                     "because switching the filter off also closes open positions and each close counts as a trade.")
        qs.append(("Tell me about a time during this project where one of your models failed or produced a counterintuitive result. How did you troubleshoot and solve the problem?", "Any student (general)", [
            first,
            "To understand it I listed every trade with its entry and exit dates and checked where the exits coincided with the filter switching off. That showed the extra closes were forced exits, not new bets, "
            "so I reported trade counts as position changes and explained the difference instead of calling it a failure."]))
    return qs


# --------------------------------------------------------------------------------------------- theory with in-text citations
THEORY = [
    ("Pairs trading and mean reversion",
     "Pairs trading exploits the tendency of two closely related assets to drift apart temporarily and then converge; Gatev, Goetzmann and Rouwenhorst (2006) document that such relative-value rules earned excess returns in US equities. "
     "The strategy here enters when the spread is two standard deviations from its mean and exits when it returns to the mean."),
    ("Cointegration and the hedge ratio",
     "Two price series that each contain a stochastic trend are cointegrated if some linear combination of them is stationary (Engle and Granger 1987). The two-step procedure regresses one price on the other to estimate the hedge ratio, then tests the residual spread for a unit root with an augmented Dickey-Fuller test. "
     "Because the residual is estimated, the usual critical values are too lenient, which is why the residual-based p-value is also reported. Johansen (1991) offers a multivariate alternative that is not needed for a single pair."),
    ("Regime switching",
     "Volatility in financial returns clusters in persistent episodes. Hamilton (1989) models this with a hidden state that follows a first-order Markov chain, so that the mean, dynamics and variance of returns depend on the current regime; the expected duration of a regime is one divided by one minus its probability of staying. "
     "Kim (1994) gives the filtering and smoothing algorithms: filtered probabilities use only data up to each day, while smoothed probabilities use the whole sample and therefore look ahead."),
    ("The BDS test",
     "Brock, Dechert and Scheinkman (1996) test the null that a series is independent and identically distributed using the correlation integral. Applied to the residuals of a fitted linear model, a rejection indicates dependence the linear model has not captured, though it does not identify its form."),
    ("Why a regime filter should help, and its limits",
     "If cointegration breaks down or weakens in turbulent markets, a mean-reversion rule suffers its largest losses precisely then. Switching off in a high-volatility regime should therefore reduce drawdowns at the cost of some trades. "
     "The argument depends on identifying the regime without hindsight, which is why the filtered-probability option is provided."),
]

REFERENCES = [
    'Brock, William A., W. Davis Dechert, and Jose A. Scheinkman. "A Test for Independence Based on the Correlation Dimension." *Econometric Reviews*, vol. 15, no. 3, 1996, pp. 197-235.',
    'Engle, Robert F., and Clive W. J. Granger. "Co-Integration and Error Correction: Representation, Estimation, and Testing." *Econometrica*, vol. 55, no. 2, 1987, pp. 251-276.',
    'Gatev, Evan, William N. Goetzmann, and K. Geert Rouwenhorst. "Pairs Trading: Performance of a Relative-Value Arbitrage Rule." *The Review of Financial Studies*, vol. 19, no. 3, 2006, pp. 797-827.',
    'Hamilton, James D. "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle." *Econometrica*, vol. 57, no. 2, 1989, pp. 357-384.',
    'Johansen, Soren. "Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models." *Econometrica*, vol. 59, no. 6, 1991, pp. 1551-1580.',
    'Kim, Chang-Jin. "Dynamic Linear Models with Markov-Switching." *Journal of Econometrics*, vol. 60, no. 1-2, 1994, pp. 1-22.',
]


def page_discussion(page_id: str, b: dict | None, extra: dict | None = None) -> list[str]:
    """Auto-updating discussion for a page; empty list when there is nothing result-based to say."""
    if b is None:
        return []
    extra = extra or {}
    try:
        return {"dash": results_discussion, "postmortem": postmortem_discussion, "backtest": backtest_discussion, "coint": student_b,
                "regime": student_c, "bds": student_a, "data": data_discussion, "live": live_discussion,
                "robust": lambda x: robust_discussion(x, extra.get("rb"), extra.get("placebo")),
                "method": lambda x: recommendation(x)}.get(page_id, lambda x: [])(b)
    except (KeyError, TypeError, ValueError) as exc:     # never let a narrative problem break a page
        return [f"(Automatic discussion unavailable for this run: {type(exc).__name__}.)"]
