"""
Plain-language guides for every page. They feed the per-page assistant: the rule-based fallback answers from them directly and the
LLM receives the same text as grounding. Guides describe what a page shows and how to read it; current numbers always come from the
computed context, never from these texts.
"""
from __future__ import annotations

PAGE_GUIDES: dict[str, dict] = {
    "home": {
        "title": "Home",
        "purpose": "Entry point. States the hypothesis (strategic inactivity during high-volatility regimes improves the risk-adjusted "
                   "performance of a classic pairs trade) and links to every page.",
        "how_to_read": ["The cards show the selected pair, data source and window.",
                        "The page list follows the assignment: data, cointegration (Student B), regime model (Student C), BDS test "
                        "(Student A), the integrated back-test, the March 2020 post-mortem and robustness checks."],
        "controls": ["Sidebar: data source, ETF pair, dates, strategy rules, realism options, Refresh / Clear / Reset."],
        "caveats": ["Simulated data only exercises the code; it is not evidence about real markets."],
        "faq": [],
        "examples": ["What is this project about?", "Where should I start?", "What is the hypothesis?"],
    },
    "dash": {
        "title": "Strategy Dashboard",
        "purpose": "One-screen answer to the assignment question: did switching the pairs trade off in high-volatility regimes improve "
                   "risk-adjusted returns?",
        "how_to_read": [
            "Top cards: Strategy 1 (always on) and Strategy 2 (regime-filtered) Sharpe ratio and maximum drawdown, plus the share of days "
            "Strategy 2 was allowed to trade.",
            "The verdict is SUPPORTED only if Strategy 2 has both a higher Sharpe ratio and a smaller maximum drawdown; a lower cumulative "
            "return is the accepted trade-off.",
            "Equity chart: growth of $1 after costs for both strategies; red shading marks days the filter was off.",
            "Drawdown chart: distance below the running peak, so the deeper curve is the riskier strategy.",
            "Comparison panel: your current run next to the numbers printed by the submitted notebook (real Yahoo data)."],
        "controls": ["Quick range and display window, chart toggles, a what-if panel that re-runs both strategies with alternative rules, "
                     "and every sidebar setting."],
        "caveats": ["The default settings use full-sample statistics and smoothed regime probabilities, so results are an upper bound.",
                    "One pair, one five-year window, one major stress episode."],
        "faq": [
            {"keywords": ["verdict", "supported", "hypothesis"], "answer":
                "The hypothesis is judged supported only when Strategy 2 beats Strategy 1 on BOTH the annualised Sharpe ratio and the "
                "maximum drawdown. A lower total return is expected because the filter trades less."},
            {"keywords": ["sharpe"], "answer":
                "Sharpe ratio = mean daily return divided by its standard deviation, times the square root of 252, with a 0% risk-free "
                "rate. It measures return per unit of risk."},
            {"keywords": ["drawdown"], "answer":
                "Maximum drawdown is the largest fall from a previous peak of the equity curve. A smaller (less negative) number means a "
                "smoother ride."},
            {"keywords": ["trades", "number of trades"], "answer":
                "Number of Trades counts every position change, so an entry and its exit count as two. Strategy 2 can show more trades "
                "than Strategy 1 because it also closes positions when the regime filter switches off."},
            {"keywords": ["notebook", "reference", "compare"], "answer":
                "The comparison panel lists the figures printed by the group's submitted notebook. They only line up with a live run on "
                "the same pair, window and default settings; simulated or custom runs will differ by design."}],
        "examples": ["Explain this page", "Did the hypothesis hold?", "Why does Strategy 2 have more trades?", "What is the verdict based on?"],
    },
    "live": {
        "title": "Live Simulation",
        "purpose": "Runs both strategies on real market data downloaded now: a recent window with the latest signal, and a 30-year history to today.",
        "how_to_read": ["Press Run simulation in a tab to download data and run the model.",
                        "Latest market tab: the signal panel shows the z-score, the regime probability, whether the filter is ON and each strategy's position after the most recent close.",
                        "30-year tab: the same strategies over the longest history all three tickers share; a warning states the real start date if an ETF launched later; a calendar-year table shows consistency.",
                        "Real-time-valid mode uses filtered probabilities and a rolling z-score so nothing peeks at future data."],
        "controls": ["Real-time-valid checkbox, years of history, auto-refresh (latest tab), pair and rules from the sidebar."],
        "caveats": ["Yahoo Finance data are end-of-day and delayed, not tick-by-tick.", "A simulation is an in-sample replay, not a forecast or advice.",
                    "One hedge ratio over many years may not describe the pair throughout; check the ADF warning."],
        "faq": [{"keywords": ["real time", "real-time", "live", "delay"], "answer":
                 "The data come from Yahoo Finance daily bars, which can lag by about 15 minutes or more during market hours. This is the latest available data, not a tick-by-tick feed."},
                {"keywords": ["30", "years", "history", "start"], "answer":
                 "The 30-year tab requests data from 30 years ago, but the run starts on the first day when SPY and both ETFs all have data. If an ETF launched later, a warning says so and nothing is filled in."}],
        "examples": ["Explain this page", "What is today's signal?", "Why does the history start later than 30 years?"],
    },
    "data": {
        "title": "Data and Pair Selection",
        "purpose": "Shows exactly which prices went into the analysis, where they came from, and whether they are clean.",
        "how_to_read": ["The status banner says if data are live (latest available), historical, simulated or uploaded.",
                        "The metadata table lists source, last observation and retrieval time for each series.",
                        "The quality report lists rows, missing cells, duplicate dates, non-positive prices and calendar gaps."],
        "controls": ["Data source, pair, dates, optional CSV upload, price-chart range."],
        "caveats": ["Yahoo Finance and FRED publish end-of-day values with a delay; nothing here is real-time.",
                    "Yahoo's end date is exclusive, so 2021-12-31 returns data up to 2021-12-30."],
        "faq": [{"keywords": ["upload", "csv"], "answer":
                 "Upload a CSV with a Date column and columns named SPY and the two tickers of the selected pair (e.g. GLD and GDX), "
                 "and optionally VIX. Dates are sorted, duplicates dropped, and values must be positive."}],
        "examples": ["Explain this page", "Where does the data come from?", "How do I upload my own prices?"],
    },
    "coint": {
        "title": "Cointegration: The Arbitrageur (Student B)",
        "purpose": "Tests whether the two ETFs share a long-run price relationship, and estimates the hedge ratio the strategy uses.",
        "how_to_read": ["Hedge ratio: units of the second ETF held per unit of the first so the position is hedged against the common trend.",
                        "ADF statistic and p-value on the spread: a p-value below 0.05 rejects a unit root, i.e. the spread looks stationary.",
                        "The Engle-Granger p-value uses the correct residual-based critical values and is more conservative than the "
                        "plain ADF p-value the assignment asks for.",
                        "Half-life: typical days for the spread to close half its gap to the mean."],
        "controls": ["Pair and dates in the sidebar; z-score method (full-sample or rolling)."],
        "caveats": ["One hedge ratio is estimated over the whole window, so it uses future information relative to early dates.",
                    "Cointegration found in one window can disappear in another."],
        "faq": [{"keywords": ["correlation", "cointegration", "difference"], "answer":
                 "Correlation says returns move together; cointegration says the price LEVELS stay tied together, so the spread keeps "
                 "returning to a mean. A mean-reversion trade needs the second property."}],
        "examples": ["Explain this page", "What is the hedge ratio?", "Is the pair cointegrated?", "Correlation versus cointegration?"],
    },
    "regime": {
        "title": "Regime Detective (Student C)",
        "purpose": "Fits a two-regime Markov-switching AR(1) model to SPY returns to separate low- and high-volatility days.",
        "how_to_read": ["The parameter table gives each regime's mean return, AR(1) coefficient, volatility, persistence and expected duration.",
                        "The coloured SPY chart shows which regime was more probable each day.",
                        "The probability chart shows P(High-Volatility); Strategy 2 switches off when P(Low-Vol) drops below the threshold.",
                        "Smoothed probabilities use the whole sample; filtered probabilities use only data up to each day."],
        "controls": ["Probability type (smoothed or filtered), activation threshold, regime rule (Markov-switching or VIX)."],
        "caveats": ["Smoothed probabilities look into the future, so a live system would see something noisier and later.",
                    "If the optimiser fails, the app uses the assignment's documented VIX fallback and says so."],
        "faq": [{"keywords": ["smoothed", "filtered", "look-ahead", "lookahead"], "answer":
                 "Smoothed = P(regime | all data), filtered = P(regime | data up to today). Only the filtered one is available in real "
                 "time. Choose Filtered in the sidebar to see how much performance depends on hindsight."}],
        "examples": ["Explain this page", "What do the two regimes mean?", "Smoothed versus filtered?", "What if the model fails?"],
    },
    "bds": {
        "title": "Strategy Critic: BDS test (Student A)",
        "purpose": "Checks whether the always-on strategy's returns still contain non-linear structure after removing linear autocorrelation.",
        "how_to_read": ["An AR(1) model is fitted to Strategy 1's non-zero daily returns, and the BDS test is run on its residuals.",
                        "Each bar is a BDS z-statistic for one embedding dimension (m) and neighbourhood size (epsilon). Above 1.96 rejects "
                        "independence at 5%.",
                        "The share of rejections summarises all combinations."],
        "controls": ["Everything in the sidebar changes Strategy 1's returns and therefore the test."],
        "caveats": ["A rejection shows dependence of some non-linear kind; it does not say which one or that it is tradeable.",
                    "Only days with a position are used, so the sample is short."],
        "faq": [{"keywords": ["bds", "meaning", "reject"], "answer":
                 "The BDS test's null is that a series is independent and identically distributed. Rejecting it after an AR(1) filter "
                 "means non-linear dependence remains, which suggests the linear cointegration model is incomplete."}],
        "examples": ["Explain this page", "What does a rejection mean?", "Why test the residuals?"],
    },
    "backtest": {
        "title": "Backtest Lab",
        "purpose": "Runs Strategy 1 and Strategy 2 over the chosen window with transaction costs and lets you change every rule.",
        "how_to_read": ["Table: cumulative return, annualised Sharpe ratio, maximum drawdown, number of trades and % time active.",
                        "Equity and drawdown charts compare the two strategies; the filter-state chart shows when Strategy 2 was allowed to trade.",
                        "Trade logs list each episode with entry, exit, side, days held and net return including costs."],
        "controls": ["Entry and exit z-levels, cost in bps, activation threshold, regime rule, probability type, z-score method, exit mode."],
        "caveats": ["Costs are charged on notional at every position change, entry and exit alike.",
                    "In-sample test on one pair; not a forecast of live performance."],
        "faq": [{"keywords": ["cost", "bps", "transaction"], "answer":
                 "The cost is cost_bps/10,000 times the previous day's gross notional (|P1| + |beta|·|P2|), charged whenever the position changes."}],
        "examples": ["Explain this page", "How are costs applied?", "Which strategy is better?"],
    },
    "postmortem": {
        "title": "March 2020 Post-Mortem",
        "purpose": "Zooms into the COVID-19 crash window (default 15 Feb to 15 May 2020) to show what the regime filter did.",
        "how_to_read": ["Top panel: both strategies rebased to 1 at the window start.",
                        "Middle panel: spread z-score with the entry and exit levels.",
                        "Bottom panel: filter ON/OFF; the share of days OFF is quoted above the charts."],
        "controls": ["Window start and end can be changed within the loaded data."],
        "caveats": ["A single episode: avoiding it does not prove the filter works in general."],
        "faq": [{"keywords": ["why", "inactive", "off"], "answer":
                 "The filter turns off when the probability of the low-volatility regime falls to the threshold or below. During the crash "
                 "volatility spiked, the model moved to the high-volatility regime, and Strategy 2 was flat while Strategy 1 stayed exposed."}],
        "examples": ["Explain this page", "Was Strategy 2 inactive in March 2020?", "How much did it save or cost?"],
    },
    "robust": {
        "title": "Robustness Lab (extension)",
        "purpose": "Goes beyond the assignment to test whether the result is fragile: threshold and cost sweeps and a random-regime placebo test.",
        "how_to_read": ["Threshold sweep: Strategy 2 re-run for several activation thresholds.",
                        "Cost sweep: both strategies re-run for different transaction costs.",
                        "Placebo test: random regime paths with the same persistence as the fitted ones; the histogram shows where the real filter sits."],
        "controls": ["Number of placebo paths and the run button; other settings come from the sidebar."],
        "caveats": ["These are extensions, not part of the assignment.", "A placebo percentile is evidence, not proof."],
        "faq": [{"keywords": ["placebo"], "answer":
                 "The placebo test asks: if the on/off switch were random but equally persistent, how often would it do as well? If the real "
                 "filter is rarely matched, that argues against pure luck, though it cannot remove all data-snooping concerns."}],
        "examples": ["Explain this page", "What does the placebo test show?", "Is the result sensitive to costs?"],
    },
    "copilot": {
        "title": "AI Copilot",
        "purpose": "Chat assistant that explains the results using only the computed outputs.",
        "how_to_read": ["Answers are tagged by source: an LLM model or the rule-based fallback.", "Numbers come from the context table shown under the chat."],
        "controls": ["Question box, explanation style, clear chat."],
        "caveats": ["The assistant does not verify market facts and gives no investment advice."],
        "faq": [],
        "examples": ["Did the hypothesis hold?", "Summarise the results", "What do you recommend we do next?", "What are the limitations?"],
    },
    "method": {
        "title": "Report and Methodology",
        "purpose": "Non-technical executive summary generated from the current run, the methods and theory, references, the checks between the "
                   "report and notebook, and the limitations.",
        "how_to_read": ["The executive summary updates with the run and avoids model names.", "The methods table lists each model, its estimator and its source.",
                        "The consistency table records places where the submitted report and notebook disagree."],
        "controls": ["Sidebar settings change the summary text."],
        "caveats": ["The summary describes this in-sample run only."],
        "faq": [],
        "examples": ["Explain this page", "What are the limitations?", "Which references were used?"],
    },
    "about": {
        "title": "About",
        "purpose": "Project objective, academic context, team, technology and limitations.",
        "how_to_read": ["Read the objective and team first, then the technology and limitations."],
        "controls": [], "caveats": ["Group work: the three student components were written by different members."], "faq": [],
        "examples": ["What is this project?", "Who built it?", "What are the limitations?"],
    },
    "developer": {
        "title": "Developer",
        "purpose": "Short developer bio, profile links and a contact form.",
        "how_to_read": ["The form sends a message by email through the configured mail service; nothing is stored by the app."],
        "controls": ["Contact form: name, email, subject, message, consent box."],
        "caveats": ["Delivery needs mail credentials in the app's secrets."],
        "faq": [{"keywords": ["contact", "email", "form"], "answer":
                 "Fill in the form and tick the consent box. The message is sent by email to the developer and is not stored by the app."}],
        "examples": ["How do I contact the developer?", "Is my message stored?"],
    },
}


def guide_for(page_id: str) -> dict:
    return PAGE_GUIDES.get(page_id) or PAGE_GUIDES["home"]


def guide_markdown(page_id: str) -> str:
    g = guide_for(page_id)
    out = [f"**{g['title']}**", g["purpose"], "", "**How to read it**"] + [f"- {x}" for x in g["how_to_read"]]
    if g["controls"]:
        out += ["", "**Controls**"] + [f"- {x}" for x in g["controls"]]
    if g["caveats"]:
        out += ["", "**Keep in mind**"] + [f"- {x}" for x in g["caveats"]]
    return "\n".join(out)


def match_faq(page_id: str, question: str) -> str | None:
    q = question.lower()
    for item in guide_for(page_id).get("faq", []):
        if any(k in q for k in item["keywords"]):
            return item["answer"]
    return None
