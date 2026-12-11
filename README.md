# RegimeRadar

*Regime-aware pairs trading: know when to sit out.*

Interactive Streamlit app (formerly "Regime-Aware Pairs Trader") that rebuilds the MScFE 692 Capstone Review **GWP2** research ("The Regime-Aware Pairs Trader", Group 16601): a cointegration pairs trade on gold ETFs (GLD/GDX; XLE/XOP and XLK/IYW also selectable), filtered by a Markov-switching volatility regime on SPY, with a BDS test of the strategy's residuals and a March 2020 post-mortem.

> Research and education only. Not investment advice. In-sample, one pair, one window.

## What it does
| Page | Content |
|---|---|
| Live Simulation | Real market data with a Run button: latest signal on a recent window, and a 30-year history to today (starts on the first day SPY and both ETFs all have data) |
| Strategy Dashboard | Verdict, Sharpe / drawdown / return / trades, equity and drawdown charts, what-if panel, comparison with the notebook's printed numbers |
| Data and Pair Selection | Provenance, quality report, prices, CSV upload |
| Cointegration (Student B) | Engle-Granger hedge ratio, ADF test, half-life, z-score |
| Regime Detective (Student C) | 2-regime MS-AR(1), smoothed or filtered P(Low-Vol), VIX fallback |
| Strategy Critic, BDS (Student A) | BDS test on AR(1) residuals |
| Backtest Lab | Results table, trade logs, cost drag, CSV/Excel/PDF export |
| March 2020 Post-Mortem | Crash-window analysis and computed evidence claims |
| Robustness Lab | Extensions: threshold sweep, cost sweep, random-regime placebo |
| Every page | **Discussion of these results** (auto-updates with the run, cites numbered figures and tables) and a **discussion forum** |
| AI Copilot + per-page assistant | Grounded answers; rule-based fallback without an LLM key |
| Report and Methodology / About / Developer | Executive summary, results and discussion, recommendation, student interpretations, theory with in-text citations, interview draft answers, MLA references, report-vs-notebook checks, Markdown/PDF report export, team credit, contact form |

## Data modes (always labelled in the UI)
- **Live**: Yahoo Finance end-of-day prices (VIX from Yahoo, else FRED). Delayed, not real-time.
- **Simulated**: the notebook's synthetic generator, for exercising the code. Not market evidence.
- **Upload**: your CSV (`Date, SPY, <ticker1>, <ticker2>[, VIX]`).
If a provider fails the app shows the error; it never substitutes fake values.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q            # offline; providers are mocked
```

## Deploy on Streamlit Community Cloud
1. Push this folder to GitHub (the real `.streamlit/secrets.toml` is git-ignored).
2. share.streamlit.io -> New app -> select the repo, branch `main`, main file `app.py`.
3. App settings -> Secrets: paste the keys you need from `.streamlit/secrets.toml.example` (all optional).
4. Python version: 3.11 (`runtime.txt`).

## Secrets
No keys are stored in the code. Optional: `FRED_API_KEY`, `LLM_API_KEY`/`OPENROUTER_API_KEY`, `SMTP_*` or `FORMSPREE_ENDPOINT`. See `documentation/SECURITY.md`.

## Faithfulness to the submitted notebook
Defaults reproduce the notebook's rules (including its look-ahead: smoothed probabilities, full-sample z-score, force-flat exit). `tests/test_notebook_parity.py` executes the notebook's own functions on identical synthetic data and requires identical results. Real-data figures printed by the notebook are kept as a clearly labelled static reference (`NOTEBOOK_REFERENCE`); they were not re-derived here. See `documentation/VALIDATION_REPORT.md`.

## Credits
Group 16601: Ajeet Kumar (Student A, BDS), Peekarn Choochaow (Student B, cointegration), Catherine Wanjiru Kibutiri (Student C, regime model). App engineering by Ajeet Kumar. Original notebook and report are preserved in `notebooks/` (one hard-coded API key redacted).
