# Project overview
**Question.** Does switching a cointegration pairs trade off during high-volatility regimes improve risk-adjusted performance (higher Sharpe and smaller maximum drawdown)?
**Assignment constraints.** SPY for the regime; one pair (GLD/GDX analysed by the group; XLE/XOP, XLK/IYW selectable); 2017-01-01 to 2021-12-31; entry |z|>2, exit z=0; 10 bps cost per position change; Strategy 2 active when P(Low-Vol)>60% (VIX<20 documented fallback).
**Components.** Student B: Engle-Granger. Student C: MS-AR(1). Student A: BDS on Strategy 1 residuals.
**Architecture.** `src/data` (providers, cleaning) -> `src/models` (cointegration, regime, BDS) -> `src/analytics` (strategy, performance, summary) -> `src/services` (cached pipeline, export, contact) -> `src/visualization` + `pages/` (Streamlit) ; `src/ai` (grounded copilot).
