"""AI Copilot: grounded LLM answers with a deterministic rule-based fallback built from the same context."""
from __future__ import annotations

from dataclasses import dataclass

from ..utils.validation import validate_user_question
from ..analytics import narrative as nv
from .context_builder import to_json
from .llm_client import LLMUnavailable, chat, load_config
from .page_guides import guide_for, guide_markdown, match_faq
from .prompts import PAGE_RULES, SYSTEM_PROMPT, build_user_prompt


@dataclass
class CopilotAnswer:
    text: str
    source: str          # "LLM (<model>)" or "Rule-based fallback"
    grounded_keys: list
    warning: str | None = None


def _f(x, fmt="{:.3f}"):
    try:
        return "n/a" if x is None or x != x else fmt.format(x)
    except (TypeError, ValueError):
        return str(x)


def _pct(x):
    return _f(x, "{:.2%}")


def _stats_line(name, s):
    return (f"- [Data] {name}: cumulative return {_pct(s.get('Cumulative Return'))}, Sharpe {_f(s.get('Annualized Sharpe Ratio'))}, "
            f"max drawdown {_pct(s.get('Maximum Drawdown (%)'))}, {s.get('Number of Trades')} trades, "
            f"active {_pct(s.get('% Time Active'))}.")


def fallback_answer(question: str, ctx: dict, bundle: dict | None = None) -> str:
    q = question.lower()
    page_id = ctx.get("page_id")
    has_results = "strategy_1_always_on" in ctx
    if page_id:
        faq = match_faq(page_id, question)
        overview = any(k in q for k in ["explain this page", "this page", "how do i read", "how to read", "overview", "what is this",
                                        "how to use", "what can i", "help", "controls", "what does this show", "where should i start",
                                        "what is this project", "about this", "who built"])
        if faq or overview or not has_results:
            body = faq if faq else guide_markdown(page_id)
            if faq and not overview:
                body += f"\n\n_(Page: {guide_for(page_id)['title']}. Ask \"Explain this page\" for a full walkthrough.)_"
            return body + "\n\n_Answered from the page guide (rule-based; no LLM configured or LLM unavailable)._"
    if bundle is not None and any(k in q for k in ["recommend", "course of action", "what should", "should we", "should i", "portfolio manager", "next step", "adopt", "worth"]):
        return "\n\n".join(nv.recommendation(bundle)) + "\n\n_Rule-based; generated from the current results, so it changes when they change._"
    if bundle is not None and "interview" in q:
        return "\n\n".join(f"**{who}.** {qq}\n\n" + "\n\n".join(ps) for qq, who, ps in nv.interview(bundle)) + "\n\n_Draft talking points; rewrite in your own words._"
    if bundle is not None and any(k in q for k in ["discuss", "why did", "why does", "why do", "explain the result", "interpret"]):
        return "\n\n".join(nv.results_discussion(bundle)) + "\n\n_Generated from the current results._"
    parts = []
    d = ctx.get("data", {})
    if str(d.get("status", "")).upper().startswith("SIMULATED"):
        parts.append("> **Note:** these figures come from a SIMULATED dataset, not real market data; they only exercise the code.")
    s1, s2 = ctx.get("strategy_1_always_on", {}), ctx.get("strategy_2_regime_filtered", {})
    ch = ctx.get("settings_changed_from_assignment_defaults")
    if isinstance(ch, dict):
        parts.append("[Data] Non-default settings in use: " + ", ".join(f"{k}={v}" for k, v in ch.items()) + ".")

    if any(k in q for k in ["hypothes", "verdict", "improve", "outperform", "better", "worse", "support", "which strategy", "summar", "result"]):
        parts += [_stats_line("Strategy 1 (always on)", s1), _stats_line("Strategy 2 (regime-filtered)", s2)]
        parts.append(f"[Model] Verdict: **{ctx.get('verdict', 'n/a')}**")
        ev = ctx.get("evidence", {})
        if ev:
            parts.append(f"[Model] Drawdown change {_pct(ev.get('dd_reduction'))} (positive = smaller); trade-count change "
                         f"{_pct(ev.get('trade_change'))}; Strategy 2 gave up return: {ev.get('return_lower')}.")
        parts.append("[Interpretation] One pair, one window, in-sample. " + (
            "Smoothed probabilities and full-sample z-scores use hindsight, so treat this as an upper bound."
            if ctx.get("settings_changed_from_assignment_defaults") == "none (assignment defaults)" else
            "Settings differ from the assignment defaults, so these numbers are not directly comparable with the report."))
    elif any(k in q for k in ["cointegr", "hedge", "adf", "spread", "half"]):
        c = ctx.get("cointegration", {})
        parts.append(f"[Model] Hedge ratio {_f(c.get('beta'), '{:.4f}')}, ADF statistic {_f(c.get('adf_stat'))} "
                     f"(p = {_f(c.get('adf_pvalue'), '{:.4f}')}), Engle-Granger p = {_f(c.get('coint_pvalue'), '{:.4f}')}; "
                     f"half-life {_f(c.get('half_life_days'), '{:.1f}')} days. Cointegrated at 5%: {c.get('cointegrated_at_5pct')}.")
        parts.append("[Interpretation] A stationary spread is what a mean-reversion trade needs; the full-sample hedge ratio uses future data.")
    elif any(k in q for k in ["regime", "volatil", "markov", "ms-ar", "state"]):
        rm = ctx.get("regime_model")
        if rm:
            for k, v in rm.items():
                if isinstance(v, dict):
                    parts.append(f"- [Model] {k}: " + ", ".join(f"{a} {_f(b, '{:.4g}')}" for a, b in v.items()))
        else:
            parts.append(f"[Model] Regime model unavailable: {ctx.get('regime_model_error')}. Rule used: {ctx.get('regime_rule_used')}.")
    elif any(k in q for k in ["bds", "nonlinear", "non-linear", "residual"]):
        b = ctx.get("bds_test")
        if b:
            parts.append(f"[Model] BDS on AR(1) residuals of Strategy 1: AR(1) coefficient {_f(b.get('ar1_coefficient'))}, "
                         f"{_pct(b.get('share_of_combinations_rejecting_iid'))} of (m, epsilon) combinations reject i.i.d. (n = {b.get('n_obs')}).")
            parts.append("[Interpretation] Rejection means dependence remains after the linear AR(1) filter; it does not identify its form.")
        else:
            parts.append("The BDS test is not available for this run.")
    elif any(k in q for k in ["covid", "2020", "march", "crash", "post-mortem", "postmortem"]):
        p = ctx.get("march_2020_post_mortem")
        if p:
            parts.append(f"[Model] Window {p['window'][0]} to {p['window'][1]}: filter inactive {_pct(p.get('filter_inactive_share'))} of days; "
                         f"Strategy 1 {_pct(p.get('strategy_1_window_return'))}, Strategy 2 {_pct(p.get('strategy_2_window_return'))}.")
        else:
            parts.append("The post-mortem window is not inside the loaded data range.")
    elif any(k in q for k in ["limit", "caveat", "weak", "uncertain", "look-ahead", "lookahead"]):
        parts += ["- [Interpretation] Smoothed regime probabilities and full-sample hedge ratio/z-score use future data.",
                  "- [Interpretation] One ETF pair, one five-year window, a single major stress episode.",
                  "- [Interpretation] Costs are a flat 10 bps of notional; no borrow fees, slippage or capacity limits.",
                  *[f"- [Model warning] {w}" for w in ctx.get("model_warnings", [])]]
    else:
        parts += [_stats_line("Strategy 1 (always on)", s1), _stats_line("Strategy 2 (regime-filtered)", s2),
                  f"[Model] Verdict: **{ctx.get('verdict', 'n/a')}**",
                  "[Interpretation] Ask about the hypothesis, cointegration, the regime model, the BDS test, March 2020 or limitations."]
    parts.append("\n_Rule-based answer generated from app outputs (no LLM configured or LLM unavailable)._")
    return "\n\n".join(parts)


def ask(question: str, ctx: dict, style: str = "Executive summary", history: list[dict] | None = None, bundle: dict | None = None) -> CopilotAnswer:
    question = validate_user_question(question)
    cfg = load_config()
    keys = list(ctx.keys())
    if not cfg.configured:
        return CopilotAnswer(fallback_answer(question, ctx, bundle), "Rule-based fallback", keys,
                             "No LLM API key configured — showing a rule-based answer.")
    msgs = [{"role": "system", "content": SYSTEM_PROMPT + (PAGE_RULES if ctx.get("page_id") else "")}]
    for h in (history or [])[-6:]:
        if h.get("role") in ("user", "assistant"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:2000]})
    prompt_q = question
    if ctx.get("page_id"):
        g = guide_for(ctx["page_id"])
        prompt_q = (f"[The user is on the page '{g['title']}'. Use ctx.page_guide to explain what the page shows and how to read "
                    f"it, and the current values in the context where relevant.] {question}")
    msgs.append({"role": "user", "content": build_user_prompt(prompt_q, to_json(ctx), style)})
    try:
        return CopilotAnswer(chat(msgs, cfg), f"LLM ({cfg.model})", keys)
    except LLMUnavailable as exc:
        return CopilotAnswer(fallback_answer(question, ctx, bundle), "Rule-based fallback", keys,
                             f"LLM unavailable ({exc}) — showing a rule-based answer.")
