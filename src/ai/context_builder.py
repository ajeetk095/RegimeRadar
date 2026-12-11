"""Turns a computed pipeline bundle into the structured, validated context the AI layer is allowed to quote."""
from __future__ import annotations

import json

import numpy as np

from ..utils.config import DEFAULT_SETTINGS, NOTEBOOK_REFERENCE


def _num(x):
    if x is None:
        return None
    try:
        v = float(x)
        return None if np.isnan(v) else round(v, 5)
    except (TypeError, ValueError):
        return x


def build_context(b: dict, extra: dict | None = None) -> dict:
    s, run, eg, d = b["settings"], b["run"], b["eg"], b["data"]
    changed = {k: getattr(s, k) for k in DEFAULT_SETTINGS.__dataclass_fields__ if k != "pair" and getattr(s, k) != getattr(DEFAULT_SETTINGS, k)}
    ctx = {
        "data": {"status": d.status.value, "source": d.source_label, "pair": f"{d.tickers[1]} vs {d.tickers[2]}",
                 "first_date": str(d.prices.index.min().date()), "last_date": str(d.prices.index.max().date()),
                 "rows": int(len(d.prices)), "retrieved_at": d.retrieved_at},
        "settings_changed_from_assignment_defaults": changed or "none (assignment defaults)",
        "regime_rule_used": b["rule"], "regime_source_used": b["regime_source_used"],
        "cointegration": {k: _num(eg[k]) for k in ("alpha", "beta", "adf_stat", "adf_pvalue", "adf_lags", "adf_nobs", "coint_pvalue")}
        | {"cointegrated_at_5pct": bool(eg["cointegrated_at_5pct"]), "half_life_days": _num(b["half_life"]), "adf_crit": eg["adf_crit"]},
        "strategy_1_always_on": {k: _num(v) for k, v in run["sum1"]["stats"].items()},
        "strategy_2_regime_filtered": {k: _num(v) for k, v in run["sum2"]["stats"].items()},
        "model_warnings": b["warnings"],
    }
    reg = b["regime"]
    if not reg.get("error"):
        t = reg["table"]
        ctx["regime_model"] = {row: {c: _num(v) for c, v in t.loc[row].items()} for row in t.index}
        ctx["regime_model"]["log_likelihood"] = _num(reg["llf"])
    else:
        ctx["regime_model_error"] = reg["error"]
    if b["claims"]:
        c = b["claims"]
        ctx["verdict"] = b["verdict"]
        ctx["evidence"] = {k: _num(v) if not isinstance(v, (bool, np.bool_)) else bool(v) for k, v in c.items()}
    if b["bds"]:
        ctx["bds_test"] = {"ar1_coefficient": _num(b["bds"]["ar_coef"]), "share_of_combinations_rejecting_iid": _num(b["bds"]["share_rejecting"]),
                           "n_obs": b["bds"]["n_obs"], "min_abs_stat": _num(b["bds"]["table"]["bds_stat"].abs().min())}
    if b["pm"]:
        p = b["pm"]
        ctx["march_2020_post_mortem"] = {"window": list(b["covid_window"]), "filter_inactive_share": _num(p["inactive_share"]),
                                         "strategy_1_window_return": _num(p["s1_return"]), "strategy_2_window_return": _num(p["s2_return"])}
    if s.is_faithful and d.status.value.startswith(("Latest", "Historical")):
        ctx["submitted_notebook_reference_(not_computed_here)"] = {k: v for k, v in NOTEBOOK_REFERENCE.items() if k in ("strategy1", "strategy2", "hedge_ratio", "adf_stat", "pct_time_active")}
    try:
        from ..analytics import narrative as nv
        ctx["auto_findings"] = {"results_discussion": nv.results_discussion(b)[:3], "recommendation": nv.recommendation(b),
                                "caveats": nv.caveat(b)}
    except (KeyError, TypeError, ValueError):
        pass
    if extra:
        ctx.update(extra)
    return ctx


def to_json(ctx: dict, max_chars: int = 14000) -> str:
    s = json.dumps(ctx, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    return s if len(s) <= max_chars else s[:max_chars] + "\n... (truncated)"
