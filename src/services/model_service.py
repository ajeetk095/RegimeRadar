"""
Orchestration: every user selection flows data -> models -> strategies -> statistics through here, so changing a date, a pair or a
parameter always triggers a real recomputation. Heavy steps are cached separately: the Markov-switching fit depends only on the
data, so changing a threshold or cost re-runs the (cheap) strategies without refitting.

Caching: `st.cache_data` under Streamlit, `functools.lru_cache` elsewhere (tests). Arguments are hashable primitives/bytes.
"""
from __future__ import annotations

import functools

import numpy as np

from ..analytics import performance as perf
from ..analytics.strategy import run_both, trade_log
from ..data import providers as dp
from ..models.bds_test import bds_on_strategy
from ..models.cointegration import engle_granger, half_life, zscore_for
from ..models.regime import RegimeFitError, regime_filter, regime_summary
from ..utils.config import (ASSIGNMENT_END, ASSIGNMENT_START, COVID_WINDOW, MODE_LIVE, MODE_SIM, MODE_UPLOAD, PAIR_OPTIONS,
                            StrategySettings, validate_settings)
from ..utils.logging_config import get_logger

log = get_logger(__name__)


def _cache(ttl=None, max_entries=12):
    def deco(fn):
        try:
            import streamlit as st
            from streamlit.runtime import exists

            if exists():
                return st.cache_data(ttl=ttl, max_entries=max_entries, show_spinner=False)(fn)
        except Exception:  # noqa: BLE001
            pass
        return functools.lru_cache(maxsize=max_entries)(fn)
    return deco


def clear_memory_caches() -> None:
    for fn in list(globals().values()):
        if hasattr(fn, "cache_clear"):
            try:
                fn.cache_clear()
            except Exception:  # noqa: BLE001
                pass


@_cache(ttl=600, max_entries=8)       # live prices are end-of-day / delayed; re-download at most every 10 minutes
def load_data(mode: str, pair: str, start: str, end: str, upload_bytes: bytes | None = None, need_vix: bool = False) -> dp.PriceData:
    if pair not in PAIR_OPTIONS:
        raise dp.DataError(f"Unknown pair '{pair}'.")
    if mode == MODE_SIM:
        return dp.load_simulated(pair, start, end)
    if mode == MODE_UPLOAD:
        if not upload_bytes:
            raise dp.DataError("Upload a CSV first (columns: Date, SPY and the two pair tickers, optionally VIX).")
        pd_ = dp.parse_uploaded_csv(upload_bytes, pair)
        mask = (pd_.prices.index >= start) & (pd_.prices.index < end)
        if mask.sum() < dp.MIN_ROWS:
            raise dp.DataError(f"Only {int(mask.sum())} uploaded rows fall inside {start} to {end}.")
        pd_.prices = pd_.prices[mask]
        pd_.vix = pd_.vix[mask] if pd_.vix is not None else None
        return pd_
    return dp.load_live(pair, start, end, need_vix=need_vix)


@_cache(ttl=600, max_entries=8)
def fit_regimes(mode: str, pair: str, start: str, end: str, upload_bytes: bytes | None = None) -> dict:
    """Markov-switching fit on SPY log returns. Errors are returned (not raised) so the UI can show the documented fallback."""
    data = load_data(mode, pair, start, end, upload_bytes)
    r = np.log(data.prices["SPY"]).diff().dropna()
    try:
        out = regime_summary(r)
        out["error"] = None
        return out
    except RegimeFitError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - numerical failures inside statsmodels
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}


@_cache(max_entries=10)
def run_pipeline(mode: str, start: str, end: str, settings: StrategySettings, upload_bytes: bytes | None = None) -> dict:
    s = validate_settings(settings)
    need_vix = s.regime_source == "vix"
    data = load_data(mode, s.pair, start, end, upload_bytes, need_vix)
    px = data.prices
    t0, t1, t2 = data.tickers
    eg = engle_granger(px[t1], px[t2], t1, t2)
    z = zscore_for(eg, s.z_mode, s.z_window)
    reg = fit_regimes(mode, s.pair, start, end, upload_bytes)
    if not reg.get("error") and reg["smoothed_low"].index.max() != px.index.max():      # cached fit older than the freshly loaded prices
        for attr in ("clear", "cache_clear"):
            if hasattr(fit_regimes, attr):
                getattr(fit_regimes, attr)()
        reg = fit_regimes(mode, s.pair, start, end, upload_bytes)
    warnings: list[str] = []
    source = s.regime_source
    if source == "ms_ar" and reg.get("error"):
        warnings.append(f"The Markov-switching model did not fit ({reg['error']}). Using the assignment's documented fallback: VIX < "
                        f"{s.vix_threshold:g}.")
        source = "vix"
    p_low = None
    if not reg.get("error"):
        p_low = reg["smoothed_low"] if s.prob_type == "smoothed" else reg["filtered_low"]
    vix = data.vix
    if source == "vix" and vix is None:
        try:
            vix, label = dp.fetch_vix_series(start, end) if mode == MODE_LIVE else (None, "")
        except dp.DataError as exc:
            raise dp.DataError(f"The VIX rule needs a VIX series and none could be loaded: {exc}") from exc
    filt, rule = regime_filter(p_low, vix, px.index, source, s.active_threshold, s.vix_threshold)
    run = run_both(z, filt, px[t1], px[t2], eg["beta"], eg["spread"], s.entry_z, s.exit_z, s.cost_bps, s.exit_mode, s.rf)
    try:
        pm = perf.post_mortem(run, COVID_WINDOW)
        claims = perf.improvement_claims(run, pm)
        verdict = perf.verdict(claims)
    except ValueError as exc:
        pm, claims, verdict = None, None, None
        warnings.append(f"March 2020 post-mortem unavailable: {exc}")
    try:
        bds = bds_on_strategy(run["ret1"]["returns"])
    except ValueError as exc:
        bds = None
        warnings.append(f"BDS test unavailable: {exc}")
    if s.prob_type == "smoothed" and source == "ms_ar":
        warnings.append("Smoothed regime probabilities use the whole sample (look-ahead). Read the results as an upper bound.")
    if s.z_mode == "full_sample":
        warnings.append("The z-score and hedge ratio use the whole sample (look-ahead), as in the submitted notebook.")
    return {"settings": s, "mode": mode, "start": start, "end": end, "data": data, "eg": eg, "z": z, "half_life": half_life(eg["spread"]),
            "regime": reg, "regime_source_used": source, "rule": rule, "run": run, "pm": pm, "claims": claims, "verdict": verdict,
            "bds": bds, "log1": trade_log(run["pos1"], run["ret1"]["returns"]), "log2": trade_log(run["pos2"], run["ret2"]["returns"]),
            "warnings": warnings, "p_low": p_low, "vix": vix, "covid_window": COVID_WINDOW}


def robustness(bundle: dict) -> dict:
    """Extensions (clearly labelled in the UI): threshold, cost sweeps and a persistence-matched placebo test."""
    s, run, eg = bundle["settings"], bundle["run"], bundle["eg"]
    px = bundle["data"].prices
    t0, t1, t2 = bundle["data"].tickers
    out = {}
    if bundle["p_low"] is not None:
        out["threshold"] = perf.threshold_sweep(bundle["z"], bundle["p_low"], px[t1], px[t2], eg["beta"], eg["spread"], s.entry_z, s.exit_z,
                                                s.cost_bps, s.exit_mode, s.rf)
    out["cost"] = perf.cost_sweep(bundle["z"], run["filter_on"], run["pos1"], px[t1], px[t2], eg["beta"], eg["spread"], s.entry_z, s.exit_z,
                                  s.exit_mode, s.rf)
    return out


def placebo(bundle: dict, n: int = 300) -> dict | None:
    reg = bundle["regime"]
    if reg.get("error"):
        return None
    tm = reg["transition_matrix"]
    low = reg["low_state"]
    ps = [tm[0][0], tm[1][1]]
    s, eg, px = bundle["settings"], bundle["eg"], bundle["data"].prices
    t0, t1, t2 = bundle["data"].tickers
    return perf.placebo_filters(bundle["z"], px[t1], px[t2], eg["beta"], eg["spread"], s.entry_z, s.exit_z, s.cost_bps, s.exit_mode, s.rf,
                                ps[low], ps[1 - low], n=n)
