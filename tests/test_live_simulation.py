"""Live Simulation page with Yahoo/FRED mocked (the build sandbox cannot reach them). Verifies wiring, labelling and honesty, not real prices."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import providers as dp

ROOT = Path(__file__).resolve().parents[1]


def _fake_prices(tickers, start, end):
    idx = pd.bdate_range(max(pd.Timestamp(start), pd.Timestamp("2004-11-18")), pd.Timestamp(end) - pd.Timedelta(days=1))   # one ETF 'launches' late
    rng = np.random.default_rng(1)
    n = len(idx)
    spy = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.95 * e[t - 1] + rng.normal(0, 0.4)
    b = np.maximum(0.5 * a + 5 + e, 1)
    return pd.DataFrame({tickers[0]: spy, tickers[1]: a, tickers[2]: b}, index=idx)


def _fake_vix(start, end):
    idx = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    return pd.Series(18 + np.random.default_rng(2).normal(0, 3, len(idx)), index=idx, name="VIX"), "FRED VIXCLS (mock)"


@pytest.fixture(autouse=True)
def _fresh_cache():
    import streamlit as st
    from src.services import model_service as ms
    st.cache_data.clear(); ms.clear_memory_caches()
    yield
    st.cache_data.clear(); ms.clear_memory_caches()


@pytest.fixture
def mocked(monkeypatch):
    monkeypatch.setattr(dp, "fetch_yahoo_prices", _fake_prices)
    monkeypatch.setattr(dp, "fetch_vix_series", _fake_vix)


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "0_Live_Simulation.py"), default_timeout=600)
    return at.run()


def test_page_loads_and_waits_for_button(mocked):
    at = _app()
    assert not at.exception and any("Press" in i.value for i in at.info)


def test_latest_run(mocked):
    at = _app()
    [b for b in at.button if b.key == "sim_btn_latest"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["sim_latest"]["bundle"]["data"].status.value.startswith("Latest")
    assert any("Latest signal" in s.value for s in at.subheader)


def test_history_30y_run_warns_about_late_start(mocked):
    at = _app()
    [b for b in at.button if b.key == "sim_btn_history30"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    b = at.session_state["sim_history30"]["bundle"]
    assert b["data"].prices.index.min() >= pd.Timestamp("2004-11-18")
    assert any("not 30" in w.value for w in at.warning)
    assert any("Calendar-year" in s.value for s in at.subheader)


def test_provider_failure_is_shown_not_faked(monkeypatch):
    def boom(*a, **k):
        raise dp.DataError("Yahoo Finance bulk download failed after retries")
    monkeypatch.setattr(dp, "fetch_yahoo_prices", boom)
    at = _app()
    [b for b in at.button if b.key == "sim_btn_latest"][0].click().run()
    assert not at.exception
    assert "sim_latest" not in at.session_state and "sim_latest_err" in at.session_state
    assert any("failed" in m.value for m in at.markdown)


def test_realtime_valid_toggle_changes_settings(mocked):
    at = _app()
    at.checkbox(key="live_rt").set_value(False).run()
    [b for b in at.button if b.key == "sim_btn_latest"][0].click().run()
    s = at.session_state["sim_latest"]["bundle"]["settings"]
    assert s.prob_type == "smoothed" and s.z_mode == "full_sample"
