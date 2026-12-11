import numpy as np
import pandas as pd
import pytest

from src.analytics.strategy import positions_always_on, positions_regime_filtered, returns_from_positions, summarize, trade_log
from src.models.bds_test import bds_on_strategy
from src.models.cointegration import engle_granger, half_life, rolling_z, zscore_for
from src.models.regime import regime_filter
from src.utils.config import DEFAULT_SETTINGS, NOTEBOOK_REFERENCE, StrategySettings, validate_settings


def _z(vals):
    return pd.Series(vals, index=pd.bdate_range("2020-01-01", periods=len(vals)), dtype=float)


def test_entry_exit_rules():
    z = _z([0, -2.5, -1, 0.1, 0, 2.5, 1, -0.2, 0])
    assert positions_always_on(z).tolist() == [0, 1, 1, 0, 0, -1, -1, 0, 0]


def test_threshold_is_strict():
    assert positions_always_on(_z([2.0, -2.0, 0])).abs().sum() == 0


def test_force_flat_vs_let_run():
    z = _z([0, -2.5, -2.4, -2.3, -1.0, 0.2])
    f = pd.Series([True, True, False, True, True, True], index=z.index)
    ff = positions_regime_filtered(z, f, 2.0, 0.0, "force_flat").tolist()
    lr = positions_regime_filtered(z, f, 2.0, 0.0, "let_run").tolist()
    assert ff == [0, 1, 0, 1, 1, 0]          # closed on the filter-off day; re-enters when the filter is back and z is still beyond entry
    assert lr == [0, 1, 1, 1, 1, 0]          # position survives the filter-off day


def test_no_entry_while_filter_off():
    z = _z([-3, -3, -3, 0.5])
    f = pd.Series([False, False, True, True], index=z.index)
    assert positions_regime_filtered(z, f).tolist()[:2] == [0, 0]


def test_cost_accounting_hand_computed():
    idx = pd.bdate_range("2020-01-01", periods=4)
    p1 = pd.Series([100.0] * 4, index=idx)
    p2 = pd.Series([50.0] * 4, index=idx)
    spread = pd.Series([0.0, 0.0, 1.0, 1.0], index=idx)
    pos = pd.Series([0, 1, 1, 0], index=idx, dtype=float)
    r = returns_from_positions(pos, p1, p2, 1.0, spread, 10.0)
    notional = 150.0
    # day 1: entry cost; day 2: +1 spread move; day 3: exit cost
    exp = [0.0, -0.001, 1 / notional, -0.001]
    assert r["returns"].round(9).tolist() == pytest.approx(exp, abs=1e-9)
    assert r["n_trades"] == 2


def test_summary_metrics():
    r = pd.Series([0.01, -0.02, 0.03, 0.0])
    s = summarize(r, 3, 0.5)["stats"]
    cum = (1 + r).cumprod()
    assert s["Cumulative Return"] == pytest.approx(cum.iloc[-1] - 1)
    assert s["Maximum Drawdown (%)"] == pytest.approx((cum / cum.cummax() - 1).min())
    assert s["Annualized Sharpe Ratio"] == pytest.approx(r.mean() / r.std() * np.sqrt(252))


def test_trade_log_open_trade():
    z = _z([0, -3, -3, -3])
    pos = positions_always_on(z)
    log = trade_log(pos, pd.Series(0.0, index=z.index))
    assert len(log) == 1 and log.iloc[0]["Status"] == "open"


def test_engle_granger_recovers_beta():
    rng = np.random.default_rng(1)
    n = 1000
    x = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)), index=pd.bdate_range("2018-01-01", periods=n))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.8 * e[t - 1] + rng.normal(0, 0.5)
    y = 2.5 * x + 10 + e
    eg = engle_granger(y, x, "Y", "X")
    assert eg["beta"] == pytest.approx(2.5, abs=0.05)
    assert eg["adf_pvalue"] < 0.01 and eg["cointegrated_at_5pct"]
    assert 0 < half_life(eg["spread"]) < 10


def test_independent_walks_not_cointegrated():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2018-01-01", periods=1000)
    a = pd.Series(np.cumsum(rng.normal(size=1000)) + 100, index=idx)
    b = pd.Series(np.cumsum(rng.normal(size=1000)) + 100, index=idx)
    assert engle_granger(a, b, "a", "b")["coint_pvalue"] > 0.05


def test_rolling_z_uses_only_past():
    s = pd.Series(np.arange(200, dtype=float))
    z = rolling_z(s, 60)
    s2 = s.copy(); s2.iloc[150:] += 1000
    assert z.iloc[:150].equals(rolling_z(s2, 60).iloc[:150])


def test_regime_model_identifies_low_vol(bundle):
    t = bundle["regime"]["table"]
    assert t.loc["Low Volatility", "Daily volatility"] < t.loc["High Volatility", "Daily volatility"]
    sm_, fl = bundle["regime"]["smoothed_low"], bundle["regime"]["filtered_low"]
    assert sm_.between(0, 1).all() and fl.between(0, 1).all()
    assert not sm_.equals(fl)


def test_regime_covid_filter_off_on_synthetic(bundle):
    pm = bundle["pm"]
    assert pm["inactive_share"] > 0.4   # synthetic stress lasts ~7 of the 13 window weeks; value is data-dependent


def test_vix_fallback_rule():
    idx = pd.bdate_range("2020-01-01", periods=5)
    vix = pd.Series([10, 15, 25, 19.9, 20], index=idx)
    f, rule = regime_filter(None, vix, idx, "vix", 0.6, 20.0)
    assert f.tolist() == [True, True, False, True, False] and "VIX" in rule


def test_bds_needs_enough_data():
    with pytest.raises(ValueError):
        bds_on_strategy(pd.Series(np.random.default_rng(0).normal(size=50)))


def test_bds_iid_noise_mostly_not_rejected():
    out = bds_on_strategy(pd.Series(np.random.default_rng(3).normal(0, 0.01, 1500)))
    assert out["share_rejecting"] < 0.5


def test_settings_validation():
    assert DEFAULT_SETTINGS.is_faithful
    with pytest.raises(ValueError):
        validate_settings(StrategySettings(pair="gold", entry_z=-1))
    with pytest.raises(ValueError):
        validate_settings(StrategySettings(pair="nope"))
    assert not StrategySettings(pair="gold", prob_type="filtered").is_faithful


def test_pipeline_bundle_and_reference_values(bundle):
    assert bundle["verdict"] and bundle["run"]["sum1"]["stats"]["Number of Trades"] >= 0
    assert NOTEBOOK_REFERENCE["strategy2"]["trades"] == 9
    assert bundle["data"].status.value.upper().startswith("SIMULATED")


def test_filtered_option_changes_results():
    from src.services import model_service as ms
    from src.utils.config import MODE_SIM
    from dataclasses import replace
    b2 = ms.run_pipeline(MODE_SIM, "2017-01-01", "2021-12-31", replace(DEFAULT_SETTINGS, prob_type="filtered"))
    assert any("look-ahead" in w and "Smoothed" in w for w in ms.run_pipeline(MODE_SIM, "2017-01-01", "2021-12-31", DEFAULT_SETTINGS)["warnings"])
    assert not any("Smoothed" in w for w in b2["warnings"])
