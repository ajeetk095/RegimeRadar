import numpy as np
import pandas as pd
import pytest

from src.data import providers as dp


def test_simulated_is_labelled(sim):
    assert sim.status == dp.DataStatus.SIMULATED and sim.vix is not None
    assert list(sim.prices.columns) == ["SPY", "GLD", "GDX"]
    assert sim.quality["duplicate_dates"] == 0


def test_simulated_deterministic():
    a, b = dp.load_simulated("gold"), dp.load_simulated("gold")
    pd.testing.assert_frame_equal(a.prices, b.prices)


def test_window_too_short_rejected():
    with pytest.raises(dp.DataError):
        dp.load_simulated("gold", "2017-01-01", "2017-06-01")


def _csv(df):
    return df.to_csv().encode()


def _frame(n=700):
    idx = pd.bdate_range("2018-01-01", periods=n)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: 100 + np.cumsum(rng.normal(size=n)) + 50 for c in ("SPY", "GLD", "GDX")}, index=idx)
    df.index.name = "Date"
    return df


def test_upload_valid_and_status():
    out = dp.parse_uploaded_csv(_csv(_frame()), "gold")
    assert out.status == dp.DataStatus.UPLOADED and len(out.prices) == 700


def test_upload_missing_column():
    with pytest.raises(dp.DataError):
        dp.parse_uploaded_csv(_csv(_frame().drop(columns="GDX")), "gold")


def test_upload_bad_dates_and_empty_and_garbage():
    df = _frame().reset_index()
    df["Date"] = df["Date"].astype(str)
    df.loc[3, "Date"] = "not a date"
    with pytest.raises(dp.DataError):
        dp.parse_uploaded_csv(df.to_csv(index=False).encode(), "gold")
    with pytest.raises(dp.DataError):
        dp.parse_uploaded_csv(b"", "gold")
    with pytest.raises(dp.DataError):
        dp.parse_uploaded_csv(b"\x00\x01\x02garbage", "gold")


def test_upload_nonpositive_rejected():
    df = _frame()
    df.iloc[10, 1] = -5
    with pytest.raises(dp.DataError):
        dp.parse_uploaded_csv(_csv(df), "gold")


def test_upload_duplicates_dropped_and_sorted():
    df = _frame()
    dup = pd.concat([df, df.iloc[[5]]]).sort_index(ascending=False)
    out = dp.parse_uploaded_csv(_csv(dup), "gold")
    assert out.prices.index.is_monotonic_increasing and not out.prices.index.duplicated().any()


def test_live_failure_is_error_not_fake(monkeypatch):
    def boom(*a, **k):
        raise dp.DataError("offline")
    monkeypatch.setattr(dp, "fetch_yahoo_prices", boom)
    with pytest.raises(dp.DataError):
        dp.load_live("gold", "2017-01-01", "2021-12-31", False)
