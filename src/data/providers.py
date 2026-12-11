"""
Data acquisition: Yahoo Finance prices, VIX (Yahoo, then FRED), a labelled simulated dataset and user CSV uploads.

Rules this module enforces (master prompt sections 9 and 23):
* every dataset carries its source, status, retrieval time and per-series metadata;
* a failed provider raises `DataError` with a readable reason and NEVER returns invented values;
* simulated data is only produced when the caller explicitly asks for it and is always labelled SIMULATED.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np
import pandas as pd
import requests

from ..utils.config import (ASSIGNMENT_END, ASSIGNMENT_START, FRED_VIX_SERIES, MARKET_TICKER, PAIR_OPTIONS, VIX_TICKER,
                            get_secret)
from ..utils.logging_config import get_logger, redact

log = get_logger(__name__)
MIN_ROWS = 500


class DataError(RuntimeError):
    """A provider failed or returned unusable data. The message is safe to show to users (keys are scrubbed)."""


class DataStatus(str, Enum):
    LATEST = "Latest available (end-of-day, delayed)"
    HISTORICAL = "Historical (end-of-day)"
    SIMULATED = "SIMULATED"
    UPLOADED = "User-uploaded"


@dataclass
class PriceData:
    prices: pd.DataFrame            # columns: SPY, leg1, leg2 (real tickers as column names)
    vix: pd.Series | None
    status: DataStatus
    source_label: str
    pair: str
    tickers: tuple
    metas: list = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)
    retrieved_at: str = ""

    @property
    def leg1(self) -> str:
        return self.tickers[1]

    @property
    def leg2(self) -> str:
        return self.tickers[2]


# ---------------------------------------------------------------------------------------------------- helpers
def _retry(fn, name: str, retries: int = 3, backoff: float = 1.5):
    last = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - provider errors are heterogeneous
            last = exc
            log.warning("%s attempt %d/%d failed: %s", name, attempt, retries, type(exc).__name__)
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise DataError(f"{name} failed after {retries} attempts ({type(last).__name__}: {redact(str(last))[:160]})")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def quality_report(px: pd.DataFrame, vix: pd.Series | None = None) -> dict:
    """Missing values, duplicates, non-positive prices, and calendar gaps — computed on the RAW frame before cleaning."""
    idx = px.index
    gaps = pd.Series(idx[1:] - idx[:-1], index=idx[1:]) if len(idx) > 1 else pd.Series(dtype="timedelta64[ns]")
    big = gaps[gaps > pd.Timedelta(days=5)]
    rep = {
        "rows": int(len(px)),
        "first_date": str(idx.min().date()) if len(px) else None,
        "last_date": str(idx.max().date()) if len(px) else None,
        "missing_cells": int(px.isna().sum().sum()),
        "duplicate_dates": int(idx.duplicated().sum()),
        "non_positive_prices": int((px <= 0).sum().sum()),
        "gaps_over_5_days": [f"{d.date()} (+{g.days}d)" for d, g in big.items()][:10],
        "monotonic_index": bool(idx.is_monotonic_increasing),
    }
    if vix is not None:
        rep["vix_rows"] = int(vix.notna().sum())
        rep["vix_missing"] = int(vix.isna().sum())
    return rep


def clean_prices(px: pd.DataFrame, vix: pd.Series | None) -> tuple[pd.DataFrame, pd.Series | None]:
    """Sort, drop duplicate dates, forward-fill isolated holes (as the notebook did), drop leading NaNs, align VIX."""
    px = px.sort_index()
    px = px[~px.index.duplicated(keep="last")]
    if (px <= 0).any().any():
        raise DataError("Prices contain zero or negative values; cannot compute log returns.")
    px = px.ffill().dropna()
    if vix is not None:
        vix = vix.sort_index()
        vix = vix[~vix.index.duplicated(keep="last")]
        vix = vix.reindex(px.index).ffill().dropna()
        px, vix = px.align(vix, join="inner", axis=0)
    if len(px) < MIN_ROWS:
        raise DataError(f"Only {len(px)} usable trading days after cleaning; at least {MIN_ROWS} are needed for the regime model.")
    return px, vix


def _status_for(end: str) -> DataStatus:
    return DataStatus.LATEST if pd.Timestamp(end) >= pd.Timestamp.today().normalize() - pd.Timedelta(days=7) else DataStatus.HISTORICAL


# ------------------------------------------------------------------------------------------------- Yahoo / FRED
def fetch_yahoo_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted closes. NOTE: yfinance treats `end` as exclusive (the notebook's last row was 2021-12-30 for end=2021-12-31)."""
    import yfinance as yf

    def _bulk():
        px = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True, threads=True)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame(tickers[0])
        px = px.dropna(how="all")
        missing = set(tickers) - set(px.columns)
        if px.empty or missing:
            raise DataError(f"Yahoo returned no data for {sorted(missing) or tickers}")
        return px

    def _single():
        out = {}
        for t in tickers:
            s = yf.download(t, start=start, end=end, progress=False, auto_adjust=True)["Close"]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            if s.dropna().empty:
                raise DataError(f"Yahoo returned no data for {t}")
            out[t] = s
        return pd.DataFrame(out).dropna(how="all")

    try:
        return _retry(_bulk, "Yahoo Finance bulk download")
    except DataError:
        return _retry(_single, "Yahoo Finance per-ticker download")


def fetch_vix_series(start: str, end: str) -> tuple[pd.Series, str]:
    """VIX from Yahoo (^VIX); on failure FRED's VIXCLS (the same CBOE index). Returns (series, source label)."""
    errors = []

    def _yahoo():
        import yfinance as yf
        s = yf.download(VIX_TICKER, start=start, end=end, progress=False, auto_adjust=True)["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s = s.dropna()
        if len(s) < MIN_ROWS:
            raise DataError(f"Yahoo ^VIX returned only {len(s)} rows")
        return s.rename("VIX")

    def _fred():
        key = get_secret("FRED_API_KEY")
        if key:
            r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                             params={"series_id": FRED_VIX_SERIES, "api_key": key, "file_type": "json",
                                     "observation_start": start, "observation_end": end}, timeout=30)
            if r.status_code in (400, 401, 403):
                raise DataError(f"FRED rejected the request (HTTP {r.status_code}); check FRED_API_KEY")
            r.raise_for_status()
            obs = r.json()["observations"]
            s = pd.Series({pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs})
        else:
            r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                             params={"id": FRED_VIX_SERIES, "cosd": start, "coed": end}, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
            s = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        s = s.dropna()
        if len(s) < MIN_ROWS:
            raise DataError(f"FRED {FRED_VIX_SERIES} returned only {len(s)} rows")
        return s.rename("VIX")

    for fn, label in ((_yahoo, "Yahoo Finance ^VIX"), (_fred, f"FRED {FRED_VIX_SERIES}")):
        try:
            return _retry(fn, label, retries=2), label
        except DataError as exc:
            errors.append(str(exc))
    raise DataError("All VIX sources failed: " + " | ".join(errors))


def load_live(pair: str, start: str, end: str, need_vix: bool = True) -> PriceData:
    """Real download. Raises DataError if the three price series cannot be retrieved; VIX failure is non-fatal
    unless `need_vix` (it is only required for the VIX fallback rule)."""
    t1, t2 = PAIR_OPTIONS[pair]
    tickers = (MARKET_TICKER, t1, t2)
    raw = fetch_yahoo_prices(list(tickers), start, end)[list(tickers)]
    errors, vix, vix_src = {}, None, None
    try:
        vix, vix_src = fetch_vix_series(start, end)
    except DataError as exc:
        errors["VIX"] = str(exc)
        if need_vix:
            raise
    q = quality_report(raw, vix)
    px, vix = clean_prices(raw, vix) if vix is not None else (clean_prices(raw, None)[0], None)
    retrieved = _now()
    metas = [{"identifier": t, "name": "adjusted close", "source": "Yahoo Finance (yfinance)", "status": _status_for(end).value,
              "last_obs": str(px.index.max().date()), "retrieved_at": retrieved} for t in tickers]
    if vix is not None:
        metas.append({"identifier": "VIX", "name": "CBOE Volatility Index", "source": vix_src, "status": _status_for(end).value,
                      "last_obs": str(vix.index.max().date()), "retrieved_at": retrieved})
    return PriceData(px, vix, _status_for(end), "Yahoo Finance" + (f" + {vix_src}" if vix_src else ""), pair, tickers, metas, q,
                     errors, retrieved)


# ------------------------------------------------------------------------------------------------- simulated
def _make_synthetic(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Faithful port of `_make_synthetic_dataset` from the submitted notebook (same seed, same draw order)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(ASSIGNMENT_START, ASSIGNMENT_END)
    n = len(dates)
    covid_start = dates.get_indexer([pd.Timestamp("2020-02-19")], method="nearest")[0]
    covid_end = dates.get_indexer([pd.Timestamp("2020-04-07")], method="nearest")[0]
    vol = np.full(n, 0.009)
    vol[covid_start:covid_end] = 0.045
    for center_date, width, level in [("2018-12-15", 15, 0.020), ("2021-09-20", 8, 0.016)]:
        idx = dates.get_indexer([pd.Timestamp(center_date)], method="nearest")[0]
        lo, hi = max(0, idx - width), min(n, idx + width)
        vol[lo:hi] = np.maximum(vol[lo:hi], level)
    drift = np.full(n, 0.0004)
    drift[covid_start:covid_end] = -0.010
    spy_ret = rng.normal(drift, vol)
    spy = 250 * np.exp(np.cumsum(spy_ret))
    vix_raw = 14.5 * (vol / 0.009) ** 1.15
    vix_noise = rng.normal(0, 1.2, n)
    vix = np.clip(vix_raw + vix_noise, 9, 90)
    common_ret = rng.normal(0.0002, 0.010, n)
    common_ret[covid_start:covid_end] += rng.normal(0, 0.020, covid_end - covid_start)
    common = 130 * np.exp(np.cumsum(common_ret))
    true_beta, phi = 1.35, 0.965
    idio = np.zeros(n)
    idio_vol = np.full(n, 0.35)
    idio_vol[covid_start:covid_end] = 0.9
    for t in range(1, n):
        idio[t] = phi * idio[t - 1] + rng.normal(0, idio_vol[t])
    leg1 = common / common[0] * 155.0
    leg2 = np.maximum(true_beta * leg1 + idio + 10.0, 1.0)
    return spy, leg1, leg2, vix, dates


def load_simulated(pair: str, start: str = ASSIGNMENT_START, end: str = ASSIGNMENT_END, seed: int = 42) -> PriceData:
    """The notebook's synthetic validation dataset (SPY-like index, a cointegrated pair by construction, a VIX-like series).
    Prices are labelled with the chosen pair's tickers only so the UI reads naturally; they are NOT market data."""
    t1, t2 = PAIR_OPTIONS[pair]
    spy, leg1, leg2, vix, dates = _make_synthetic(seed)
    px = pd.DataFrame({MARKET_TICKER: spy, t1: leg1, t2: leg2}, index=dates)
    vs = pd.Series(vix, index=dates, name="VIX")
    mask = (px.index >= pd.Timestamp(start)) & (px.index < pd.Timestamp(end))     # end exclusive, like yfinance
    px, vs = px[mask], vs[mask]
    if len(px) < MIN_ROWS:
        raise DataError(f"The simulated dataset covers {ASSIGNMENT_START} to {ASSIGNMENT_END}; choose a window with at least {MIN_ROWS} days.")
    q = quality_report(px, vs)
    px, vs = clean_prices(px, vs)
    metas = [{"identifier": c, "name": "synthetic series", "source": f"Notebook synthetic generator (seed {seed})",
              "status": DataStatus.SIMULATED.value, "last_obs": str(px.index.max().date()), "retrieved_at": _now()}
             for c in px.columns] + [{"identifier": "VIX", "name": "synthetic VIX-like series", "source": "Notebook synthetic generator",
                                      "status": DataStatus.SIMULATED.value, "last_obs": str(vs.index.max().date()), "retrieved_at": _now()}]
    return PriceData(px, vs, DataStatus.SIMULATED, "Simulated (notebook synthetic generator)", pair, (MARKET_TICKER, t1, t2), metas, q,
                     {}, _now())


# ------------------------------------------------------------------------------------------------- upload
def parse_uploaded_csv(raw: bytes, pair: str) -> PriceData:
    """CSV with a date column and columns named exactly SPY, the pair's two tickers, and optionally VIX."""
    t1, t2 = PAIR_OPTIONS[pair]
    need = [MARKET_TICKER, t1, t2]
    if len(raw) > 5_000_000:
        raise DataError("File is larger than 5 MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"Could not read the CSV: {type(exc).__name__}") from exc
    df.columns = [str(c).strip().upper() if str(c).strip().lower() != "date" else "DATE" for c in df.columns]
    if "DATE" not in df.columns:
        raise DataError("The CSV needs a 'Date' column.")
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise DataError(f"Missing column(s) for the {pair} pair: {miss}. Expected Date, {', '.join(need)} and optionally VIX.")
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    if df["DATE"].isna().any():
        raise DataError("Some dates could not be parsed.")
    df = df.set_index("DATE")
    for c in need + (["VIX"] if "VIX" in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    raw_px = df[need]
    vix = df["VIX"] if "VIX" in df.columns else None
    q = quality_report(raw_px, vix)
    px, vix = clean_prices(raw_px, vix) if vix is not None else (clean_prices(raw_px, None)[0], None)
    metas = [{"identifier": c, "name": "uploaded close", "source": "User CSV", "status": DataStatus.UPLOADED.value,
              "last_obs": str(px.index.max().date()), "retrieved_at": _now()} for c in need]
    return PriceData(px, vix, DataStatus.UPLOADED, "User-uploaded CSV", pair, (MARKET_TICKER, t1, t2), metas, q, {}, _now())
