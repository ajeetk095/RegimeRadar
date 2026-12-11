"""
Central configuration for the RegimeRadar (MScFE 692, GWP2).

Everything the research code treats as a setting lives here, so the notebook-faithful defaults are documented in one
place and the UI, tests and docs reference the same values. Secrets are NEVER stored here; they are read at runtime
from environment variables or Streamlit secrets through `get_secret`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("REGIMERADAR_CACHE_DIR", PROJECT_ROOT / "data" / "cache"))

APP_NAME = "RegimeRadar"
APP_TAGLINE = "Does strategic inactivity in high-volatility regimes improve a classic pairs trade?"
APP_SHORT = "RegimeRadar"

# --------------------------------------------------------------------------------------------------------------
# Assignment universe (MScFE 692 GWP2): SPY for the regime, ONE pair, fixed window.
# --------------------------------------------------------------------------------------------------------------
PAIR_OPTIONS: dict[str, tuple[str, str]] = {
    "gold": ("GLD", "GDX"),     # SPDR Gold Trust vs VanEck Gold Miners ETF   (the pair the submitted report analysed)
    "energy": ("XLE", "XOP"),   # Energy Select Sector vs SPDR S&P Oil & Gas E&P
    "tech": ("XLK", "IYW"),     # Technology Select Sector vs iShares U.S. Technology
}
PAIR_LABELS = {"gold": "Gold pair: GLD vs GDX", "energy": "Energy pair: XLE vs XOP", "tech": "Tech pair: XLK vs IYW"}
MARKET_TICKER = "SPY"
VIX_TICKER = "^VIX"
FRED_VIX_SERIES = "VIXCLS"

ASSIGNMENT_START = "2017-01-01"
ASSIGNMENT_END = "2021-12-31"
COVID_WINDOW = ("2020-02-15", "2020-05-15")      # post-mortem window used by the submitted notebook

MODE_LIVE = "Live data (Yahoo Finance, FRED fallback for VIX)"
MODE_SIM = "Simulated data (the notebook's labelled synthetic fallback)"
MODE_UPLOAD = "My own CSV (uploaded prices)"
MODES = (MODE_LIVE, MODE_SIM, MODE_UPLOAD)

DISCLAIMER = (
    "Research and educational tool built for the MScFE 692 Capstone Review (WorldQuant University). Back-tests are "
    "in-sample, single-pair and single-episode; they are not investment advice, not a forecast of live trading "
    "performance, and not independently audited."
)


@dataclass(frozen=True)
class StrategySettings:
    """Every user-adjustable choice. Defaults reproduce the submitted notebook (`faithful`)."""
    pair: str = "gold"
    entry_z: float = 2.0
    exit_z: float = 0.0
    cost_bps: float = 10.0
    active_threshold: float = 0.60       # Strategy 2 is on while P(Low-Vol) > this
    regime_source: str = "ms_ar"         # "ms_ar" | "vix"
    vix_threshold: float = 20.0          # fallback rule: active while VIX < this
    prob_type: str = "smoothed"          # "smoothed" (notebook, look-ahead) | "filtered" (real-time)
    z_mode: str = "full_sample"          # "full_sample" (notebook, look-ahead) | "rolling"
    z_window: int = 60                   # used when z_mode == "rolling"
    exit_mode: str = "force_flat"        # "force_flat" (notebook) | "let_run"
    rf: float = 0.0

    @property
    def is_faithful(self) -> bool:
        return self == StrategySettings(pair=self.pair)


DEFAULT_SETTINGS = StrategySettings()

# name -> (label, min, max, step, help). Used by the sidebar AND to validate overrides.
SETTING_SPECS = {
    "entry_z": ("Entry |z| threshold", 1.0, 3.5, 0.1, "Enter long below -entry, short above +entry (assignment: 2.0)."),
    "exit_z": ("Exit z level", -0.5, 0.5, 0.1, "Exit when z crosses back through this level (assignment: 0.0)."),
    "cost_bps": ("Transaction cost (bps per trade)", 0.0, 50.0, 1.0, "Charged on notional at every position change (assignment: 10)."),
    "active_threshold": ("Strategy 2 active when P(Low-Vol) >", 0.50, 0.95, 0.05, "Assignment example: 60%."),
    "vix_threshold": ("VIX fallback threshold", 10.0, 40.0, 1.0, "Used only when the regime source is the VIX rule (assignment: 20)."),
    "z_window": ("Rolling z-score window (days)", 20, 252, 1, "Used only when the z-score mode is rolling."),
}
CHOICES = {
    "regime_source": {"ms_ar": "Markov-switching AR (assignment method)", "vix": "VIX threshold (assignment fallback)"},
    "prob_type": {"smoothed": "Smoothed probability (notebook; uses future data)", "filtered": "Filtered probability (real-time, no look-ahead)"},
    "z_mode": {"full_sample": "Full-sample z-score (notebook; uses future data)", "rolling": "Rolling z-score (no look-ahead)"},
    "exit_mode": {"force_flat": "Close open trades when the filter turns off (notebook)", "let_run": "Let open trades run to the normal exit"},
}


def validate_settings(s: StrategySettings) -> StrategySettings:
    """Raise ValueError for anything outside the documented bounds, so a hand-edited value can never reach the models."""
    if s.pair not in PAIR_OPTIONS:
        raise ValueError(f"Unknown pair '{s.pair}'. Choose one of {list(PAIR_OPTIONS)}.")
    for name, (_, lo, hi, _, _) in SETTING_SPECS.items():
        v = getattr(s, name)
        if not lo <= v <= hi:
            raise ValueError(f"{name}={v} is outside the allowed range [{lo}, {hi}].")
    for name, allowed in CHOICES.items():
        if getattr(s, name) not in allowed:
            raise ValueError(f"{name}='{getattr(s, name)}' is not one of {list(allowed)}.")
    if s.entry_z <= abs(s.exit_z):
        raise ValueError("Entry threshold must be larger than the exit level.")
    return s


# Reference results printed by the submitted notebook (GWP2_Report_Group_code.ipynb, real Yahoo Finance data, run on
# 2026-08-17). They are NOT computed here and are only used to compare a live run against the submission.
NOTEBOOK_REFERENCE = {
    "pair": "gold", "window": (ASSIGNMENT_START, ASSIGNMENT_END), "observations": 1258,
    "hedge_ratio": 3.6380, "intercept": 48.9485, "adf_stat": -3.6085, "adf_pvalue": 0.0056, "adf_lags": 2, "adf_nobs": 1255,
    "msar": {"low_vol_annualised": 0.08508, "high_vol_annualised": 0.32346, "p_low_low": 0.9768, "p_high_low": 0.0636,
             "const_low": 0.00136, "const_high": -0.00115, "ar_low": -0.04734, "ar_high": -0.26130},
    "bds_share_rejecting": 1.0, "ar1_coef": -0.2084,
    "pct_time_active": 0.712,
    "strategy1": {"cumulative_return": 0.1826, "sharpe": 0.500, "max_drawdown": -0.0731, "trades": 7},
    "strategy2": {"cumulative_return": 0.1069, "sharpe": 0.601, "max_drawdown": -0.0344, "trades": 9},
    "covid": {"inactive_share": 0.95, "s1_return": 0.0704, "s2_return": 0.0},
}


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from env vars first, then Streamlit secrets. Never logs values."""
    for n in (name, *SECRET_ALIASES.get(name, ())):
        val = os.environ.get(n)
        if val and val.strip():
            return val.strip().strip('"').strip("'")
    try:
        import streamlit as st  # local import: modules must work without Streamlit

        flat = _flatten_secrets(st.secrets)
        # File-only aliases (generic names such as user/password/host). They are never looked up in the
        # environment, where e.g. USER or HOST mean something else.
        for n in (name, *SECRET_ALIASES.get(name, ())):
            v = flat.get(n.lower())
            if v is not None and str(v).strip():
                return str(v).strip()
        # Generic names (user/password/host/...) are only trusted inside a mail-like [section], so an unrelated
        # [database] password can never be mistaken for the SMTP password.
        for sect in MAIL_SECTIONS:
            table = _section(st.secrets, sect)
            for n in SECRET_FILE_ALIASES.get(name, ()):
                v = table.get(n.lower()) if table else None
                if v is not None and str(v).strip():
                    return str(v).strip()
    except Exception:
        pass
    return default


# Alternative names people commonly use. First match wins; the canonical name is always tried first.
SECRET_ALIASES = {
    "SMTP_USER": ("EMAIL_USER", "EMAIL_ADDRESS", "GMAIL_USER", "EMAIL", "SENDER_EMAIL"),
    "SMTP_PASSWORD": ("EMAIL_PASSWORD", "EMAIL_PASS", "SMTP_PASS", "GMAIL_APP_PASSWORD", "APP_PASSWORD"),
    "SMTP_HOST": ("EMAIL_HOST", "MAIL_SERVER"),
    "SMTP_PORT": ("EMAIL_PORT", "MAIL_PORT"),
    "CONTACT_RECIPIENT": ("RECIPIENT_EMAIL", "CONTACT_EMAIL", "TO_EMAIL", "RECEIVER_EMAIL"),
    "LLM_API_KEY": ("OPENROUTER_API_KEY", "OPENROUTER_KEY"),
}


SECRET_FILE_ALIASES = {
    "SMTP_USER": ("user", "username"),
    "SMTP_PASSWORD": ("password", "pass"),
    "SMTP_HOST": ("host", "smtp_server", "server"),
    "SMTP_PORT": ("port",),
    "CONTACT_RECIPIENT": ("to_address", "to", "recipient"),
}


MAIL_SECTIONS = ("smtp", "email", "mail", "contact")


def _section(secrets, wanted: str) -> dict:
    try:
        for k, v in secrets.items():
            if str(k).lower() == wanted and hasattr(v, "items"):
                return {str(kk).lower(): vv for kk, vv in v.items()}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _flatten_secrets(secrets, _depth: int = 0) -> dict:
    """Lower-cased name -> value, including keys that ended up inside a [section] table
    (a very common secrets.toml mistake: anything written after a [header] becomes nested)."""
    out: dict = {}
    try:
        items = list(secrets.items())
    except Exception:
        return out
    for k, v in items:
        if hasattr(v, "items") and _depth < 3:
            for kk, vv in _flatten_secrets(v, _depth + 1).items():
                out.setdefault(kk, vv)
        else:
            out[str(k).lower()] = v
    return out


# Public developer profile — edit these values to change the footer and the Developer page. Not secrets.
DEVELOPER = {
    "name": "Ajeet Kumar",
    "linkedin": "https://www.linkedin.com/in/ajeek095/",
    "email": "ajeetk095@gmail.com",
    "github": "https://github.com/ajeetk095",
    "repo": "https://github.com/ajeetk095/RegimeRadar",
}
TEAM = [
    ("Ajeet Kumar", "Student A: The Strategy Critic (BDS test)"),
    ("Peekarn Choochaow", "Student B: The Arbitrageur (cointegration and hedge ratio)"),
    ("Catherine Wanjiru Kibutiri", "Student C: The Regime Detective (Markov-switching model)"),
]
