import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _no_secrets(monkeypatch):
    """Tests never use real credentials or the network-backed LLM/mail paths."""
    for k in ["FRED_API_KEY", "LLM_API_KEY", "OPENROUTER_API_KEY", "SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD",
              "CONTACT_RECIPIENT", "FORMSPREE_ENDPOINT"]:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(scope="session")
def sim():
    from src.data.providers import load_simulated
    return load_simulated("gold")


@pytest.fixture(scope="session")
def bundle():
    from src.services import model_service as ms
    from src.utils.config import DEFAULT_SETTINGS, MODE_SIM
    return ms.run_pipeline(MODE_SIM, "2017-01-01", "2021-12-31", DEFAULT_SETTINGS)
