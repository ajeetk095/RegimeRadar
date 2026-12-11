"""Executes the notebook's own function sources on identical data and requires the library to match them exactly."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, bds

from src.analytics.strategy import positions_always_on, positions_regime_filtered, returns_from_positions, summarize
from src.models.bds_test import bds_on_strategy
from src.models.cointegration import engle_granger

NB = Path(__file__).resolve().parents[1] / "notebooks" / "original_research_notebook.ipynb"
WANTED = {"engle_granger_pairs_test", "build_strategy1_positions", "strategy_returns_from_positions", "build_strategy2_positions",
          "backtest_summary", "bds_test_on_strategy_residuals"}


@pytest.fixture(scope="module")
def nbfn():
    ns = {"pd": pd, "np": np, "sm": sm, "adfuller": adfuller, "bds": bds}
    for c in json.load(open(NB))["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in WANTED:
                exec(compile(ast.Module([node], []), "nb", "exec"), ns)
    assert WANTED <= set(ns), WANTED - set(ns)
    return ns


@pytest.fixture(scope="module")
def setup(sim, nbfn):
    t0, t1, t2 = sim.tickers
    px = sim.prices
    nb_eg = nbfn["engle_granger_pairs_test"](px[t1], px[t2], t1, t2)
    lib_eg = engle_granger(px[t1], px[t2], t1, t2)
    return px, t1, t2, nb_eg, lib_eg


def test_engle_granger_matches(setup):
    px, t1, t2, nb_eg, lib = setup
    assert lib["beta"] == pytest.approx(nb_eg["beta"], rel=1e-12)
    assert lib["alpha"] == pytest.approx(nb_eg["alpha"], rel=1e-12)
    assert lib["adf_stat"] == pytest.approx(nb_eg["adf_stat"], rel=1e-12)
    assert lib["adf_pvalue"] == pytest.approx(nb_eg["adf_pvalue"], rel=1e-12)
    pd.testing.assert_series_equal(lib["z_score"], nb_eg["z_score"], check_names=False)


def test_strategy1_and_returns_match(setup, nbfn):
    px, t1, t2, nb_eg, lib = setup
    p_nb = nbfn["build_strategy1_positions"](nb_eg["z_score"], 2.0, 0.0)
    p_lib = positions_always_on(lib["z_score"], 2.0, 0.0)
    assert (p_nb.values == p_lib.values).all()
    r_nb, n_nb, _, c_nb = nbfn["strategy_returns_from_positions"](p_nb, px[t1], px[t2], nb_eg["beta"], nb_eg["spread"], 10.0)
    r_lib = returns_from_positions(p_lib, px[t1], px[t2], lib["beta"], lib["spread"], 10.0)
    np.testing.assert_allclose(r_lib["returns"].values, r_nb.values, atol=1e-15)
    assert r_lib["n_trades"] == n_nb
    np.testing.assert_allclose(r_lib["cost_returns"].values, c_nb.values, atol=1e-15)


def test_strategy2_force_flat_and_summary_match(setup, nbfn, bundle):
    px, t1, t2, nb_eg, lib = setup
    filt = bundle["run"]["filter_on"]
    p_nb = nbfn["build_strategy2_positions"](nb_eg["z_score"], filt, 2.0, 0.0)
    p_lib = positions_regime_filtered(lib["z_score"], filt, 2.0, 0.0, "force_flat")
    assert (p_nb.values == p_lib.values).all()
    r_nb, n_nb, _, _ = nbfn["strategy_returns_from_positions"](p_nb, px[t1], px[t2], nb_eg["beta"], nb_eg["spread"], 10.0)
    s_nb, cum_nb, dd_nb = nbfn["backtest_summary"](r_nb, n_nb, 0.5)
    r_lib = returns_from_positions(p_lib, px[t1], px[t2], lib["beta"], lib["spread"], 10.0)
    s_lib = summarize(r_lib["returns"], r_lib["n_trades"], 0.5)["stats"]
    for k, v in s_nb.items():
        assert s_lib[k] == pytest.approx(v, rel=1e-12), k


def test_bds_matches(setup, nbfn):
    px, t1, t2, nb_eg, lib = setup
    p = nbfn["build_strategy1_positions"](nb_eg["z_score"])
    r, *_ = nbfn["strategy_returns_from_positions"](p, px[t1], px[t2], nb_eg["beta"], nb_eg["spread"], 10.0)
    out_nb = nbfn["bds_test_on_strategy_residuals"](r)
    out_lib = bds_on_strategy(r)
    np.testing.assert_allclose(out_lib["table"]["bds_stat"].values, out_nb["bds_table"]["bds_stat"].values, rtol=1e-10)
    np.testing.assert_allclose(out_lib["table"]["p_value"].values, out_nb["bds_table"]["p_value"].values, rtol=1e-10)
    assert out_lib["ar_coef"] == pytest.approx(out_nb["ar_fit"].params.iloc[1])
