"""Smoke tests for the optional Streamlit + Plotly dashboard.

These tests do NOT require Streamlit's runtime -- they exercise
``app/figures.py`` (the pure Plotly-figure builders) against real nesteggsim
results, confirming every figure the dashboard renders can be constructed
without raising. The ``app/dashboard.py`` import test is skipped if streamlit
is not installed, so the core dev environment (which does not depend on
streamlit) still runs the figure tests.

Run just these with:  pytest tests/test_dashboard.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# plotly is a dev dependency (see pyproject [dev]); skip this whole module if
# it is somehow absent rather than erroring the suite.
plotly = pytest.importorskip("plotly")
import plotly.graph_objects as go  # noqa: E402

# Make app/ importable (it is not an installed package).
APP_DIR = Path(__file__).resolve().parent.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import figures  # noqa: E402  (from app/, added to sys.path above)
from nesteggsim import (  # noqa: E402
    FixedNominalWithdrawal,
    FixedRealWithdrawal,
    MarketAssumptions,
    SimulationConfig,
    reverse_sequence_comparison,
    simulate_retirement,
    summarize,
)


@pytest.fixture(scope="module")
def sim_output():
    config = SimulationConfig(
        initial_balance=1_000_000.0, horizon_years=30, n_paths=1_000, seed=42
    )
    assumptions = MarketAssumptions(
        equity_mean=0.10, equity_volatility=0.18, bond_mean=0.05, bond_volatility=0.06,
        equity_weight=0.6, inflation_mean=0.03,
    )
    return simulate_retirement(config, assumptions, FixedRealWithdrawal(initial_rate=0.04))


@pytest.fixture(scope="module")
def sim_result(sim_output):
    return summarize(sim_output)


@pytest.fixture(scope="module")
def comparison():
    returns = np.array([-0.35, 0.18, 0.14, 0.11, 0.09])
    return reverse_sequence_comparison(
        1_000_000.0, returns, FixedNominalWithdrawal(initial_rate=0.06)
    )


class TestFiguresBuild:
    def test_wealth_fan_chart_builds(self, sim_output):
        fig = figures.wealth_fan_chart(sim_output)
        assert isinstance(fig, go.Figure)
        # median + 4 band/baseline traces = 5.
        assert len(fig.data) == 5
        assert fig.layout.paper_bgcolor == "rgba(0, 0, 0, 0)"
        assert fig.layout.plot_bgcolor == "rgba(0, 0, 0, 0)"

    def test_wealth_fan_chart_with_spaghetti_builds(self, sim_output):
        fig = figures.wealth_fan_chart(sim_output, max_spaghetti=25)
        assert isinstance(fig, go.Figure)
        # 25 faint paths + 5 band/median traces.
        assert len(fig.data) == 30

    def test_success_gauge_builds(self, sim_result):
        fig = figures.success_gauge(sim_result)
        assert isinstance(fig, go.Figure)
        assert fig.data[0].value == pytest.approx(sim_result.success_probability * 100.0)

    def test_terminal_histogram_builds(self, sim_result):
        fig = figures.terminal_histogram(sim_result)
        assert isinstance(fig, go.Figure)
        assert fig.data[0].type == "histogram"

    def test_sequence_comparison_chart_builds(self, comparison):
        fig = figures.sequence_comparison_chart(comparison)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2  # forward + reversed trajectory
        # Trajectories have n_periods + 1 points.
        assert len(fig.data[0].y) == len(comparison.forward_balance_path)

    def test_all_figures_render_to_json(self, sim_output, sim_result, comparison):
        """Every figure must serialize to JSON (what Streamlit does under the
        hood) without raising -- the real end-to-end 'does it render' check.
        """
        figs = [
            figures.wealth_fan_chart(sim_output),
            figures.success_gauge(sim_result),
            figures.terminal_histogram(sim_result),
            figures.sequence_comparison_chart(comparison),
        ]
        for fig in figs:
            payload = fig.to_json()
            assert isinstance(payload, str)
            assert len(payload) > 0


class TestSequenceBalancePaths:
    def test_comparison_exposes_full_balance_paths(self, comparison):
        # n_periods = 5 -> path length 6 (includes the starting balance).
        assert len(comparison.forward_balance_path) == 6
        assert len(comparison.reversed_balance_path) == 6
        # Path index 0 is the starting balance; last equals terminal.
        assert comparison.forward_balance_path[0] == pytest.approx(1_000_000.0)
        assert comparison.forward_balance_path[-1] == pytest.approx(
            comparison.forward_terminal_balance
        )


class TestDashboardModuleImports:
    def test_dashboard_helpers_importable_without_streamlit_runtime(self):
        """If streamlit is installed, import app/dashboard.py and exercise its
        pure helper functions (build_strategy, make_assumptions). Skipped when
        streamlit is not present so the core dev env still passes.
        """
        if importlib.util.find_spec("streamlit") is None:
            pytest.skip("streamlit not installed (optional [app] extra)")

        import dashboard  # from app/, added to sys.path above

        strat = dashboard.build_strategy("Fixed real (4% rule)", 0.04)
        assert isinstance(strat, FixedRealWithdrawal)

        inp = {
            "equity_mean": 0.10, "equity_vol": 0.18, "bond_mean": 0.05, "bond_vol": 0.06,
            "equity_weight": 0.6, "start_equity": None, "end_equity": None,
            "inflation_mean": 0.03,
        }
        assumptions = dashboard.make_assumptions(inp)
        assert isinstance(assumptions, MarketAssumptions)
        assert assumptions.equity_mean == pytest.approx(0.10)
