"""Shared pytest fixtures for nesteggsim's test suite."""

from __future__ import annotations

import numpy as np
import pytest

from nesteggsim.simulate import MarketAssumptions, SimulationConfig


@pytest.fixture
def base_config() -> SimulationConfig:
    """A moderate-size, fast-to-run configuration for unit tests."""
    return SimulationConfig(
        initial_balance=1_000_000.0,
        horizon_years=30,
        n_paths=2_000,
        periods_per_year=1,
        seed=1234,
    )


@pytest.fixture
def base_assumptions() -> MarketAssumptions:
    """Roughly historical-like 60/40 assumptions, documented in the README's
    Validation section. Not a guarantee of future returns — see the
    NOT-ADVICE disclaimer.
    """
    return MarketAssumptions(
        equity_mean=0.07,
        equity_volatility=0.15,
        bond_mean=0.03,
        bond_volatility=0.05,
        equity_weight=0.6,
        inflation_mean=0.025,
        inflation_volatility=0.0,
    )


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)
