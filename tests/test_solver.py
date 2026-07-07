"""Tests for nesteggsim.solver."""

from __future__ import annotations

import pytest

from nesteggsim.errors import ConfigurationError, SolverError
from nesteggsim.simulate import MarketAssumptions, SimulationConfig
from nesteggsim.solver import find_safe_withdrawal_rate
from nesteggsim.withdrawal import GuardrailsWithdrawal


class TestFindSafeWithdrawalRate:
    def test_converges_within_tolerance_of_target(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=3_000, seed=123
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.15, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.025,
        )
        result = find_safe_withdrawal_rate(
            config, assumptions, target_success_probability=0.90, tolerance=0.01
        )
        assert abs(result.achieved_success_probability - 0.90) <= 0.01 + 1e-9
        assert 0.0 < result.rate < 0.20

    def test_higher_target_yields_lower_safe_rate(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=2_000, seed=321
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.15, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.025,
        )
        result_90 = find_safe_withdrawal_rate(
            config, assumptions, target_success_probability=0.90, tolerance=0.01
        )
        result_99 = find_safe_withdrawal_rate(
            config, assumptions, target_success_probability=0.99, tolerance=0.01
        )
        assert result_99.rate <= result_90.rate

    def test_custom_strategy_factory_is_used(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=25, n_paths=2_000, seed=99
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.15, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.025,
        )
        result = find_safe_withdrawal_rate(
            config,
            assumptions,
            target_success_probability=0.90,
            strategy_factory=lambda rate: GuardrailsWithdrawal(initial_rate=rate),
            tolerance=0.01,
        )
        assert isinstance(result.rate, float)
        assert abs(result.achieved_success_probability - 0.90) <= 0.01 + 1e-9

    def test_rejects_target_outside_open_unit_interval(self):
        config = SimulationConfig(initial_balance=1_000_000.0, horizon_years=30, n_paths=100)
        assumptions = MarketAssumptions()
        for bad_target in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ConfigurationError, match="target_success_probability"):
                find_safe_withdrawal_rate(
                    config, assumptions, target_success_probability=bad_target
                )

    def test_rejects_inverted_bracket(self):
        config = SimulationConfig(initial_balance=1_000_000.0, horizon_years=30, n_paths=100)
        assumptions = MarketAssumptions()
        with pytest.raises(ConfigurationError, match="rate_low"):
            find_safe_withdrawal_rate(config, assumptions, rate_low=0.15, rate_high=0.05)

    def test_rejects_non_positive_tolerance(self):
        config = SimulationConfig(initial_balance=1_000_000.0, horizon_years=30, n_paths=100)
        assumptions = MarketAssumptions()
        with pytest.raises(ConfigurationError, match="tolerance"):
            find_safe_withdrawal_rate(config, assumptions, tolerance=0.0)

    def test_rejects_non_positive_max_iterations(self):
        config = SimulationConfig(initial_balance=1_000_000.0, horizon_years=30, n_paths=100)
        assumptions = MarketAssumptions()
        with pytest.raises(ConfigurationError, match="max_iterations"):
            find_safe_withdrawal_rate(config, assumptions, max_iterations=0)

    def test_raises_solver_error_when_high_rate_still_meets_target(self):
        # An unreasonably narrow bracket where even rate_high still clears
        # the target should be reported as a bracket problem, not silently
        # returned as "safe."
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=10, n_paths=500, seed=5
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.0, bond_mean=0.07, bond_volatility=0.0,
            equity_weight=0.6, inflation_mean=0.0,
        )
        with pytest.raises(SolverError, match="rate_high"):
            find_safe_withdrawal_rate(
                config,
                assumptions,
                target_success_probability=0.5,
                rate_low=0.001,
                rate_high=0.01,
            )

    def test_raises_solver_error_when_low_rate_already_fails_target(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=500, seed=6
        )
        # Harsh assumptions such that even a very low rate can't hit an
        # unreasonably high target with this small a bracket floor.
        assumptions = MarketAssumptions(
            equity_mean=-0.10, equity_volatility=0.05, bond_mean=-0.10, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.05,
        )
        with pytest.raises(SolverError, match="rate_low"):
            find_safe_withdrawal_rate(
                config,
                assumptions,
                target_success_probability=0.999999,
                rate_low=0.19,
                rate_high=0.20,
            )
