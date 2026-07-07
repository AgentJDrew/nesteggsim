"""Tests for nesteggsim.simulate."""

from __future__ import annotations

import numpy as np
import pytest

from nesteggsim.errors import ConfigurationError
from nesteggsim.metrics import summarize
from nesteggsim.simulate import MarketAssumptions, SimulationConfig, simulate_retirement
from nesteggsim.withdrawal import FixedPercentageWithdrawal, FixedRealWithdrawal


class TestSimulationConfigValidation:
    def test_rejects_negative_initial_balance(self):
        with pytest.raises(ConfigurationError, match="initial_balance"):
            SimulationConfig(initial_balance=-1.0, horizon_years=30)

    def test_accepts_zero_initial_balance(self):
        # Zero is a valid (if degenerate) starting balance, not an error.
        config = SimulationConfig(initial_balance=0.0, horizon_years=30)
        assert config.initial_balance == 0.0

    @pytest.mark.parametrize("horizon", [0, -5])
    def test_rejects_non_positive_horizon(self, horizon):
        with pytest.raises(ConfigurationError, match="horizon_years"):
            SimulationConfig(initial_balance=1_000_000.0, horizon_years=horizon)

    @pytest.mark.parametrize("n_paths", [0, -10])
    def test_rejects_non_positive_n_paths(self, n_paths):
        with pytest.raises(ConfigurationError, match="n_paths"):
            SimulationConfig(initial_balance=1_000_000.0, horizon_years=30, n_paths=n_paths)

    @pytest.mark.parametrize("periods_per_year", [0, -1])
    def test_rejects_non_positive_periods_per_year(self, periods_per_year):
        with pytest.raises(ConfigurationError, match="periods_per_year"):
            SimulationConfig(
                initial_balance=1_000_000.0, horizon_years=30, periods_per_year=periods_per_year
            )

    def test_n_periods_property(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, periods_per_year=12
        )
        assert config.n_periods == 360


class TestMarketAssumptionsValidation:
    def test_rejects_negative_equity_volatility(self):
        with pytest.raises(ConfigurationError, match="equity_volatility"):
            MarketAssumptions(equity_volatility=-0.1)

    def test_rejects_negative_bond_volatility(self):
        with pytest.raises(ConfigurationError, match="bond_volatility"):
            MarketAssumptions(bond_volatility=-0.1)

    @pytest.mark.parametrize("weight", [-0.1, 1.1])
    def test_rejects_out_of_range_equity_weight(self, weight):
        with pytest.raises(ConfigurationError, match="equity_weight"):
            MarketAssumptions(equity_weight=weight)

    def test_rejects_partial_glide_path_spec(self):
        with pytest.raises(ConfigurationError, match="together"):
            MarketAssumptions(start_equity_weight=0.8, end_equity_weight=None)

    def test_accepts_full_glide_path_spec(self):
        assumptions = MarketAssumptions(start_equity_weight=0.8, end_equity_weight=0.3)
        assert assumptions.uses_glide_path()

    @pytest.mark.parametrize(
        "start,end", [(-0.1, 0.3), (0.8, 1.5), (1.5, 0.3), (0.8, -0.1)]
    )
    def test_rejects_out_of_range_glide_path_weights(self, start, end):
        with pytest.raises(ConfigurationError, match="equity_weight"):
            MarketAssumptions(start_equity_weight=start, end_equity_weight=end)

    def test_rejects_negative_inflation_volatility(self):
        with pytest.raises(ConfigurationError, match="inflation_volatility"):
            MarketAssumptions(inflation_volatility=-0.01)

    def test_rejects_inflation_mean_at_or_below_negative_one(self):
        with pytest.raises(ConfigurationError, match="inflation_mean"):
            MarketAssumptions(inflation_mean=-1.0)


class TestDeterminism:
    def test_identical_seed_gives_identical_results(self, base_assumptions):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=500, seed=999
        )
        strategy = FixedRealWithdrawal(initial_rate=0.04)

        output_a = simulate_retirement(config, base_assumptions, strategy)
        output_b = simulate_retirement(config, base_assumptions, strategy)

        np.testing.assert_array_equal(output_a.balances, output_b.balances)
        np.testing.assert_array_equal(output_a.withdrawals, output_b.withdrawals)
        np.testing.assert_array_equal(output_a.portfolio_returns, output_b.portfolio_returns)

    def test_different_seeds_give_different_results(self, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        config_a = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=500, seed=1
        )
        config_b = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=500, seed=2
        )
        output_a = simulate_retirement(config_a, base_assumptions, strategy)
        output_b = simulate_retirement(config_b, base_assumptions, strategy)
        assert not np.array_equal(output_a.balances, output_b.balances)

    def test_none_seed_is_nondeterministic(self, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=20, n_paths=200, seed=None
        )
        output_a = simulate_retirement(config, base_assumptions, strategy)
        output_b = simulate_retirement(config, base_assumptions, strategy)
        # Astronomically unlikely to collide across 200x20 random draws.
        assert not np.array_equal(output_a.balances, output_b.balances)


class TestZeroWithdrawalCompounds:
    def test_zero_withdrawal_matches_pure_compounding(self):
        """A withdrawal rate of exactly zero should leave the balance
        trajectory identical to simply compounding the same return path,
        proving the engine applies no hidden costs/fees/withdrawals.
        """
        config = SimulationConfig(
            initial_balance=100_000.0, horizon_years=10, n_paths=50, seed=17
        )
        assumptions = MarketAssumptions(
            equity_mean=0.06, equity_volatility=0.12, bond_mean=0.02, bond_volatility=0.04,
            equity_weight=0.5, inflation_mean=0.02,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        output = simulate_retirement(config, assumptions, strategy)

        expected = np.empty_like(output.balances)
        expected[:, 0] = config.initial_balance
        for t in range(config.n_periods):
            expected[:, t + 1] = expected[:, t] * (1.0 + output.portfolio_returns[:, t])

        np.testing.assert_allclose(output.balances, expected, rtol=1e-10)
        np.testing.assert_array_equal(output.withdrawals, np.zeros_like(output.withdrawals))


class TestFixedPercentageNeverFullyDepletes:
    def test_balance_never_hits_exactly_zero(self):
        """Fixed-percentage-of-balance withdrawals can shrink the balance
        arbitrarily close to zero but a withdrawal of `rate * balance` from
        a positive balance can never drive it to exactly zero (it would
        require rate >= 1.0, which validation forbids). This holds even
        under harsh return assumptions, across many paths and a long
        horizon.
        """
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=50, n_paths=1_000, seed=55
        )
        assumptions = MarketAssumptions(
            equity_mean=-0.05, equity_volatility=0.30, bond_mean=-0.02, bond_volatility=0.10,
            equity_weight=0.7, inflation_mean=0.03,
        )
        strategy = FixedPercentageWithdrawal(rate=0.5)
        output = simulate_retirement(config, assumptions, strategy)

        assert np.all(output.balances > 0.0)

    def test_success_probability_is_always_one(self, base_config, base_assumptions):
        strategy = FixedPercentageWithdrawal(rate=0.08)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        assert result.success_probability == pytest.approx(1.0)
        assert len(result.depletion_years) == 0


class TestPrecomputedReturnsPath:
    def test_shape_mismatch_rejected(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        bad_returns = np.zeros((base_config.n_paths, base_config.n_periods + 1))
        with pytest.raises(ConfigurationError, match="shape"):
            simulate_retirement(
                base_config, base_assumptions, strategy, portfolio_returns=bad_returns
            )

    def test_precomputed_returns_are_used_exactly(self):
        config = SimulationConfig(initial_balance=100_000.0, horizon_years=3, n_paths=1, seed=0)
        assumptions = MarketAssumptions(inflation_mean=0.0, inflation_volatility=0.0)
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        fixed_returns = np.array([[0.10, -0.10, 0.10]])
        output = simulate_retirement(
            config, assumptions, strategy, portfolio_returns=fixed_returns
        )
        expected_balance = 100_000.0 * 1.10 * 0.90 * 1.10
        assert output.balances[0, -1] == pytest.approx(expected_balance)


class TestStochasticInflation:
    def test_stochastic_inflation_produces_varying_withdrawals(self):
        """With inflation_volatility > 0, a fixed-real strategy's per-path
        withdrawal amounts should vary across paths (each path draws its
        own inflation shocks), unlike the constant-inflation case where
        every path inflates identically.
        """
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=10, n_paths=500, seed=321
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.15, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.03, inflation_volatility=0.015,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output = simulate_retirement(config, assumptions, strategy)

        # Final-period withdrawals should differ across paths purely due to
        # divergent cumulative inflation paths (the strategy's real intent
        # is constant, but nominal amounts diverge).
        final_withdrawals = output.withdrawals[:, -1]
        assert np.std(final_withdrawals) > 0.0

    def test_stochastic_inflation_is_deterministic_with_seed(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=10, n_paths=200, seed=55
        )
        assumptions = MarketAssumptions(
            inflation_mean=0.03, inflation_volatility=0.02,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output_a = simulate_retirement(config, assumptions, strategy)
        output_b = simulate_retirement(config, assumptions, strategy)
        np.testing.assert_array_equal(output_a.withdrawals, output_b.withdrawals)


class TestGlidePathIntegration:
    def test_glide_path_changes_effective_allocation_over_time(self):
        # With equity_mean far above bond_mean and zero volatility, the
        # portfolio return in period t should exactly match the glide
        # path's equity weight at that period (verifying blend_returns is
        # actually wired to the glide path inside the engine).
        config = SimulationConfig(initial_balance=100_000.0, horizon_years=4, n_paths=1, seed=0)
        assumptions = MarketAssumptions(
            equity_mean=0.10, equity_volatility=0.0,
            bond_mean=0.02, bond_volatility=0.0,
            start_equity_weight=1.0, end_equity_weight=0.0,
            inflation_mean=0.0,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        output = simulate_retirement(config, assumptions, strategy)

        # Glide path over 4 periods: [1.0, 0.667, 0.333, 0.0]
        expected_weights = np.linspace(1.0, 0.0, 4)
        expected_returns = expected_weights * 0.10 + (1 - expected_weights) * 0.02
        np.testing.assert_allclose(output.portfolio_returns[0], expected_returns)
