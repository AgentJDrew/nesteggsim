"""Tests for nesteggsim.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from nesteggsim.metrics import summarize
from nesteggsim.simulate import MarketAssumptions, SimulationConfig, simulate_retirement
from nesteggsim.withdrawal import FixedRealWithdrawal


class TestSummarize:
    def test_success_probability_bounds(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        assert 0.0 <= result.success_probability <= 1.0

    def test_all_paths_survive_with_zero_withdrawal(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        assert result.success_probability == pytest.approx(1.0)
        assert len(result.depletion_years) == 0

    def test_extreme_withdrawal_causes_universal_depletion(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=1.0)  # withdraw the whole balance, period 1
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        assert result.success_probability == pytest.approx(0.0)
        assert len(result.depletion_years) == base_config.n_paths

    def test_terminal_percentiles_are_ordered(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.05)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output, percentiles=(10, 50, 90))
        assert result.terminal_percentiles[10] <= result.terminal_percentiles[50]
        assert result.terminal_percentiles[50] <= result.terminal_percentiles[90]

    def test_depletion_year_within_horizon(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.06)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        if len(result.depletion_years) > 0:
            assert np.all(result.depletion_years >= 0)
            assert np.all(result.depletion_years <= base_config.horizon_years)

    def test_terminal_balances_length_matches_n_paths(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        assert len(result.terminal_balances) == base_config.n_paths

    def test_custom_percentiles(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output, percentiles=(5, 25, 75, 95))
        assert set(result.terminal_percentiles.keys()) == {5, 25, 75, 95}

    def test_summary_line_is_a_readable_string(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        line = result.summary_line()
        assert isinstance(line, str)
        assert "success=" in line
        assert "%" in line

    def test_monthly_periods_convert_depletion_to_years(self):
        config = SimulationConfig(
            initial_balance=100_000.0, horizon_years=5, n_paths=1,
            periods_per_year=12, seed=0,
        )
        # Zero returns on both sleeves make the post-return balance exactly
        # equal the pre-return balance, so a 100% withdrawal rate fully
        # depletes the account in exactly one period with no cushion from
        # a positive return -- isolating the period-to-year conversion this
        # test is actually about.
        assumptions = MarketAssumptions(
            equity_mean=0.0, equity_volatility=0.0,
            bond_mean=0.0, bond_volatility=0.0,
            inflation_mean=0.0, inflation_volatility=0.0,
        )
        strategy = FixedRealWithdrawal(initial_rate=1.0)  # deplete after 1 period
        output = simulate_retirement(config, assumptions, strategy)
        result = summarize(output)
        # Depleted after month 1 (period index 1, since balances[:,0] is the
        # pre-simulation starting balance) => 1/12 of a year.
        assert len(result.depletion_years) == 1
        assert result.depletion_years[0] == pytest.approx(1 / 12)

    def test_assumptions_and_config_are_carried_through(self, base_config, base_assumptions):
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        output = simulate_retirement(base_config, base_assumptions, strategy)
        result = summarize(output)
        assert result.assumptions is base_assumptions
        assert result.config is base_config
