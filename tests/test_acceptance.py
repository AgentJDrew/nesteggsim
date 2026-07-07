"""End-to-end acceptance tests.

Each test class in this file corresponds directly to one lettered
acceptance criterion from the project spec, named in the class docstring,
so a reviewer can map "criterion (c)" to "TestClassicFourPercentBallpark"
without cross-referencing anything else.
"""

from __future__ import annotations

import numpy as np
import pytest

from nesteggsim.metrics import summarize
from nesteggsim.sequence_risk import reverse_sequence_comparison
from nesteggsim.simulate import MarketAssumptions, SimulationConfig, simulate_retirement
from nesteggsim.solver import find_safe_withdrawal_rate
from nesteggsim.withdrawal import (
    FixedNominalWithdrawal,
    FixedPercentageWithdrawal,
    FixedRealWithdrawal,
)


class TestCriterionADeterminismWithFixedSeed:
    """(a) determinism with a fixed seed."""

    def test_full_pipeline_is_bit_for_bit_reproducible(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=1_000, seed=2026
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.16, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.03,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.04)

        result_a = summarize(simulate_retirement(config, assumptions, strategy))
        result_b = summarize(simulate_retirement(config, assumptions, strategy))

        assert result_a.success_probability == result_b.success_probability
        np.testing.assert_array_equal(result_a.terminal_balances, result_b.terminal_balances)
        np.testing.assert_array_equal(result_a.depletion_years, result_b.depletion_years)


class TestCriterionBMonotonicity:
    """(b) monotonicity: higher withdrawal rate -> lower (or equal) success
    probability, holding the return draws fixed via a shared seed.
    """

    def test_success_probability_is_non_increasing_in_withdrawal_rate(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=3_000, seed=4242
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.15, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.025,
        )
        rates = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
        success_probs = []
        for rate in rates:
            strategy = FixedRealWithdrawal(initial_rate=rate)
            result = summarize(simulate_retirement(config, assumptions, strategy))
            success_probs.append(result.success_probability)

        # strict=False is correct here: success_probs[1:] is deliberately
        # one element shorter (this zips each value with its successor).
        for earlier, later in zip(success_probs, success_probs[1:], strict=False):
            assert later <= earlier + 1e-9, (
                f"success probability increased when withdrawal rate rose: {success_probs}"
            )
        # Sanity check the range isn't degenerate (all-1.0 or all-0.0 would
        # trivially satisfy monotonicity without proving anything).
        assert success_probs[0] > success_probs[-1]


class TestCriterionCClassicFourPercentBallpark:
    """(c) the classic 4%/30yr rule on historical-like assumptions lands in
    a sane ballpark.

    ASSUMPTION DOCUMENTED HERE (see also README "Validation" section):
    equity 10% mean / 18% vol, bonds 5% mean / 6% vol, 60/40 static
    allocation, 3% constant inflation, annual steps, 10,000 paths. These
    means track the long-run historical US arithmetic averages reported by
    Ibbotson/SBBI-style series, which is the same data underlying Bengen
    (1994) and the Trinity Study. Under those means this package's i.i.d.
    lognormal engine reproduces the classic result: the 4% rule clears a
    high success probability over 30 years, consistent with (though not
    bound to reproduce exactly) the historical Trinity Study's ~95-96%.

    IMPORTANT CALIBRATION NOTE — this is a *documented finding*, not a
    caveat to skim: swapping in more modest forward-looking means (e.g.
    equity 7%/bonds 3%, closer to some current capital-market-assumption
    estimates) drops the same 4%/30yr success probability to roughly
    65-70% in this engine, and the ~90%-success safe rate falls to roughly
    3.0-3.2%. That gap is not a bug — it is exactly the "garbage in,
    garbage out" point the README leads with: the classic 4% figure is
    only as good as the long-run historical means backing it, and this
    package makes that sensitivity directly reproducible rather than
    hiding it behind one hardcoded "safe" number.
    """

    def test_lands_in_sane_ballpark(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=10_000, seed=1994
        )
        assumptions = MarketAssumptions(
            equity_mean=0.10, equity_volatility=0.18, bond_mean=0.05, bond_volatility=0.06,
            equity_weight=0.6, inflation_mean=0.03,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.04)
        result = summarize(simulate_retirement(config, assumptions, strategy))

        assert 0.85 <= result.success_probability <= 1.0, (
            f"4%/30yr success probability {result.success_probability:.1%} outside "
            "the documented sane ballpark for these historically-typical assumptions"
        )


class TestCriterionDSequenceOfReturnsRisk:
    """(d) sequence-of-returns: two paths with identical return SET but
    reversed ORDER + withdrawals give different terminal balances.
    """

    def test_reversed_order_changes_terminal_balance(self):
        returns = np.array([0.22, -0.38, 0.14, 0.09, 0.11, -0.02])
        strategy = FixedNominalWithdrawal(initial_rate=0.06)
        comparison = reverse_sequence_comparison(1_000_000.0, returns, strategy)

        assert comparison.forward_terminal_balance != pytest.approx(
            comparison.reversed_terminal_balance, rel=1e-6
        )
        # Same return SET -> same mean, proving this isn't just "different
        # returns," it's genuinely the same multiset in a different order.
        assert comparison.mean_return == pytest.approx(float(np.mean(returns)))


class TestCriterionEFixedPercentageNeverDepletes:
    """(e) fixed-percentage strategy never fully depletes (can't go to
    zero).
    """

    def test_success_probability_always_one_under_harsh_conditions(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=40, n_paths=2_000, seed=808
        )
        assumptions = MarketAssumptions(
            equity_mean=-0.03, equity_volatility=0.25, bond_mean=-0.01, bond_volatility=0.08,
            equity_weight=0.6, inflation_mean=0.04,
        )
        strategy = FixedPercentageWithdrawal(rate=0.15)
        result = summarize(simulate_retirement(config, assumptions, strategy))

        assert result.success_probability == pytest.approx(1.0)
        assert len(result.depletion_years) == 0
        assert np.all(result.terminal_balances > 0.0)


class TestCriterionFSafeWithdrawalSolverHitsTarget:
    """(f) the safe-withdrawal solver's found rate hits the target success
    probability within tolerance.
    """

    def test_solver_result_within_tolerance(self):
        config = SimulationConfig(
            initial_balance=1_000_000.0, horizon_years=30, n_paths=4_000, seed=2718
        )
        assumptions = MarketAssumptions(
            equity_mean=0.07, equity_volatility=0.15, bond_mean=0.03, bond_volatility=0.05,
            equity_weight=0.6, inflation_mean=0.025,
        )
        tolerance = 0.01
        result = find_safe_withdrawal_rate(
            config,
            assumptions,
            target_success_probability=0.90,
            tolerance=tolerance,
        )
        assert abs(result.achieved_success_probability - 0.90) <= tolerance + 1e-9


class TestCriterionGZeroWithdrawalJustCompounds:
    """(g) zero-withdrawal path just compounds returns."""

    def test_zero_withdrawal_equals_manual_compounding(self):
        config = SimulationConfig(
            initial_balance=250_000.0, horizon_years=15, n_paths=200, seed=606
        )
        assumptions = MarketAssumptions(
            equity_mean=0.08, equity_volatility=0.20, bond_mean=0.02, bond_volatility=0.05,
            equity_weight=0.7, inflation_mean=0.02,
        )
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        output = simulate_retirement(config, assumptions, strategy)

        manual = np.full(config.n_paths, config.initial_balance)
        for t in range(config.n_periods):
            manual = manual * (1.0 + output.portfolio_returns[:, t])

        np.testing.assert_allclose(output.balances[:, -1], manual, rtol=1e-10)
