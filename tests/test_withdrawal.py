"""Tests for nesteggsim.withdrawal."""

from __future__ import annotations

import pytest

from nesteggsim.errors import ConfigurationError
from nesteggsim.withdrawal import (
    FixedNominalWithdrawal,
    FixedPercentageWithdrawal,
    FixedRealWithdrawal,
    GuardrailsWithdrawal,
    clone,
)


class TestFixedRealWithdrawal:
    def test_first_withdrawal_is_rate_times_balance(self):
        s = FixedRealWithdrawal(initial_rate=0.04)
        s.reset(1_000_000.0)
        assert s.withdraw(1_000_000.0, 0, 1.0) == pytest.approx(40_000.0)

    def test_scales_with_cumulative_inflation(self):
        s = FixedRealWithdrawal(initial_rate=0.04)
        s.reset(1_000_000.0)
        s.withdraw(1_000_000.0, 0, 1.0)
        # Balance is irrelevant to this strategy after period 0; only
        # cumulative inflation matters.
        assert s.withdraw(500_000.0, 5, 1.15) == pytest.approx(46_000.0)

    def test_rejects_out_of_range_rate(self):
        with pytest.raises(ConfigurationError):
            FixedRealWithdrawal(initial_rate=1.5)

    def test_rejects_negative_initial_balance(self):
        s = FixedRealWithdrawal(initial_rate=0.04)
        with pytest.raises(ConfigurationError):
            s.reset(-100.0)


class TestFixedNominalWithdrawal:
    def test_withdrawal_never_changes(self):
        s = FixedNominalWithdrawal(initial_rate=0.05)
        s.reset(1_000_000.0)
        first = s.withdraw(1_000_000.0, 0, 1.0)
        later = s.withdraw(200_000.0, 10, 1.5)
        assert first == later == pytest.approx(50_000.0)

    def test_rejects_negative_initial_balance(self):
        s = FixedNominalWithdrawal(initial_rate=0.05)
        with pytest.raises(ConfigurationError):
            s.reset(-1.0)


class TestFixedPercentageWithdrawal:
    def test_withdrawal_scales_with_current_balance(self):
        s = FixedPercentageWithdrawal(rate=0.05)
        s.reset(1_000_000.0)
        assert s.withdraw(1_000_000.0, 0, 1.0) == pytest.approx(50_000.0)
        assert s.withdraw(200_000.0, 10, 1.0) == pytest.approx(10_000.0)

    def test_withdrawal_is_zero_when_balance_is_zero(self):
        s = FixedPercentageWithdrawal(rate=0.05)
        s.reset(1_000_000.0)
        assert s.withdraw(0.0, 3, 1.0) == pytest.approx(0.0)

    def test_rejects_out_of_range_rate(self):
        with pytest.raises(ConfigurationError):
            FixedPercentageWithdrawal(rate=-0.1)

    def test_rejects_negative_initial_balance(self):
        s = FixedPercentageWithdrawal(rate=0.05)
        with pytest.raises(ConfigurationError):
            s.reset(-1.0)


class TestGuardrailsWithdrawal:
    def test_first_withdrawal_matches_initial_rate(self):
        s = GuardrailsWithdrawal(initial_rate=0.05)
        s.reset(1_000_000.0)
        assert s.withdraw(1_000_000.0, 0, 1.0) == pytest.approx(50_000.0)

    def test_cuts_withdrawal_when_upper_guardrail_breached(self):
        # Portfolio drops hard -> effective rate spikes above the upper band
        # -> next withdrawal should be cut relative to the naive inflation-
        # adjusted amount.
        s = GuardrailsWithdrawal(
            initial_rate=0.05, upper_guardrail_pct=0.10, cut_pct=0.10
        )
        s.reset(1_000_000.0)
        s.withdraw(1_000_000.0, 0, 1.0)  # 50,000
        # Balance craters to 300,000; naive inflation-adjusted withdrawal
        # (50,000) implies an effective rate of ~16.7%, far above the
        # 5.5% upper bound (5% * 1.10) -> should trigger a cut.
        cut_withdrawal = s.withdraw(300_000.0, 1, 1.0)
        naive = 50_000.0 * 1.0
        assert cut_withdrawal < naive
        assert cut_withdrawal == pytest.approx(naive * 0.90)

    def test_raises_withdrawal_when_lower_guardrail_breached(self):
        s = GuardrailsWithdrawal(
            initial_rate=0.05, lower_guardrail_pct=0.10, raise_pct=0.10
        )
        s.reset(1_000_000.0)
        s.withdraw(1_000_000.0, 0, 1.0)  # 50,000
        # Balance soars to 2,000,000; naive withdrawal (50,000) implies an
        # effective rate of 2.5%, far below the 4.5% lower bound
        # (5% * (1 - 0.10)) -> should trigger a raise.
        raised_withdrawal = s.withdraw(2_000_000.0, 1, 1.0)
        naive = 50_000.0
        assert raised_withdrawal > naive
        assert raised_withdrawal == pytest.approx(naive * 1.10)

    def test_stays_flat_within_guardrail_bands(self):
        s = GuardrailsWithdrawal(initial_rate=0.05)
        s.reset(1_000_000.0)
        s.withdraw(1_000_000.0, 0, 1.0)  # 50,000
        # Balance moves modestly to 1,050,000; naive withdrawal 50,000
        # implies an effective rate of ~4.76%, within the default 20% bands
        # around 5% -> should simply track inflation with no adjustment.
        result = s.withdraw(1_050_000.0, 1, 1.0)
        assert result == pytest.approx(50_000.0)

    def test_returns_last_withdrawal_when_balance_is_zero(self):
        s = GuardrailsWithdrawal(initial_rate=0.05)
        s.reset(1_000_000.0)
        s.withdraw(1_000_000.0, 0, 1.0)
        result = s.withdraw(0.0, 1, 1.0)
        assert result == pytest.approx(50_000.0)

    def test_rejects_negative_guardrail_params(self):
        with pytest.raises(ConfigurationError):
            GuardrailsWithdrawal(initial_rate=0.05, cut_pct=-0.1)

    def test_rejects_negative_initial_balance(self):
        s = GuardrailsWithdrawal(initial_rate=0.05)
        with pytest.raises(ConfigurationError):
            s.reset(-1.0)

    def test_inflation_tracks_linearly_across_many_periods_within_bands(self):
        """Regression test for a real bug caught in examples/retirement_scenario.py:
        cumulative_inflation must be applied against the ORIGINAL base each
        period, not re-compounded on top of the previous period's already
        -inflated withdrawal. Feeding a balance at each period that holds
        the effective withdrawal rate EXACTLY at `rate` (by construction,
        balance[t] = base * cumulative_inflation[t] / rate) guarantees no
        guardrail band is ever breached, regardless of band width -- this
        isolates pure inflation-tracking. Withdrawal at period t should
        equal base * (1 + inflation)**t exactly, not grow
        super-exponentially from repeated compounding.
        """
        rate = 0.04
        s = GuardrailsWithdrawal(initial_rate=rate)
        initial_balance = 1_000_000.0
        s.reset(initial_balance)
        base_withdrawal = rate * initial_balance
        annual_inflation = 0.03

        for t in range(10):
            cumulative_inflation = (1.0 + annual_inflation) ** t
            expected = base_withdrawal * cumulative_inflation
            balance = expected / rate  # holds effective_rate == rate exactly
            withdrawal = s.withdraw(balance, t, cumulative_inflation)
            assert withdrawal == pytest.approx(expected, rel=1e-9), (
                f"period {t}: expected {expected}, got {withdrawal} "
                "(inflation compounding bug if this fails)"
            )

    def test_guardrail_adjustment_persists_across_subsequent_periods(self):
        """Once a cut/raise fires, the adjustment should compound against
        the ORIGINAL base times cumulative inflation in every later period
        (not just the one period right after the breach), until another
        breach changes it again.
        """
        s = GuardrailsWithdrawal(
            initial_rate=0.05, upper_guardrail_pct=0.10, cut_pct=0.10
        )
        s.reset(1_000_000.0)
        s.withdraw(1_000_000.0, 0, 1.0)  # base_withdrawal = 50,000

        # Trigger a cut at period 1 (crater the balance).
        cut_withdrawal = s.withdraw(300_000.0, 1, 1.0)
        assert cut_withdrawal == pytest.approx(45_000.0)  # 50,000 * 0.90

        # Period 2: balance recovers to a level that keeps the *cut*
        # withdrawal's effective rate inside the bands (candidate 45,900
        # against a 900,000 balance is ~5.1%, within [4.5%, 5.5%]), so no
        # further guardrail event fires this period.
        # Expected = base(50,000) * cumulative_inflation(1.02) * adjustment(0.90).
        withdrawal_2 = s.withdraw(900_000.0, 2, 1.02)
        assert withdrawal_2 == pytest.approx(50_000.0 * 1.02 * 0.90)


class TestCloneIsolation:
    def test_clone_produces_independent_state(self):
        original = GuardrailsWithdrawal(initial_rate=0.05)
        original.reset(1_000_000.0)
        original.withdraw(1_000_000.0, 0, 1.0)

        copy_a = clone(original)
        copy_a.reset(500_000.0)  # different path, different starting balance
        copy_a.withdraw(500_000.0, 0, 1.0)

        # Mutating the clone must not affect the original's internal state.
        assert original._base_withdrawal == pytest.approx(50_000.0)
        assert copy_a._base_withdrawal == pytest.approx(25_000.0)
