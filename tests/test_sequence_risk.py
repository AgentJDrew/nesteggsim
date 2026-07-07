"""Tests for nesteggsim.sequence_risk — the sequence-of-returns-risk proof."""

from __future__ import annotations

import numpy as np
import pytest

from nesteggsim.sequence_risk import reverse_sequence_comparison
from nesteggsim.withdrawal import FixedNominalWithdrawal, FixedRealWithdrawal


class TestReverseSequenceComparison:
    def test_same_mean_return_both_orderings(self):
        returns = np.array([0.25, -0.35, 0.15, 0.05, 0.10])
        strategy = FixedNominalWithdrawal(initial_rate=0.08)
        result = reverse_sequence_comparison(1_000_000.0, returns, strategy)
        # Mean is order-independent by construction; assert it's reported
        # identically regardless of which ordering "ran."
        assert result.mean_return == pytest.approx(float(np.mean(returns)))

    def test_terminal_balances_differ_when_withdrawals_present(self):
        """The core proof: identical return SET, reversed ORDER, non-zero
        withdrawals -> different terminal balances. An early crash while
        withdrawing does more damage than a late crash.
        """
        returns = np.array([0.20, 0.15, -0.40, 0.10, 0.08, 0.12])
        strategy = FixedNominalWithdrawal(initial_rate=0.06)
        result = reverse_sequence_comparison(1_000_000.0, returns, strategy)

        assert result.forward_terminal_balance != pytest.approx(
            result.reversed_terminal_balance, rel=1e-6
        )
        assert result.difference() != pytest.approx(0.0, abs=1e-6)

    def test_early_crash_is_worse_than_late_crash_under_withdrawals(self):
        """Construct a sequence where the crash comes first; withdrawing
        from an already-shrunk balance compounds the damage more than
        withdrawing from a still-large balance before a late crash. The
        forward (early-crash) ordering should end with a lower balance
        than the reversed (late-crash) ordering.
        """
        returns = np.array([-0.40, 0.10, 0.12, 0.15, 0.20])  # crash first
        strategy = FixedNominalWithdrawal(initial_rate=0.07)
        result = reverse_sequence_comparison(1_000_000.0, returns, strategy)

        # Forward = crash-first; reversed = crash-last (growth-first).
        assert result.forward_terminal_balance < result.reversed_terminal_balance

    def test_no_sequence_risk_under_pure_accumulation(self):
        """With zero withdrawals, terminal balance is just the product of
        (1 + r) across all periods, which is commutative — order cannot
        matter. This isolates that the effect proven above comes from the
        interaction between withdrawals and ordering, not from some
        artifact of the reversal mechanics themselves.
        """
        returns = np.array([0.20, -0.35, 0.10, 0.15, -0.05])
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        result = reverse_sequence_comparison(1_000_000.0, returns, strategy)

        assert result.forward_terminal_balance == pytest.approx(
            result.reversed_terminal_balance, rel=1e-9
        )
        assert result.difference() == pytest.approx(0.0, abs=1e-6)

    def test_matches_manual_compounding_with_zero_withdrawal(self):
        returns = np.array([0.10, -0.10, 0.05])
        strategy = FixedRealWithdrawal(initial_rate=0.0)
        result = reverse_sequence_comparison(100_000.0, returns, strategy)
        expected = 100_000.0 * 1.10 * 0.90 * 1.05
        assert result.forward_terminal_balance == pytest.approx(expected)
