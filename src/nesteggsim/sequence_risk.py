"""Sequence-of-returns risk demonstration helpers.

"Sequence-of-returns risk" is the fact that a retiree drawing down a
portfolio cares not just about the *average* return over their horizon but
the *order* in which returns arrive: a crash in the first few years of
retirement, while withdrawals are being taken from a shrinking base, is far
more damaging than the identical crash arriving in the final years, even
though both sequences have exactly the same arithmetic mean, the same
volatility, and the same multiset of returns. This is a purely mechanical
consequence of withdrawing dollars while the return sequence is realized,
not a subtle statistical effect — and it vanishes entirely under pure
accumulation (see ``tests/test_sequence_risk.py``, which proves both
properties).

:func:`reverse_sequence_comparison` runs the *same* return path forward and
reversed against the *same* withdrawal strategy and reports both terminal
balances, making the effect directly visible and quantifiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nesteggsim.metrics import SimulationResult, summarize
from nesteggsim.simulate import MarketAssumptions, SimulationConfig, simulate_retirement
from nesteggsim.withdrawal import WithdrawalStrategy

__all__ = ["SequenceComparisonResult", "reverse_sequence_comparison"]


@dataclass(frozen=True)
class SequenceComparisonResult:
    """Result of comparing a return sequence against its reverse.

    Attributes
    ----------
    forward_result:
        :class:`~nesteggsim.metrics.SimulationResult` using the returns in
        their original order.
    reversed_result:
        :class:`~nesteggsim.metrics.SimulationResult` using the identical
        returns in reverse order.
    forward_terminal_balance, reversed_terminal_balance:
        Convenience scalars: the (single-path) terminal balance under each
        ordering.
    forward_balance_path, reversed_balance_path:
        The full per-period balance trajectory for each ordering, of length
        ``n_periods + 1`` (index 0 is the starting balance). Useful for
        plotting the two diverging wealth curves; the last element equals
        the corresponding ``*_terminal_balance``.
    mean_return:
        The arithmetic mean per-period return of the (order-independent)
        return set, included so the "same average, different outcome"
        point is explicit.
    """

    forward_result: SimulationResult
    reversed_result: SimulationResult
    forward_terminal_balance: float
    reversed_terminal_balance: float
    forward_balance_path: np.ndarray
    reversed_balance_path: np.ndarray
    mean_return: float

    def difference(self) -> float:
        """Terminal-balance difference (forward minus reversed). Non-zero
        whenever withdrawals interact with a non-constant return sequence.
        """
        return self.forward_terminal_balance - self.reversed_terminal_balance


def reverse_sequence_comparison(
    initial_balance: float,
    returns: np.ndarray,
    strategy: WithdrawalStrategy,
    *,
    periods_per_year: int = 1,
    inflation_mean: float = 0.0,
) -> SequenceComparisonResult:
    """Run one return sequence forward and reversed against the same
    withdrawal strategy, holding everything else fixed.

    Parameters
    ----------
    initial_balance:
        Starting portfolio balance.
    returns:
        1-D array of per-period simple returns, e.g. ``[0.20, -0.30, 0.10]``.
        Used as a single path (``n_paths=1``); this function is about
        illustrating the effect on one concrete sequence, not a
        distributional Monte Carlo run.
    strategy:
        The withdrawal strategy to apply identically to both orderings.
        Fresh internal state is used for each ordering (the same guarantee
        :func:`nesteggsim.simulate.simulate_retirement` gives every path).
    periods_per_year:
        Steps per year, passed through to :class:`SimulationConfig`.
    inflation_mean:
        Constant inflation rate assumption, passed through to
        :class:`MarketAssumptions`. Defaults to ``0.0`` so the demonstration
        isolates the sequencing effect from an inflation effect unless the
        caller opts in.

    Returns
    -------
    SequenceComparisonResult
    """
    returns = np.asarray(returns, dtype=float).ravel()
    n_periods = returns.shape[0]
    horizon_years = -(-n_periods // periods_per_year)  # ceil to whole years

    config = SimulationConfig(
        initial_balance=initial_balance,
        horizon_years=horizon_years,
        n_paths=1,
        periods_per_year=periods_per_year,
        seed=0,
    )
    assumptions = MarketAssumptions(inflation_mean=inflation_mean, inflation_volatility=0.0)

    forward_returns = returns.reshape(1, -1)
    reversed_returns = returns[::-1].reshape(1, -1)

    forward_output = simulate_retirement(
        config, assumptions, strategy, portfolio_returns=forward_returns
    )
    reversed_output = simulate_retirement(
        config, assumptions, strategy, portfolio_returns=reversed_returns
    )

    forward_result = summarize(forward_output)
    reversed_result = summarize(reversed_output)

    return SequenceComparisonResult(
        forward_result=forward_result,
        reversed_result=reversed_result,
        forward_terminal_balance=float(forward_output.balances[0, -1]),
        reversed_terminal_balance=float(reversed_output.balances[0, -1]),
        forward_balance_path=forward_output.balances[0].copy(),
        reversed_balance_path=reversed_output.balances[0].copy(),
        mean_return=float(np.mean(returns)),
    )
