"""Safe-withdrawal-rate solver.

:func:`find_safe_withdrawal_rate` finds the highest initial withdrawal rate
whose simulated success probability meets a target (e.g. 90%), via bisection
over the rate. Success probability is monotonically non-increasing in the
withdrawal rate (higher withdrawals can only hurt or leave unchanged the
chance of not depleting the portfolio — see ``tests/test_solver.py`` and
``tests/test_simulate.py`` for the monotonicity property this relies on),
so bisection is a valid and efficient search strategy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from nesteggsim.errors import ConfigurationError, SolverError
from nesteggsim.metrics import SimulationResult, summarize
from nesteggsim.simulate import MarketAssumptions, SimulationConfig, simulate_retirement
from nesteggsim.withdrawal import FixedRealWithdrawal

__all__ = ["SafeWithdrawalResult", "find_safe_withdrawal_rate"]


@dataclass(frozen=True)
class SafeWithdrawalResult:
    """Result of :func:`find_safe_withdrawal_rate`.

    Attributes
    ----------
    rate:
        The found initial withdrawal rate (as a fraction, e.g. ``0.038``
        for 3.8%).
    achieved_success_probability:
        The simulated success probability at ``rate``, which should be
        within ``tolerance`` of ``target_success_probability``.
    target_success_probability:
        The success probability target that was searched for.
    iterations:
        Number of bisection iterations performed.
    result:
        The full :class:`~nesteggsim.metrics.SimulationResult` at the final
        rate, carrying the assumptions used.
    """

    rate: float
    achieved_success_probability: float
    target_success_probability: float
    iterations: int
    result: SimulationResult


def find_safe_withdrawal_rate(
    config: SimulationConfig,
    assumptions: MarketAssumptions,
    *,
    target_success_probability: float = 0.90,
    strategy_factory: Callable[[float], object] | None = None,
    rate_low: float = 0.0,
    rate_high: float = 0.20,
    tolerance: float = 0.005,
    max_iterations: int = 40,
) -> SafeWithdrawalResult:
    """Find the highest initial withdrawal rate achieving a target success
    probability, via bisection.

    Parameters
    ----------
    config:
        Structural simulation configuration. ``config.seed`` is reused for
        every bisection step (with the same seed, the underlying return
        draws are identical across steps, isolating the withdrawal rate as
        the only thing that changes and making the search well-behaved).
    assumptions:
        Return/inflation assumptions.
    target_success_probability:
        Desired success probability in ``(0, 1)``, e.g. ``0.90`` for 90%.
    strategy_factory:
        A callable mapping a candidate rate to a
        :class:`~nesteggsim.withdrawal.WithdrawalStrategy` instance.
        Defaults to ``lambda rate: FixedRealWithdrawal(initial_rate=rate)``,
        i.e. solving for the classic fixed-real safe withdrawal rate. Pass
        a different factory to solve for the safe rate under a different
        strategy (e.g. guardrails).
    rate_low, rate_high:
        Bisection search bracket, as fractions (``0.20`` = 20%/year).
        ``rate_low`` must achieve success probability >=
        ``target_success_probability`` (typically true at ``rate_low=0``,
        which never depletes) and ``rate_high`` must achieve success
        probability <= the target, or :class:`~nesteggsim.errors.SolverError`
        is raised because the target is not bracketed.
    tolerance:
        Convergence tolerance on the success probability, e.g. ``0.005``
        for within 0.5 percentage points of the target.
    max_iterations:
        Maximum bisection iterations before giving up.

    Returns
    -------
    SafeWithdrawalResult
    """
    if not (0.0 < target_success_probability < 1.0):
        raise ConfigurationError(
            f"target_success_probability must be in (0, 1), got {target_success_probability}"
        )
    if not (0.0 <= rate_low < rate_high):
        raise ConfigurationError(
            f"rate_low ({rate_low}) must be >= 0 and < rate_high ({rate_high})"
        )
    if tolerance <= 0:
        raise ConfigurationError(f"tolerance must be positive, got {tolerance}")
    if max_iterations <= 0:
        raise ConfigurationError(f"max_iterations must be positive, got {max_iterations}")

    if strategy_factory is None:
        strategy_factory = lambda rate: FixedRealWithdrawal(initial_rate=rate)  # noqa: E731

    def success_at(rate: float) -> SimulationResult:
        strategy = strategy_factory(rate)
        output = simulate_retirement(config, assumptions, strategy)
        return summarize(output)

    result_low = success_at(rate_low)
    result_high = success_at(rate_high)

    if result_low.success_probability < target_success_probability:
        raise SolverError(
            f"rate_low={rate_low} already achieves only "
            f"{result_low.success_probability:.1%} success, below the "
            f"{target_success_probability:.1%} target; lower rate_low or the target"
        )
    if result_high.success_probability > target_success_probability:
        raise SolverError(
            f"rate_high={rate_high} still achieves {result_high.success_probability:.1%} "
            f"success, above the {target_success_probability:.1%} target; raise rate_high"
        )

    best_rate = rate_low
    best_result = result_low
    iterations = 0

    for _iteration in range(1, max_iterations + 1):
        iterations = _iteration
        mid_rate = 0.5 * (rate_low + rate_high)
        mid_result = success_at(mid_rate)

        if mid_result.success_probability >= target_success_probability:
            # This rate still meets the target: it's our best candidate so
            # far, and we can search higher.
            best_rate = mid_rate
            best_result = mid_result
            rate_low = mid_rate
        else:
            rate_high = mid_rate

        if abs(mid_result.success_probability - target_success_probability) <= tolerance:
            best_rate = mid_rate
            best_result = mid_result
            break

    return SafeWithdrawalResult(
        rate=best_rate,
        achieved_success_probability=best_result.success_probability,
        target_success_probability=target_success_probability,
        iterations=iterations,
        result=best_result,
    )
