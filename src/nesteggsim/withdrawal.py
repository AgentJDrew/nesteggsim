"""Withdrawal strategies.

Each strategy is a small stateful object implementing the
:class:`WithdrawalStrategy` protocol: given the *current* portfolio balance
(after this period's return has already been applied, per
:mod:`nesteggsim.simulate`) and the period index, it returns the dollar
amount to withdraw this period. Strategies may carry internal state (e.g.
the guardrails strategy remembers the initial withdrawal to compute drift
bands), so a fresh strategy instance must be created per simulated path —
see :func:`clone` and :mod:`nesteggsim.simulate`, which clones one strategy
instance per path automatically.

References
----------
- Bengen, W. P. (1994). "Determining Withdrawal Rates Using Historical
  Data." *Journal of Financial Planning*, 7(4), 171-180. Introduced the
  fixed-real ("4% rule") strategy.
- Cooley, Hubbard & Walz (1998). "Retirement Savings: Choosing a Withdrawal
  Rate That Is Sustainable." *AAII Journal* (the "Trinity Study").
  Popularized success-probability analysis of fixed-real withdrawals across
  historical return sequences.
- Guyton, J. T., & Klinger, W. J. (2006). "Decision Rules and Maximum
  Initial Withdrawal Rates." *Journal of Financial Planning*, 19(3), 48-58.
  Basis for :class:`GuardrailsWithdrawal`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from nesteggsim.errors import ConfigurationError

__all__ = [
    "WithdrawalStrategy",
    "FixedRealWithdrawal",
    "FixedNominalWithdrawal",
    "FixedPercentageWithdrawal",
    "GuardrailsWithdrawal",
]


@runtime_checkable
class WithdrawalStrategy(Protocol):
    """Protocol every withdrawal strategy must implement.

    A strategy is *reset* once at the start of each simulated path (via
    :meth:`reset`, given the path's starting balance) and then called once
    per period via :meth:`withdraw`.
    """

    def reset(self, initial_balance: float) -> None:
        """Prepare internal state for a fresh path with this starting balance."""
        ...  # pragma: no cover - protocol definition

    def withdraw(self, balance: float, period: int, cumulative_inflation: float) -> float:
        """Return the dollar amount to withdraw this period.

        Parameters
        ----------
        balance:
            Current portfolio balance, *before* this period's withdrawal.
        period:
            Zero-based period index within the path.
        cumulative_inflation:
            Cumulative inflation factor since period 0 (e.g. ``1.03`` means
            3% cumulative inflation to date). Always ``1.0`` at period 0.
        """
        ...  # pragma: no cover - protocol definition


def _validate_rate(name: str, rate: float) -> None:
    if not (0.0 <= rate <= 1.0):
        raise ConfigurationError(f"{name} must be in [0, 1], got {rate}")


@dataclass
class FixedRealWithdrawal:
    """The classic "4% rule": withdraw a fixed *real* (inflation-adjusted)
    dollar amount each period.

    The first-period withdrawal is ``initial_rate * initial_balance``.
    Every subsequent period withdraws that same amount scaled up by
    cumulative inflation, so purchasing power stays constant regardless of
    portfolio performance. This is the strategy studied by Bengen (1994)
    and the Trinity Study.
    """

    initial_rate: float
    _base_withdrawal: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_rate("initial_rate", self.initial_rate)

    def reset(self, initial_balance: float) -> None:
        if initial_balance < 0:
            raise ConfigurationError(f"initial_balance must be >= 0, got {initial_balance}")
        self._base_withdrawal = self.initial_rate * initial_balance

    def withdraw(self, balance: float, period: int, cumulative_inflation: float) -> float:
        return self._base_withdrawal * cumulative_inflation


@dataclass
class FixedNominalWithdrawal:
    """Withdraw a fixed *nominal* dollar amount every period, never
    adjusted for inflation. Purchasing power erodes over time under any
    positive inflation assumption; useful as a contrast case against
    :class:`FixedRealWithdrawal`.
    """

    initial_rate: float
    _base_withdrawal: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_rate("initial_rate", self.initial_rate)

    def reset(self, initial_balance: float) -> None:
        if initial_balance < 0:
            raise ConfigurationError(f"initial_balance must be >= 0, got {initial_balance}")
        self._base_withdrawal = self.initial_rate * initial_balance

    def withdraw(self, balance: float, period: int, cumulative_inflation: float) -> float:
        return self._base_withdrawal


@dataclass
class FixedPercentageWithdrawal:
    """Withdraw a fixed *percentage of the current balance* every period.

    Because the withdrawal is always a fraction of whatever remains, the
    balance can shrink asymptotically toward zero but can never be driven
    to exactly zero or below by a withdrawal alone (it can still reach zero
    only via a -100% return, which :func:`nesteggsim.returns.iid_normal_paths`
    cannot produce and which no real market period does). This trades
    principal-preservation for income variability: withdrawals shrink in
    bad markets and grow in good ones.
    """

    rate: float

    def __post_init__(self) -> None:
        _validate_rate("rate", self.rate)

    def reset(self, initial_balance: float) -> None:
        if initial_balance < 0:
            raise ConfigurationError(f"initial_balance must be >= 0, got {initial_balance}")

    def withdraw(self, balance: float, period: int, cumulative_inflation: float) -> float:
        return self.rate * balance


@dataclass
class GuardrailsWithdrawal:
    """Guyton-Klinger-style "guardrails" strategy.

    Starts like :class:`FixedRealWithdrawal` (an inflation-adjusted
    withdrawal), but tracks the *current effective withdrawal rate*
    (withdrawal / current balance). If that rate drifts more than
    ``upper_guardrail_pct`` above the initial rate (the portfolio has
    underperformed relative to withdrawals), the next withdrawal is cut by
    ``cut_pct``. If it drifts more than ``lower_guardrail_pct`` below the
    initial rate (the portfolio has outperformed), the next withdrawal is
    raised by ``raise_pct``. Otherwise the withdrawal simply tracks
    inflation as usual. This is a simplified version of the full
    Guyton-Klinger rule set (omits the "portfolio management rule" and
    "prosperity rule" capital preservation nuances) but captures the core
    mechanism: withdrawals respond to portfolio drift, unlike a rigid
    fixed-real schedule.

    Parameters
    ----------
    initial_rate:
        Withdrawal rate applied to the starting balance to set the first
        withdrawal amount.
    upper_guardrail_pct:
        Fractional amount the effective rate may rise above
        ``initial_rate`` before triggering a cut, e.g. ``0.20`` for a 20%
        band (effective rate > 1.20 * initial_rate triggers the cut rule).
    lower_guardrail_pct:
        Fractional amount the effective rate may fall below
        ``initial_rate`` before triggering a raise, e.g. ``0.20``.
    cut_pct:
        Fractional cut applied to the withdrawal when the upper guardrail
        is breached, e.g. ``0.10`` for a 10% cut.
    raise_pct:
        Fractional increase applied to the withdrawal when the lower
        guardrail is breached, e.g. ``0.10`` for a 10% raise.
    """

    initial_rate: float
    upper_guardrail_pct: float = 0.20
    lower_guardrail_pct: float = 0.20
    cut_pct: float = 0.10
    raise_pct: float = 0.10
    _initial_balance: float = field(default=0.0, init=False, repr=False)
    _base_withdrawal: float = field(default=0.0, init=False, repr=False)
    _adjustment_factor: float = field(default=1.0, init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_rate("initial_rate", self.initial_rate)
        for name in ("upper_guardrail_pct", "lower_guardrail_pct", "cut_pct", "raise_pct"):
            value = getattr(self, name)
            if value < 0:
                raise ConfigurationError(f"{name} must be >= 0, got {value}")

    def reset(self, initial_balance: float) -> None:
        if initial_balance < 0:
            raise ConfigurationError(f"initial_balance must be >= 0, got {initial_balance}")
        self._initial_balance = initial_balance
        self._base_withdrawal = self.initial_rate * initial_balance
        self._adjustment_factor = 1.0

    def withdraw(self, balance: float, period: int, cumulative_inflation: float) -> float:
        if self._initial_balance == 0.0 or balance <= 0.0:
            return self._base_withdrawal * cumulative_inflation * self._adjustment_factor

        # Inflation-adjust from the ORIGINAL base every period (matching
        # FixedRealWithdrawal's convention), not from last period's already
        # -adjusted withdrawal -- compounding cumulative_inflation on top of
        # an already-inflated amount would double-apply inflation and blow
        # up exponentially. Any *permanent* cut/raise from a past guardrail
        # breach lives separately in `_adjustment_factor`, which persists
        # across periods until the next breach changes it again.
        candidate = self._base_withdrawal * cumulative_inflation * self._adjustment_factor

        if period == 0:
            return candidate

        effective_rate = candidate / balance if balance > 0 else float("inf")

        upper_bound = self.initial_rate * (1.0 + self.upper_guardrail_pct)
        lower_bound = self.initial_rate * (1.0 - self.lower_guardrail_pct)

        if effective_rate > upper_bound:
            self._adjustment_factor *= 1.0 - self.cut_pct
            candidate = self._base_withdrawal * cumulative_inflation * self._adjustment_factor
        elif effective_rate < lower_bound:
            self._adjustment_factor *= 1.0 + self.raise_pct
            candidate = self._base_withdrawal * cumulative_inflation * self._adjustment_factor

        return candidate


def clone(strategy: WithdrawalStrategy) -> WithdrawalStrategy:
    """Deep-copy a strategy instance so each simulated path gets independent
    internal state (e.g. :class:`GuardrailsWithdrawal`'s running withdrawal
    amount).
    """
    return copy.deepcopy(strategy)
