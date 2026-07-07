"""The core Monte Carlo simulation engine.

:func:`simulate_retirement` ties together a return-path generator, an
allocation (constant or glide path), an inflation assumption, and a
withdrawal strategy into per-path balance trajectories. It is deliberately
low-level: callers who want summary statistics should pass the result to
:func:`nesteggsim.metrics.summarize`.

Order of operations within a period (this precision matters for anyone
auditing the model):

1. The portfolio earns this period's blended return on the *start-of-period*
   balance.
2. The withdrawal strategy is asked how much to withdraw, given the
   post-return balance and the period's cumulative inflation.
3. The withdrawal is subtracted, floored at zero (a depleted portfolio
   cannot go negative or "borrow").
4. If the balance hits zero, it is marked depleted and stays at zero for
   all remaining periods (no strategy can withdraw from a depleted account).

This is the standard "returns-then-withdrawal" convention used by Bengen
(1994) and the Trinity Study's original methodology, corresponding to
withdrawals taken near period-end (e.g. annual withdrawals taken in
December after the year's market return is realized).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from nesteggsim.errors import ConfigurationError
from nesteggsim.returns import blend_returns, glide_path_weights
from nesteggsim.withdrawal import WithdrawalStrategy, clone

__all__ = ["MarketAssumptions", "SimulationConfig", "simulate_retirement"]

ReturnModel = Literal["iid_normal", "block_bootstrap", "precomputed"]


@dataclass(frozen=True)
class MarketAssumptions:
    """The return/inflation assumptions driving a simulation.

    Every result carries this object back to the caller (see
    :class:`nesteggsim.metrics.SimulationResult`) so that a success
    probability or terminal balance is never reported without the
    assumptions that produced it — garbage in, garbage out, and the
    garbage should be visible.

    Parameters
    ----------
    equity_mean, equity_volatility:
        Arithmetic mean and volatility of the equity sleeve's per-period
        simple return, used when ``return_model="iid_normal"``.
    bond_mean, bond_volatility:
        Same, for the bond sleeve.
    equity_weight:
        Constant equity allocation in ``[0, 1]`` used when
        ``start_equity_weight``/``end_equity_weight`` are not supplied. The
        bond weight is implicitly ``1 - equity_weight``.
    start_equity_weight, end_equity_weight:
        If both are given, the equity allocation glides linearly from
        ``start_equity_weight`` at period 0 to ``end_equity_weight`` at the
        final period (a declining- or rising-equity glide path), overriding
        ``equity_weight``.
    inflation_mean:
        Expected per-period inflation rate, e.g. ``0.03`` for 3%. Used both
        as the constant rate (if ``inflation_volatility == 0``) and as the
        mean of a stochastic inflation model otherwise.
    inflation_volatility:
        Standard deviation of per-period inflation. ``0.0`` (the default)
        means constant inflation at exactly ``inflation_mean`` every
        period; a positive value draws i.i.d. normal inflation shocks
        per path per period.
    """

    equity_mean: float = 0.07
    equity_volatility: float = 0.18
    bond_mean: float = 0.03
    bond_volatility: float = 0.06
    equity_weight: float = 0.6
    start_equity_weight: float | None = None
    end_equity_weight: float | None = None
    inflation_mean: float = 0.03
    inflation_volatility: float = 0.0

    def __post_init__(self) -> None:
        if self.equity_volatility < 0:
            raise ConfigurationError("equity_volatility must be >= 0")
        if self.bond_volatility < 0:
            raise ConfigurationError("bond_volatility must be >= 0")
        if not (0.0 <= self.equity_weight <= 1.0):
            raise ConfigurationError(f"equity_weight must be in [0, 1], got {self.equity_weight}")
        if (self.start_equity_weight is None) != (self.end_equity_weight is None):
            raise ConfigurationError(
                "start_equity_weight and end_equity_weight must be given together"
            )
        if self.start_equity_weight is not None:
            for name, value in (
                ("start_equity_weight", self.start_equity_weight),
                ("end_equity_weight", self.end_equity_weight),
            ):
                if not (0.0 <= value <= 1.0):
                    raise ConfigurationError(f"{name} must be in [0, 1], got {value}")
        if self.inflation_volatility < 0:
            raise ConfigurationError("inflation_volatility must be >= 0")
        if self.inflation_mean <= -1.0:
            raise ConfigurationError("inflation_mean must be > -1.0")

    def uses_glide_path(self) -> bool:
        return self.start_equity_weight is not None


@dataclass(frozen=True)
class SimulationConfig:
    """Structural configuration for a simulation run.

    Parameters
    ----------
    initial_balance:
        Starting portfolio value in today's dollars. Must be >= 0.
    horizon_years:
        Length of the retirement horizon in years. Must be > 0.
    n_paths:
        Number of Monte Carlo paths to simulate. Must be > 0.
    periods_per_year:
        Steps per year: ``1`` for annual, ``12`` for monthly. Return and
        inflation means/volatilities in :class:`MarketAssumptions` are
        always interpreted as *per-period* (i.e. already annual if
        ``periods_per_year=1``, already monthly if ``periods_per_year=12``)
        — this package does no automatic annual-to-monthly conversion,
        since naive sqrt(12) scaling of both mean and volatility is itself
        a modeling assumption the caller should make explicitly.
    seed:
        Seed for the internal :class:`numpy.random.Generator`. The same
        seed with the same configuration always reproduces identical
        results.
    """

    initial_balance: float
    horizon_years: int
    n_paths: int = 10_000
    periods_per_year: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.initial_balance < 0:
            raise ConfigurationError(
                f"initial_balance must be >= 0, got {self.initial_balance}"
            )
        if self.horizon_years <= 0:
            raise ConfigurationError(f"horizon_years must be positive, got {self.horizon_years}")
        if self.n_paths <= 0:
            raise ConfigurationError(f"n_paths must be positive, got {self.n_paths}")
        if self.periods_per_year <= 0:
            raise ConfigurationError(
                f"periods_per_year must be positive, got {self.periods_per_year}"
            )

    @property
    def n_periods(self) -> int:
        return self.horizon_years * self.periods_per_year


@dataclass
class _SimulationOutput:
    """Internal container returned by :func:`simulate_retirement`.

    Kept separate from :class:`nesteggsim.metrics.SimulationResult` so this
    module has no dependency on the metrics module (avoids a circular
    import and keeps the engine's public surface minimal).
    """

    balances: np.ndarray  # shape (n_paths, n_periods + 1), balances[:, 0] == initial_balance
    withdrawals: np.ndarray  # shape (n_paths, n_periods)
    portfolio_returns: np.ndarray  # shape (n_paths, n_periods), blended simple returns
    config: SimulationConfig
    assumptions: MarketAssumptions


def _generate_inflation(
    config: SimulationConfig, assumptions: MarketAssumptions, rng: np.random.Generator
) -> np.ndarray:
    """Return cumulative inflation factors of shape (n_paths, n_periods),
    where column j is the cumulative inflation factor as of period j
    (period 0 is always exactly 1.0).
    """
    n_paths, n_periods = config.n_paths, config.n_periods
    if assumptions.inflation_volatility == 0.0:
        per_period = np.full((n_paths, n_periods), assumptions.inflation_mean, dtype=float)
    else:
        per_period = rng.normal(
            loc=assumptions.inflation_mean,
            scale=assumptions.inflation_volatility,
            size=(n_paths, n_periods),
        )
        # Inflation of -100% or worse in a single period is not economically
        # meaningful; floor it so cumulative products stay well-defined.
        per_period = np.maximum(per_period, -0.99)

    cumulative = np.cumprod(1.0 + per_period, axis=1)
    # Shift so period 0's cumulative factor is 1.0 (withdrawal strategies
    # read "inflation since the start," not "inflation through period 0").
    shifted = np.empty_like(cumulative)
    shifted[:, 0] = 1.0
    shifted[:, 1:] = cumulative[:, :-1]
    return shifted


def simulate_retirement(
    config: SimulationConfig,
    assumptions: MarketAssumptions,
    strategy: WithdrawalStrategy,
    *,
    portfolio_returns: np.ndarray | None = None,
) -> _SimulationOutput:
    """Run the Monte Carlo retirement simulation.

    Parameters
    ----------
    config:
        Structural configuration (horizon, paths, seed, ...).
    assumptions:
        Return/inflation assumptions. Ignored for the equity/bond blend if
        ``portfolio_returns`` is supplied directly, but still used for the
        inflation model.
    strategy:
        A :class:`~nesteggsim.withdrawal.WithdrawalStrategy` instance. A
        deep copy is made per path so stateful strategies (e.g.
        :class:`~nesteggsim.withdrawal.GuardrailsWithdrawal`) do not leak
        state across paths.
    portfolio_returns:
        Optional precomputed blended return path array of shape
        ``(n_paths, n_periods)``. When supplied, this bypasses the
        internal i.i.d./glide-path generation entirely — used by
        :mod:`nesteggsim.sequence_risk` to feed identical return *sets* in
        different *orders* and prove the sequence-of-returns effect, and by
        callers who already built a block-bootstrap or historical path via
        :mod:`nesteggsim.returns`.

    Returns
    -------
    _SimulationOutput
        Internal result consumed by :func:`nesteggsim.metrics.summarize`.
    """
    n_paths, n_periods = config.n_paths, config.n_periods
    rng = np.random.default_rng(config.seed)

    if portfolio_returns is None:
        equity_returns = rng.normal(
            loc=assumptions.equity_mean, scale=assumptions.equity_volatility,
            size=(n_paths, n_periods),
        ) if assumptions.equity_volatility > 0 else np.full(
            (n_paths, n_periods), assumptions.equity_mean
        )
        bond_returns = rng.normal(
            loc=assumptions.bond_mean, scale=assumptions.bond_volatility,
            size=(n_paths, n_periods),
        ) if assumptions.bond_volatility > 0 else np.full(
            (n_paths, n_periods), assumptions.bond_mean
        )
        # Floor at -100% so `1 + r` never goes negative (a normal
        # distribution has unbounded downside; a portfolio does not).
        equity_returns = np.maximum(equity_returns, -1.0)
        bond_returns = np.maximum(bond_returns, -1.0)

        if assumptions.uses_glide_path():
            weights = glide_path_weights(
                n_periods,
                start_equity_weight=assumptions.start_equity_weight,
                end_equity_weight=assumptions.end_equity_weight,
            )
        else:
            weights = assumptions.equity_weight
        portfolio_returns = blend_returns(equity_returns, bond_returns, weights)
    else:
        portfolio_returns = np.asarray(portfolio_returns, dtype=float)
        if portfolio_returns.shape != (n_paths, n_periods):
            raise ConfigurationError(
                f"portfolio_returns shape {portfolio_returns.shape} must equal "
                f"(n_paths, n_periods) = {(n_paths, n_periods)}"
            )

    inflation = _generate_inflation(config, assumptions, rng)

    balances = np.empty((n_paths, n_periods + 1), dtype=float)
    withdrawals = np.empty((n_paths, n_periods), dtype=float)
    balances[:, 0] = config.initial_balance

    # Each path gets its own strategy instance so stateful strategies
    # (guardrails) don't carry memory across paths.
    path_strategies = [clone(strategy) for _ in range(n_paths)]
    for s in path_strategies:
        s.reset(config.initial_balance)

    for t in range(n_periods):
        post_return_balance = balances[:, t] * (1.0 + portfolio_returns[:, t])
        withdrawal_t = np.empty(n_paths, dtype=float)
        for p in range(n_paths):
            if post_return_balance[p] <= 0.0:
                withdrawal_t[p] = 0.0
                continue
            w = path_strategies[p].withdraw(post_return_balance[p], t, inflation[p, t])
            withdrawal_t[p] = max(0.0, min(w, post_return_balance[p]))
        withdrawals[:, t] = withdrawal_t
        balances[:, t + 1] = np.maximum(post_return_balance - withdrawal_t, 0.0)

    return _SimulationOutput(
        balances=balances,
        withdrawals=withdrawals,
        portfolio_returns=portfolio_returns,
        config=config,
        assumptions=assumptions,
    )
