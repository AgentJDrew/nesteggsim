"""Summary statistics computed from a simulation run.

:func:`summarize` is the main entry point: given a
:class:`nesteggsim.simulate._SimulationOutput`, it computes the probability
of success (never depleting before the horizon), the distribution of
depletion years among failed paths, and terminal-balance percentiles — and
packages them together with the :class:`~nesteggsim.simulate.MarketAssumptions`
that produced them, so a success probability is never reported divorced from
the assumptions behind it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nesteggsim.simulate import MarketAssumptions, SimulationConfig, _SimulationOutput

__all__ = ["SimulationResult", "summarize"]


@dataclass(frozen=True)
class SimulationResult:
    """Summary statistics for a completed simulation.

    Attributes
    ----------
    success_probability:
        Fraction of paths (in ``[0, 1]``) whose balance stayed strictly
        positive through the final period, i.e. never fully depleted before
        the horizon ended.
    depletion_years:
        1-D array of the depletion *year* (not period) for each path that
        depleted, e.g. ``12.0`` means that path ran out partway through
        year 12. Empty if no paths depleted.
    terminal_balances:
        Full 1-D array of every path's final-period balance (0.0 for
        depleted paths), in the same dollar units as ``initial_balance``.
    terminal_percentiles:
        Dict mapping percentile (``10``, ``50``, ``90`` by default) to the
        terminal balance at that percentile across all paths, including
        zeros from depleted paths (so a low success probability correctly
        drags the 10th percentile toward zero).
    config:
        The :class:`~nesteggsim.simulate.SimulationConfig` that produced
        this result.
    assumptions:
        The :class:`~nesteggsim.simulate.MarketAssumptions` that produced
        this result. Always carried alongside results — see module
        docstring.
    """

    success_probability: float
    depletion_years: np.ndarray
    terminal_balances: np.ndarray
    terminal_percentiles: dict[int, float]
    config: SimulationConfig
    assumptions: MarketAssumptions

    def summary_line(self) -> str:
        """A short human-readable one-liner, useful for quick scripts/demos."""
        pct = self.terminal_percentiles
        pct_str = ", ".join(f"p{k}=${v:,.0f}" for k, v in sorted(pct.items()))
        return (
            f"success={self.success_probability:.1%} over {self.config.horizon_years}y "
            f"({self.config.n_paths:,} paths) | terminal balance: {pct_str}"
        )


def summarize(
    output: _SimulationOutput,
    *,
    percentiles: tuple[int, ...] = (10, 50, 90),
) -> SimulationResult:
    """Compute :class:`SimulationResult` summary statistics from a raw
    simulation output.

    Parameters
    ----------
    output:
        The result of :func:`nesteggsim.simulate.simulate_retirement`.
    percentiles:
        Which percentiles (0-100) of the terminal-balance distribution to
        report. Defaults to the 10th/50th/90th.

    Returns
    -------
    SimulationResult
    """
    balances = output.balances  # shape (n_paths, n_periods + 1)
    config = output.config
    periods_per_year = config.periods_per_year

    terminal_balances = balances[:, -1].copy()
    depleted_mask = terminal_balances <= 0.0

    # A path is "depleted" for depletion-year purposes as soon as its
    # balance first hits exactly zero, which may be earlier than the final
    # period even though it also stays zero (by construction) afterward.
    is_zero = balances == 0.0
    # argmax returns the first True index per row; if a row never hits
    # zero, argmax returns 0, so we must gate on depleted_mask before
    # trusting the index.
    first_zero_period = np.argmax(is_zero, axis=1)
    depletion_years = (first_zero_period[depleted_mask] / periods_per_year).astype(float)

    success_probability = float(np.mean(~depleted_mask))

    terminal_percentiles = {
        p: float(np.percentile(terminal_balances, p)) for p in percentiles
    }

    return SimulationResult(
        success_probability=success_probability,
        depletion_years=depletion_years,
        terminal_balances=terminal_balances,
        terminal_percentiles=terminal_percentiles,
        config=config,
        assumptions=output.assumptions,
    )
