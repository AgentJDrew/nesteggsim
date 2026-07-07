"""Exception hierarchy for nesteggsim.

All validation failures raise a subclass of :class:`NestEggError` so callers
can catch library-specific problems without swallowing unrelated bugs.
"""

from __future__ import annotations


class NestEggError(Exception):
    """Base class for all errors raised by nesteggsim."""


class ConfigurationError(NestEggError, ValueError):
    """Raised when a simulation input is structurally invalid.

    Examples: a non-positive horizon, an initial balance below zero, asset
    weights that do not sum to 1.0, or a success target outside (0, 1).
    """


class SolverError(NestEggError, RuntimeError):
    """Raised when :func:`nesteggsim.solver.find_safe_withdrawal_rate` fails
    to converge, e.g. because the target success probability is unreachable
    anywhere in the supplied search bracket.
    """
