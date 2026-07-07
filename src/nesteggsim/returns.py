"""Return-path generators.

Two return models are supported:

1. **i.i.d. lognormal** (:func:`iid_normal_paths`) — each period's return is
   drawn independently from a lognormal distribution parameterized by an
   arithmetic mean and volatility. This is the textbook Monte Carlo
   assumption but it understates fat tails and ignores autocorrelation.

2. **Block bootstrap** (:func:`block_bootstrap_paths`) — contiguous blocks of
   a real (or user-supplied) historical return series are resampled with
   replacement and stitched together. Because whole blocks are preserved,
   this captures fat tails, volatility clustering, and short-run
   autocorrelation that an i.i.d. normal model cannot. See Politis & Romano
   (1994), "The Stationary Bootstrap," JASA, for the statistical basis of
   block resampling.

All functions return an array of shape ``(n_paths, n_periods)`` of per-period
*simple* returns (e.g. 0.07 for +7%), take an explicit
:class:`numpy.random.Generator`, and never mutate global NumPy random state.
"""

from __future__ import annotations

import numpy as np

from nesteggsim.errors import ConfigurationError

__all__ = [
    "iid_normal_paths",
    "block_bootstrap_paths",
    "blend_returns",
    "glide_path_weights",
]


def iid_normal_paths(
    n_paths: int,
    n_periods: int,
    *,
    mean: float,
    volatility: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate i.i.d. lognormal per-period returns.

    The arithmetic mean and volatility describe the *simple* return
    distribution; internally these are converted to the lognormal's
    underlying normal parameters so that ``1 + r`` is never negative
    (a portfolio cannot lose more than 100% in a period) and so that
    ``E[1 + r] == 1 + mean`` exactly, matching how ``mean`` is usually
    quoted (e.g. "7% expected annual return").

    Parameters
    ----------
    n_paths:
        Number of independent simulation paths.
    n_periods:
        Number of periods (months or years) per path.
    mean:
        Target arithmetic mean simple return per period, e.g. ``0.07``.
    volatility:
        Standard deviation of the simple return per period, e.g. ``0.15``.
        Must be non-negative.
    rng:
        A seeded :class:`numpy.random.Generator` (use
        ``numpy.random.default_rng(seed)`` for reproducibility).

    Returns
    -------
    numpy.ndarray
        Shape ``(n_paths, n_periods)`` array of simple returns.
    """
    if n_paths <= 0:
        raise ConfigurationError(f"n_paths must be positive, got {n_paths}")
    if n_periods <= 0:
        raise ConfigurationError(f"n_periods must be positive, got {n_periods}")
    if volatility < 0:
        raise ConfigurationError(f"volatility must be non-negative, got {volatility}")
    if mean <= -1.0:
        raise ConfigurationError(
            f"mean must be > -1.0 (a mean return of -100% or worse is not modelable "
            f"with a lognormal distribution), got {mean}"
        )

    gross_mean = 1.0 + mean  # E[1 + r]
    if volatility == 0.0:
        # Degenerate case: no variance means every draw is exactly `mean`.
        return np.full((n_paths, n_periods), mean, dtype=float)

    # Convert arithmetic (gross_mean, volatility) of 1+r to the underlying
    # normal's (mu, sigma) so that a lognormal variate X = exp(N(mu, sigma^2))
    # has E[X] == gross_mean and Var[X] == volatility^2.
    variance = volatility**2
    sigma2 = np.log(1.0 + variance / gross_mean**2)
    mu = np.log(gross_mean) - 0.5 * sigma2
    sigma = np.sqrt(sigma2)

    gross_returns = rng.lognormal(mean=mu, sigma=sigma, size=(n_paths, n_periods))
    return gross_returns - 1.0


def block_bootstrap_paths(
    n_paths: int,
    n_periods: int,
    historical_returns: np.ndarray,
    *,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate return paths via circular block bootstrap resampling.

    Contiguous blocks of length ``block_size`` are drawn (with replacement,
    wrapping around the end of the series) from ``historical_returns`` and
    concatenated until each path has ``n_periods`` entries, then truncated
    to exactly that length. This preserves within-block autocorrelation and
    the empirical (possibly fat-tailed, skewed) shape of the historical
    distribution, unlike an i.i.d. normal model.

    Parameters
    ----------
    n_paths:
        Number of independent simulation paths.
    n_periods:
        Number of periods (months or years) per path.
    historical_returns:
        1-D array of historical simple returns to resample from. Must have
        at least ``block_size`` observations.
    block_size:
        Number of consecutive periods per resampled block. Larger blocks
        preserve more autocorrelation structure but reduce the effective
        number of independent samples. A common choice is 12 for monthly
        data (preserves within-year seasonality/clustering) or 3-5 for
        annual data.
    rng:
        A seeded :class:`numpy.random.Generator`.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_paths, n_periods)`` array of simple returns.
    """
    if n_paths <= 0:
        raise ConfigurationError(f"n_paths must be positive, got {n_paths}")
    if n_periods <= 0:
        raise ConfigurationError(f"n_periods must be positive, got {n_periods}")

    historical_returns = np.asarray(historical_returns, dtype=float).ravel()
    n_hist = historical_returns.shape[0]
    if n_hist == 0:
        raise ConfigurationError("historical_returns must contain at least one observation")
    if block_size <= 0:
        raise ConfigurationError(f"block_size must be positive, got {block_size}")
    if block_size > n_hist:
        raise ConfigurationError(
            f"block_size ({block_size}) cannot exceed the number of historical "
            f"observations ({n_hist})"
        )

    n_blocks_needed = -(-n_periods // block_size)  # ceil division
    paths = np.empty((n_paths, n_blocks_needed * block_size), dtype=float)

    # Valid starting indices for a circular (wrap-around) block of length
    # block_size drawn from a series of length n_hist.
    start_indices = rng.integers(0, n_hist, size=(n_paths, n_blocks_needed))

    for b in range(n_blocks_needed):
        starts = start_indices[:, b]
        # Build each block via circular (modulo) indexing so blocks starting
        # near the end of the series wrap around instead of raising or
        # silently truncating.
        offsets = np.arange(block_size)
        idx = (starts[:, None] + offsets[None, :]) % n_hist
        paths[:, b * block_size : (b + 1) * block_size] = historical_returns[idx]

    return paths[:, :n_periods]


def glide_path_weights(
    n_periods: int,
    *,
    start_equity_weight: float,
    end_equity_weight: float,
) -> np.ndarray:
    """Compute a linearly declining (or rising) equity glide path.

    Parameters
    ----------
    n_periods:
        Number of periods over which to interpolate.
    start_equity_weight:
        Equity allocation weight at period 0, in ``[0, 1]``.
    end_equity_weight:
        Equity allocation weight at the final period, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_periods,)`` array of equity weights, linearly
        interpolated from ``start_equity_weight`` to ``end_equity_weight``.
    """
    if n_periods <= 0:
        raise ConfigurationError(f"n_periods must be positive, got {n_periods}")
    for name, value in (
        ("start_equity_weight", start_equity_weight),
        ("end_equity_weight", end_equity_weight),
    ):
        if not (0.0 <= value <= 1.0):
            raise ConfigurationError(f"{name} must be in [0, 1], got {value}")

    if n_periods == 1:
        return np.array([start_equity_weight], dtype=float)
    return np.linspace(start_equity_weight, end_equity_weight, n_periods)


def blend_returns(
    equity_returns: np.ndarray,
    bond_returns: np.ndarray,
    equity_weights: np.ndarray | float,
) -> np.ndarray:
    """Blend two asset-class return paths by (possibly time-varying) weight.

    Parameters
    ----------
    equity_returns:
        Shape ``(n_paths, n_periods)`` array of equity simple returns.
    bond_returns:
        Shape ``(n_paths, n_periods)`` array of bond simple returns. Must be
        the same shape as ``equity_returns``.
    equity_weights:
        Either a scalar (constant allocation across the whole horizon) or a
        1-D array of shape ``(n_periods,)`` (e.g. from
        :func:`glide_path_weights`) giving the equity weight in each period;
        the bond weight is implicitly ``1 - equity_weight``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_paths, n_periods)`` array of blended portfolio returns.
    """
    equity_returns = np.asarray(equity_returns, dtype=float)
    bond_returns = np.asarray(bond_returns, dtype=float)
    if equity_returns.shape != bond_returns.shape:
        raise ConfigurationError(
            f"equity_returns shape {equity_returns.shape} must match "
            f"bond_returns shape {bond_returns.shape}"
        )

    weights = np.asarray(equity_weights, dtype=float)
    if weights.ndim == 0:
        if not (0.0 <= float(weights) <= 1.0):
            raise ConfigurationError(f"equity_weights must be in [0, 1], got {float(weights)}")
    elif weights.ndim == 1:
        if weights.shape[0] != equity_returns.shape[1]:
            raise ConfigurationError(
                f"equity_weights length {weights.shape[0]} must match n_periods "
                f"{equity_returns.shape[1]}"
            )
        if np.any((weights < 0.0) | (weights > 1.0)):
            raise ConfigurationError("all equity_weights entries must be in [0, 1]")
    else:
        raise ConfigurationError(
            f"equity_weights must be a scalar or 1-D array, got shape {weights.shape}"
        )

    return equity_returns * weights + bond_returns * (1.0 - weights)
