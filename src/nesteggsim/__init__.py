"""nesteggsim: a rigorous Monte Carlo retirement / decumulation simulator.

See the project README for the model, its assumptions, and the
NOT-FINANCIAL-ADVICE disclaimer. Every public entry point in this package
returns its underlying assumptions alongside its results so that outputs are
never separated from the inputs that produced them.
"""

from __future__ import annotations

from nesteggsim.errors import ConfigurationError, NestEggError, SolverError
from nesteggsim.metrics import SimulationResult, summarize
from nesteggsim.returns import (
    blend_returns,
    block_bootstrap_paths,
    glide_path_weights,
    iid_normal_paths,
)
from nesteggsim.sequence_risk import SequenceComparisonResult, reverse_sequence_comparison
from nesteggsim.simulate import MarketAssumptions, SimulationConfig, simulate_retirement
from nesteggsim.solver import SafeWithdrawalResult, find_safe_withdrawal_rate
from nesteggsim.withdrawal import (
    FixedNominalWithdrawal,
    FixedPercentageWithdrawal,
    FixedRealWithdrawal,
    GuardrailsWithdrawal,
    WithdrawalStrategy,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # errors
    "NestEggError",
    "ConfigurationError",
    "SolverError",
    # returns
    "iid_normal_paths",
    "block_bootstrap_paths",
    "glide_path_weights",
    "blend_returns",
    # withdrawal strategies
    "WithdrawalStrategy",
    "FixedRealWithdrawal",
    "FixedNominalWithdrawal",
    "FixedPercentageWithdrawal",
    "GuardrailsWithdrawal",
    # simulation
    "MarketAssumptions",
    "SimulationConfig",
    "simulate_retirement",
    # metrics
    "SimulationResult",
    "summarize",
    # solver
    "SafeWithdrawalResult",
    "find_safe_withdrawal_rate",
    # sequence-of-returns risk
    "SequenceComparisonResult",
    "reverse_sequence_comparison",
]
