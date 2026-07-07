"""A full retirement scenario, start to finish.

Simulates a $1,000,000 portfolio, a 60/40 stock/bond allocation, a 30-year
horizon, and the classic 4% inflation-adjusted withdrawal rule, then prints
the success probability and terminal-balance percentiles. Also demonstrates
the guardrails strategy and the safe-withdrawal-rate solver on the same
assumptions, so the differences between strategies are directly comparable.

Run with: python examples/retirement_scenario.py

NOT FINANCIAL ADVICE -- see the project README. The numbers below are
illustrative modeling assumptions, not a forecast.
"""

from __future__ import annotations

from nesteggsim import (
    FixedRealWithdrawal,
    GuardrailsWithdrawal,
    MarketAssumptions,
    SimulationConfig,
    find_safe_withdrawal_rate,
    simulate_retirement,
    summarize,
)


def main() -> None:
    print("=" * 72)
    print("nesteggsim -- full retirement scenario example")
    print("NOT FINANCIAL ADVICE. Educational modeling tool only.")
    print("=" * 72)

    config = SimulationConfig(
        initial_balance=1_000_000.0,
        horizon_years=30,
        n_paths=20_000,
        periods_per_year=1,
        seed=2026,
    )
    assumptions = MarketAssumptions(
        equity_mean=0.10,
        equity_volatility=0.18,
        bond_mean=0.05,
        bond_volatility=0.06,
        equity_weight=0.6,
        inflation_mean=0.03,
    )

    print("\nAssumptions (surfaced explicitly -- garbage in, garbage out):")
    print(f"  Initial balance:   ${config.initial_balance:,.0f}")
    print(f"  Horizon:           {config.horizon_years} years, {config.n_paths:,} paths")
    print(f"  Equity:            {assumptions.equity_mean:.1%} mean / "
          f"{assumptions.equity_volatility:.1%} vol")
    print(f"  Bonds:             {assumptions.bond_mean:.1%} mean / "
          f"{assumptions.bond_volatility:.1%} vol")
    print(f"  Allocation:        {assumptions.equity_weight:.0%} equity / "
          f"{1 - assumptions.equity_weight:.0%} bonds (constant)")
    print(f"  Inflation:         {assumptions.inflation_mean:.1%} (constant)")

    print("\n--- Strategy 1: Classic 4% rule (fixed-real) ---")
    strategy = FixedRealWithdrawal(initial_rate=0.04)
    output = simulate_retirement(config, assumptions, strategy)
    result = summarize(output)
    print(f"  {result.summary_line()}")
    if len(result.depletion_years) > 0:
        print(
            f"  Among paths that depleted: median depletion year = "
            f"{result.depletion_years.mean():.1f}"
        )

    print("\n--- Strategy 2: Guardrails (Guyton-Klinger-style) ---")
    guardrails = GuardrailsWithdrawal(initial_rate=0.05)
    guardrails_output = simulate_retirement(config, assumptions, guardrails)
    guardrails_result = summarize(guardrails_output)
    print(f"  {guardrails_result.summary_line()}")
    print("  (Started at a higher 5% rate but cuts withdrawals when the")
    print("   effective rate drifts too high -- trades rigidity for a")
    print("   higher initial income and dynamic downside protection.)")

    print("\n--- Safe-withdrawal-rate solver: what rate hits 90% success? ---")
    safe = find_safe_withdrawal_rate(config, assumptions, target_success_probability=0.90)
    print(
        f"  Solved rate: {safe.rate:.2%} (achieved {safe.achieved_success_probability:.1%} "
        f"success, target 90%, {safe.iterations} bisection iterations)"
    )
    print(
        f"  At ${config.initial_balance:,.0f}, that's a first-year withdrawal of "
        f"${safe.rate * config.initial_balance:,.0f}."
    )

    print("\nSee README.md 'The model and its assumptions' before drawing any")
    print("conclusions from these numbers about your own retirement.")


if __name__ == "__main__":
    main()
