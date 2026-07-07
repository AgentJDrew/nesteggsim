"""Sequence-of-returns risk, made concrete.

Takes one small set of five annual returns and runs it against a fixed
withdrawal schedule twice: once in its original order, once reversed. Both
runs share the exact same returns (same mean, same volatility, same
multiset) -- the only thing that differs is which year the -35% crash
happens in. The retiree who hits the crash in year 1, while still
withdrawing from a large balance, ends up meaningfully worse off than the
retiree who hits the same crash in year 5, even though "the market" did the
same thing to both of them on average.

Run with: python examples/sequence_of_returns_risk.py
"""

from __future__ import annotations

import numpy as np

from nesteggsim import FixedNominalWithdrawal, reverse_sequence_comparison


def main() -> None:
    print("=" * 72)
    print("nesteggsim -- sequence-of-returns risk demonstration")
    print("=" * 72)

    returns = np.array([-0.35, 0.18, 0.14, 0.11, 0.09])
    initial_balance = 1_000_000.0
    withdrawal_rate = 0.06

    print(f"\nReturn sequence (same SET, different ORDER below): {returns.tolist()}")
    print(f"Arithmetic mean: {returns.mean():.2%} -- identical either way, by construction.")
    print(f"Starting balance: ${initial_balance:,.0f}")
    print(f"Withdrawal: fixed nominal {withdrawal_rate:.0%} of the starting balance per year")

    strategy = FixedNominalWithdrawal(initial_rate=withdrawal_rate)
    comparison = reverse_sequence_comparison(initial_balance, returns, strategy)

    print("\n--- Forward order (crash in year 1) ---")
    print(f"  Years: {returns.tolist()}")
    print(f"  Terminal balance: ${comparison.forward_terminal_balance:,.0f}")

    print("\n--- Reversed order (crash in year 5) ---")
    print(f"  Years: {returns[::-1].tolist()}")
    print(f"  Terminal balance: ${comparison.reversed_terminal_balance:,.0f}")

    diff = comparison.difference()
    if comparison.reversed_terminal_balance:
        pct_diff = diff / comparison.reversed_terminal_balance * 100
    else:
        pct_diff = float("nan")
    print(
        f"\nDifference: ${diff:,.0f} ({pct_diff:+.1f}% relative to the "
        "crash-in-year-5 outcome)"
    )
    print(
        "\nSame mean return. Same volatility. Same multiset of returns. The\n"
        "ONLY difference is which year the crash landed in -- and because a\n"
        "retiree withdraws money every year regardless of what the market just\n"
        "did, an early crash permanently shrinks the base that all future\n"
        "growth compounds on. This is why 'average return' alone is not a\n"
        "safe way to reason about retirement withdrawals -- see README.md's\n"
        "'The model and its assumptions' section."
    )


if __name__ == "__main__":
    main()
