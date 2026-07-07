# nesteggsim

[![CI](https://github.com/AgentJDrew/nesteggsim/actions/workflows/ci.yml/badge.svg)](https://github.com/AgentJDrew/nesteggsim/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-py.typed-brightgreen)](src/nesteggsim/py.typed)

A rigorous, honest Monte Carlo retirement / decumulation simulator. Simulate thousands of
possible retirements, apply real withdrawal strategies (the classic 4% rule, guardrails, and
more), and read out the numbers that actually matter: probability of success, terminal-balance
percentiles, and -- the thing most retirement calculators quietly ignore -- **sequence-of-returns
risk**, made concrete and reproducible instead of hand-waved.

> ## NOT FINANCIAL ADVICE
>
> **This is an educational modeling tool, not financial, investment, tax, or retirement advice.**
> It does not know your goals, your risk tolerance, your tax situation, your Social Security
> timing, your health, or anything else about you. Every number this package produces is
> **entirely a function of the return, volatility, inflation, and allocation assumptions you feed
> it** -- garbage in, garbage out, and there is no way around that for *any* Monte Carlo retirement
> tool, including the expensive ones. Nothing here is a substitute for working with a qualified,
> licensed financial professional who knows your actual situation. The author holds a Series 65
> license and built this specifically because the assumption-sensitivity problem is under-discussed
> in consumer-facing retirement calculators -- see [Honesty by design](#honesty-by-design) below.

## Why this exists

Retirement calculators are everywhere, and most of them share the same two flaws: they hide
their assumptions behind a single "safe withdrawal rate" number, and they run each simulated year
as an independent coin flip -- silently discarding the fact that a bad decade at the *start* of
retirement is far more dangerous than the same bad decade arriving later. This package does
neither. It surfaces the assumptions with every result, and it treats the *order* of returns as a
first-class citizen, not an afterthought.

- **Series 65-relevant differentiator:** built by someone who holds the credential that governs
  giving investment advice for compensation, specifically to demonstrate the numerical rigor
  (not just the UI polish) that separates a real risk model from a marketing calculator.
- **Sequence-of-returns risk is provable, not asserted.** `reverse_sequence_comparison` runs the
  *identical multiset* of returns forward and backward against the same withdrawal strategy and
  shows you two different terminal balances -- same mean, same volatility, different outcome. See
  the [demo](#sequence-of-returns-risk-the-part-most-calculators-skip) below.
- **Two return models, not one.** Most i.i.d.-normal Monte Carlo tools understate fat tails and
  ignore autocorrelation. This package also supports block-bootstrap resampling of a real
  historical return series, which preserves both.
- **Optional interactive dashboard.** A Streamlit + Plotly front-end ([`app/`](app/)) turns the
  library into a live tool -- drag the sidebar sliders and watch a wealth **fan chart**, a
  success-probability gauge, a terminal-balance histogram, and the sequence-risk comparison all
  update. The core library stays numpy-only; the dashboard is a separate optional extra.

## Live demo

The dashboard is a self-contained Streamlit app that imports `nesteggsim`. Run it locally:

```bash
pip install -e ".[app]"       # installs streamlit + plotly on top of the core lib
streamlit run app/dashboard.py
```

**One-click deploy:** point [Streamlit Community Cloud](https://share.streamlit.io) at a fork of
this repo with `app/dashboard.py` as the entry point (it reads `app/requirements.txt`
automatically) and it deploys for free -- no server to manage.

**What you see:** a wide dark dashboard (custom emerald-on-charcoal theme, not default-Streamlit
gray) with a sidebar of inputs (starting balance, withdrawal strategy + rate, horizon, return
model i.i.d.-vs-bootstrap with mean/vol, allocation / glide path). Up top, four `st.metric`
cards -- success probability, and the 10th / 50th / 90th terminal-balance percentiles. The
centerpiece is the **percentile fan chart** of simulated wealth (median line + translucent
10-90 and 25-75 bands). Below it, a Plotly **success gauge** and a **terminal-balance
histogram** side by side, then the **safe-withdrawal-rate solver** (move the target slider,
read the solved rate), and finally the **sequence-of-returns comparison** (crash-in-year-1 vs
crash-in-year-5, same returns, side-by-side wealth curves). Everything recomputes as you change
inputs.

## Quickstart

```bash
pip install -e ".[dev]"   # from a clone; not yet published to PyPI
```

```python
from nesteggsim import (
    FixedRealWithdrawal,
    MarketAssumptions,
    SimulationConfig,
    simulate_retirement,
    summarize,
)

config = SimulationConfig(
    initial_balance=1_000_000.0,
    horizon_years=30,
    n_paths=20_000,
    seed=2026,               # reproducible: same seed -> identical results
)
assumptions = MarketAssumptions(
    equity_mean=0.10, equity_volatility=0.18,   # per-period arithmetic mean / vol
    bond_mean=0.05, bond_volatility=0.06,
    equity_weight=0.6,                          # 60/40 static allocation
    inflation_mean=0.03,
)
strategy = FixedRealWithdrawal(initial_rate=0.04)  # the classic "4% rule"

output = simulate_retirement(config, assumptions, strategy)
result = summarize(output)

print(result.summary_line())
# success=91.2% over 30y (20,000 paths) | terminal balance: p10=$99,412, p50=$2,915,919, p90=$8,808,375
```

Every `SimulationResult` carries the `MarketAssumptions` and `SimulationConfig` that produced it
(`result.assumptions`, `result.config`) -- a success probability is never separated from the
inputs behind it.

Run the full examples for more:

```bash
python examples/retirement_scenario.py        # full scenario: 4% rule, guardrails, solver
python examples/sequence_of_returns_risk.py    # the sequence-risk proof, standalone
```

## Sequence-of-returns risk: the part most calculators skip

Two portfolios experience **the exact same five annual returns** -- same mean, same volatility,
same multiset -- with the only difference being *which year the crash lands in*. Both are drawing
a fixed nominal withdrawal every year.

```python
import numpy as np
from nesteggsim import FixedNominalWithdrawal, reverse_sequence_comparison

returns = np.array([-0.35, 0.18, 0.14, 0.11, 0.09])   # crash in year 1
strategy = FixedNominalWithdrawal(initial_rate=0.06)

comparison = reverse_sequence_comparison(1_000_000.0, returns, strategy)

print(comparison.forward_terminal_balance)    # $679,508  (crash in year 1)
print(comparison.reversed_terminal_balance)   # $802,196  (crash in year 5)
print(comparison.mean_return)                 # 3.40% -- identical either way, by construction
```

**Same mean return. Same volatility. Same multiset of returns.** The retiree who hits the crash
in year 1 -- while still withdrawing from a large, not-yet-depleted balance -- ends up **15%
worse off** than the retiree who hits the identical crash in year 5, purely because withdrawals
keep draining the account regardless of what the market just did. This is a *mechanical*
consequence of withdrawing money while a return sequence plays out, not a subtle statistical
artifact -- and `tests/test_sequence_risk.py` proves the flip side too: with **zero**
withdrawals, order stops mattering completely, because `(1+r1)*(1+r2)*...` is commutative.

## Safe-withdrawal-rate solver

"What withdrawal rate gives me a 90% chance of not running out of money?" -- solved by bisection
directly over the simulator, not looked up from a static table:

```python
from nesteggsim import find_safe_withdrawal_rate

result = find_safe_withdrawal_rate(
    config, assumptions, target_success_probability=0.90
)
print(f"{result.rate:.2%} achieves {result.achieved_success_probability:.1%} success")
# 4.06% achieves 90.4% success
```

Swap in a different `strategy_factory` (e.g. `GuardrailsWithdrawal`) to solve for the safe rate
under a dynamic strategy instead of the rigid 4% rule.

## The model and its assumptions

**Order of operations, every period:** the portfolio earns this period's blended return on the
start-of-period balance, then the withdrawal strategy computes an amount given the post-return
balance and cumulative inflation, then the withdrawal is subtracted and floored at zero, then a
depleted account stays at zero for the rest of the horizon. This is the standard convention used
by Bengen (1994) and the Trinity Study.

**Two return models:**

| Model | Function | Captures | Misses |
|---|---|---|---|
| i.i.d. lognormal | `iid_normal_paths` | Simple, fast, matches a quoted mean/vol exactly | Fat tails, autocorrelation, volatility clustering |
| Block bootstrap | `block_bootstrap_paths` | Fat tails, autocorrelation, the real empirical shape of a historical series | Only as good as the historical sample you feed it; still assumes the future resembles the past |

**Withdrawal strategies:**

- `FixedRealWithdrawal` -- the classic 4% rule: inflation-adjusted, same purchasing power every
  year regardless of portfolio performance.
- `FixedNominalWithdrawal` -- same dollar amount every year, never inflation-adjusted (purchasing
  power erodes; useful as a contrast case).
- `FixedPercentageWithdrawal` -- a fixed % of the *current* balance every year. Income varies with
  markets, but the account **mathematically cannot be driven to exactly zero** by the withdrawal
  itself (see `tests/test_acceptance.py::TestCriterionEFixedPercentageNeverDepletes`).
- `GuardrailsWithdrawal` -- a simplified Guyton-Klinger rule: tracks the effective withdrawal rate
  and cuts/raises the withdrawal when it drifts outside configurable bands, instead of rigidly
  tracking inflation forever.

**Allocation:** constant stock/bond mix, or a linear glide path (`start_equity_weight` /
`end_equity_weight` in `MarketAssumptions`) that declines (or rises) over the horizon.

**Inflation:** constant, or stochastic (i.i.d. normal shocks per path per period via
`inflation_volatility`).

### Honesty by design

**The exact same 4%/30-year scenario produces very different answers depending on the return
means you supply -- and that gap is the whole point, not a caveat to skim.** Run it yourself:

| Assumption set | Equity mean/vol | Bond mean/vol | 4%/30yr success |
|---|---|---|---|
| Long-run historical (Ibbotson/SBBI-style) | 10% / 18% | 5% / 6% | **~92%** -- in the classic Trinity Study ballpark |
| Modest forward-looking (e.g. some current capital-market-assumption estimates) | 7% / 15% | 3% / 5% | **~65-70%** -- the same "4% rule" is materially riskier |

Nobody can tell you which of these -- or any other assumption set -- is "right" for the next 30
years, and neither can this package. What it *can* do is make that sensitivity directly
reproducible with two lines of code, instead of hiding it behind one hardcoded "safe" number. If a
retirement tool shows you a single success probability without also showing you the assumptions
that produced it, ask what it's hiding.

## Validation

`tests/test_acceptance.py` names each acceptance criterion explicitly as its own test class:

- **Determinism** -- the same seed reproduces bit-for-bit identical results (`TestCriterionADeterminismWithFixedSeed`).
- **Monotonicity** -- success probability is non-increasing as the withdrawal rate rises, holding
  everything else fixed (`TestCriterionBMonotonicity`).
- **Classic 4%/30yr ballpark** -- under long-run historical-style assumptions (10%/18% equity,
  5%/6% bonds), the 4% rule clears at least 85% success, consistent with the historical Trinity
  Study figure (`TestCriterionCClassicFourPercentBallpark`).
- **Sequence-of-returns risk** -- identical return *set*, reversed *order*, different terminal
  balance, proven directly (`TestCriterionDSequenceOfReturnsRisk`).
- **Fixed-percentage never fully depletes** -- even under harsh negative-return assumptions across
  1,000+ paths and a 40-year horizon (`TestCriterionEFixedPercentageNeverDepletes`).
- **Safe-withdrawal solver hits its target** -- the bisected rate's achieved success probability is
  within the stated tolerance of the target (`TestCriterionFSafeWithdrawalSolverHitsTarget`).
- **Zero withdrawal just compounds** -- matches manual `(1+r)` compounding to floating-point
  precision, proving no hidden costs or fees (`TestCriterionGZeroWithdrawalJustCompounds`).

Plus 100+ additional unit tests across every module (input validation, edge cases, glide paths,
stochastic inflation, guardrail cut/raise mechanics, block-bootstrap structure) and a dashboard
smoke test that builds every Plotly figure and serializes it to JSON (what Streamlit does under
the hood). **130 tests, 100% core statement coverage, ruff clean, zero bandit findings.**

## Install

```bash
git clone https://github.com/AgentJDrew/nesteggsim.git
cd nesteggsim
python -m venv .venv
.venv/Scripts/activate   # or `source .venv/bin/activate` on macOS/Linux
pip install -e ".[dev]"    # core + test tooling
pytest
```

Requires Python 3.10+. **Core dependency: NumPy only.** Optional extras:

- `pip install -e ".[pandas]"` -- pandas, for passing a return series as a DataFrame/Series.
- `pip install -e ".[app]"` -- streamlit + plotly, for the interactive dashboard. These are
  **never** core dependencies; the library itself imports neither.

## API surface

```
nesteggsim.returns       iid_normal_paths, block_bootstrap_paths, glide_path_weights, blend_returns
nesteggsim.withdrawal    FixedRealWithdrawal, FixedNominalWithdrawal, FixedPercentageWithdrawal, GuardrailsWithdrawal
nesteggsim.simulate      MarketAssumptions, SimulationConfig, simulate_retirement
nesteggsim.metrics       SimulationResult, summarize
nesteggsim.solver        find_safe_withdrawal_rate, SafeWithdrawalResult
nesteggsim.sequence_risk reverse_sequence_comparison, SequenceComparisonResult
nesteggsim.errors        NestEggError, ConfigurationError, SolverError
```

Every input is validated at construction time with a clear, specific error: negative balances,
non-positive horizons, out-of-range allocation weights, a success target outside `(0, 1)`, and
more all raise `ConfigurationError` (a `ValueError` subclass) with a message naming the exact bad
value. Fully type-hinted, ships `py.typed`.

## References

- Bengen, W. P. (1994). ["Determining Withdrawal Rates Using Historical Data."](https://www.retailinvestor.org/pdf/Bengen1.pdf)
  *Journal of Financial Planning*, 7(4), 171-180. The original "4% rule" paper.
- Cooley, P. L., Hubbard, C. M., & Walz, D. T. (1998). "Retirement Savings: Choosing a Withdrawal
  Rate That Is Sustainable." *AAII Journal*, 20(2), 16-21. The "Trinity Study."
- Guyton, J. T., & Klinger, W. J. (2006). "Decision Rules and Maximum Initial Withdrawal Rates."
  *Journal of Financial Planning*, 19(3), 48-58. Basis for `GuardrailsWithdrawal`.
- Politis, D. N., & Romano, J. P. (1994). "The Stationary Bootstrap." *Journal of the American
  Statistical Association*, 89(428), 1303-1313. Statistical basis for block resampling.
- Kitces, M. (2014). ["Sequence Of Return Risk."](https://www.kitces.com/blog/sequence-of-return-risk-during-the-danger-zone-when-market-crashes-and-portfolio-longevity-collide/)
  Accessible treatment of why return order matters for retirees specifically.

## License

MIT -- see [LICENSE](LICENSE). Copyright (c) 2026 Andrew Lazzeroni.
