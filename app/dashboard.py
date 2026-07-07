"""nesteggsim interactive dashboard (Streamlit + Plotly).

An optional visual front-end for the numpy-only ``nesteggsim`` library. Change
the inputs in the sidebar and watch the wealth fan chart, success probability,
terminal-balance histogram, and sequence-of-returns comparison update live.

Run with:
    pip install -e ".[app]"
    streamlit run app/dashboard.py

NOT FINANCIAL ADVICE -- this is an educational modeling tool. Every number is
entirely a function of the assumptions you enter (garbage in, garbage out).
"""

from __future__ import annotations

import numpy as np
import streamlit as st

import figures  # local module (app/figures.py); testable without Streamlit
from nesteggsim import (
    FixedNominalWithdrawal,
    FixedPercentageWithdrawal,
    FixedRealWithdrawal,
    GuardrailsWithdrawal,
    MarketAssumptions,
    SimulationConfig,
    blend_returns,
    block_bootstrap_paths,
    find_safe_withdrawal_rate,
    glide_path_weights,
    reverse_sequence_comparison,
    simulate_retirement,
    summarize,
)

st.set_page_config(
    page_title="nesteggsim -- retirement Monte Carlo",
    page_icon="\U0001F423",  # hatching chick -- nest egg
    layout="wide",
)


# --- sidebar inputs ----------------------------------------------------------
def sidebar_inputs() -> dict:
    st.sidebar.title("\U0001F423 nesteggsim")
    st.sidebar.caption("Retirement Monte Carlo simulator")
    st.sidebar.divider()

    st.sidebar.subheader("Portfolio")
    initial_balance = st.sidebar.number_input(
        "Starting balance ($)", min_value=0, value=1_000_000, step=50_000, format="%d"
    )
    horizon_years = st.sidebar.slider("Horizon (years)", 5, 60, 30)
    n_paths = st.sidebar.select_slider(
        "Simulated paths", options=[1_000, 2_000, 5_000, 10_000, 20_000], value=10_000
    )

    st.sidebar.divider()
    st.sidebar.subheader("Withdrawal strategy")
    strategy_name = st.sidebar.selectbox(
        "Strategy",
        [
            "Fixed real (4% rule)",
            "Fixed nominal",
            "Fixed % of balance",
            "Guardrails (Guyton-Klinger)",
        ],
    )
    if strategy_name == "Fixed % of balance":
        withdrawal_rate = (
            st.sidebar.slider("Withdrawal rate (%/yr)", 1.0, 12.0, 4.0, 0.1) / 100.0
        )
    else:
        withdrawal_rate = (
            st.sidebar.slider("Initial withdrawal rate (%/yr)", 1.0, 10.0, 4.0, 0.1) / 100.0
        )

    st.sidebar.divider()
    st.sidebar.subheader("Return model")
    return_model = st.sidebar.radio(
        "Model", ["i.i.d. lognormal", "Block bootstrap (historical)"], horizontal=False
    )
    equity_mean = st.sidebar.slider("Equity mean return (%/yr)", 0.0, 15.0, 10.0, 0.5) / 100.0
    equity_vol = st.sidebar.slider("Equity volatility (%/yr)", 1.0, 35.0, 18.0, 0.5) / 100.0
    bond_mean = st.sidebar.slider("Bond mean return (%/yr)", 0.0, 10.0, 5.0, 0.5) / 100.0
    bond_vol = st.sidebar.slider("Bond volatility (%/yr)", 0.5, 15.0, 6.0, 0.5) / 100.0
    inflation_mean = st.sidebar.slider("Inflation (%/yr)", 0.0, 8.0, 3.0, 0.5) / 100.0

    st.sidebar.divider()
    st.sidebar.subheader("Allocation")
    use_glide = st.sidebar.checkbox("Use declining-equity glide path", value=False)
    if use_glide:
        start_equity = st.sidebar.slider("Starting equity weight (%)", 0, 100, 70) / 100.0
        end_equity = st.sidebar.slider("Ending equity weight (%)", 0, 100, 30) / 100.0
        equity_weight = None
    else:
        equity_weight = st.sidebar.slider("Equity weight (%)", 0, 100, 60) / 100.0
        start_equity = end_equity = None

    return {
        "initial_balance": float(initial_balance),
        "horizon_years": int(horizon_years),
        "n_paths": int(n_paths),
        "strategy_name": strategy_name,
        "withdrawal_rate": withdrawal_rate,
        "return_model": return_model,
        "equity_mean": equity_mean,
        "equity_vol": equity_vol,
        "bond_mean": bond_mean,
        "bond_vol": bond_vol,
        "inflation_mean": inflation_mean,
        "use_glide": use_glide,
        "equity_weight": equity_weight,
        "start_equity": start_equity,
        "end_equity": end_equity,
    }


def build_strategy(name: str, rate: float):
    if name == "Fixed real (4% rule)":
        return FixedRealWithdrawal(initial_rate=rate)
    if name == "Fixed nominal":
        return FixedNominalWithdrawal(initial_rate=rate)
    if name == "Fixed % of balance":
        return FixedPercentageWithdrawal(rate=rate)
    return GuardrailsWithdrawal(initial_rate=rate)


def make_assumptions(inp: dict) -> MarketAssumptions:
    return MarketAssumptions(
        equity_mean=inp["equity_mean"],
        equity_volatility=inp["equity_vol"],
        bond_mean=inp["bond_mean"],
        bond_volatility=inp["bond_vol"],
        equity_weight=inp["equity_weight"] if inp["equity_weight"] is not None else 0.6,
        start_equity_weight=inp["start_equity"],
        end_equity_weight=inp["end_equity"],
        inflation_mean=inp["inflation_mean"],
    )


@st.cache_data(show_spinner=False)
def run_simulation(inp: dict) -> tuple:
    """Run the sim and return (output, result). Cached on the inputs dict so
    the page only recomputes when an input actually changes.
    """
    config = SimulationConfig(
        initial_balance=inp["initial_balance"],
        horizon_years=inp["horizon_years"],
        n_paths=inp["n_paths"],
        periods_per_year=1,
        seed=2026,
    )
    assumptions = make_assumptions(inp)
    strategy = build_strategy(inp["strategy_name"], inp["withdrawal_rate"])

    portfolio_returns = None
    if inp["return_model"].startswith("Block bootstrap"):
        # Build a synthetic-but-plausible historical monthly-ish annual series
        # from the chosen means/vols, then block-bootstrap it. In a real
        # deployment you'd feed an actual return history here.
        rng = np.random.default_rng(2026)
        hist_equity = rng.normal(inp["equity_mean"], inp["equity_vol"], size=120)
        hist_bond = rng.normal(inp["bond_mean"], inp["bond_vol"], size=120)
        eq_paths = block_bootstrap_paths(
            config.n_paths, config.n_periods, hist_equity, block_size=5, rng=rng
        )
        bd_paths = block_bootstrap_paths(
            config.n_paths, config.n_periods, hist_bond, block_size=5, rng=rng
        )
        if inp["use_glide"]:
            weights = glide_path_weights(
                config.n_periods,
                start_equity_weight=inp["start_equity"],
                end_equity_weight=inp["end_equity"],
            )
        else:
            weights = inp["equity_weight"]
        portfolio_returns = blend_returns(eq_paths, bd_paths, weights)

    output = simulate_retirement(config, assumptions, strategy, portfolio_returns=portfolio_returns)
    result = summarize(output)
    return output, result


def main() -> None:
    inp = sidebar_inputs()
    output, result = run_simulation(inp)

    # --- header ---
    st.title("Retirement Monte Carlo, done honestly")
    st.markdown(
        "Simulate thousands of possible retirements and read the numbers that matter: "
        "**probability of success**, the **range of outcomes**, and **sequence-of-returns risk**. "
        "Every result below is entirely a function of the assumptions in the sidebar."
    )
    st.info(
        "**Not financial advice.** This is an educational modeling tool. Results depend "
        "entirely on the return, volatility, and inflation assumptions you choose "
        "(garbage in, garbage out).",
        icon="\u26a0\ufe0f",
    )

    # --- metric cards ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Success probability", f"{result.success_probability:.1%}")
    c2.metric("Median terminal balance", f"${result.terminal_percentiles[50]:,.0f}")
    c3.metric("10th percentile (downside)", f"${result.terminal_percentiles[10]:,.0f}")
    c4.metric("90th percentile (upside)", f"${result.terminal_percentiles[90]:,.0f}")

    st.divider()

    # --- fan chart (the star) ---
    st.plotly_chart(figures.wealth_fan_chart(output), width='stretch')

    # --- gauge + histogram side by side ---
    left, right = st.columns([1, 2])
    with left:
        st.plotly_chart(figures.success_gauge(result), width='stretch')
        with st.container(border=True):
            depleted = len(result.depletion_years)
            if depleted > 0:
                st.markdown(
                    f"**{depleted:,}** of **{inp['n_paths']:,}** paths depleted before "
                    f"year {inp['horizon_years']}. Among those, the average depletion "
                    f"happened around year **{result.depletion_years.mean():.0f}**."
                )
            else:
                st.markdown(
                    f"**No paths depleted** across all {inp['n_paths']:,} simulations "
                    "under these assumptions."
                )
    with right:
        st.plotly_chart(figures.terminal_histogram(result), width='stretch')

    st.divider()

    # --- safe withdrawal solver ---
    st.subheader("Safe-withdrawal-rate solver")
    st.caption(
        "The highest initial fixed-real withdrawal rate that still hits a target success "
        "probability, found by bisection directly over this simulator."
    )
    sc1, sc2 = st.columns([1, 2])
    with sc1:
        target = st.slider("Target success probability", 0.50, 0.99, 0.90, 0.01)
    try:
        assumptions = make_assumptions(inp)
        solver_config = SimulationConfig(
            initial_balance=inp["initial_balance"],
            horizon_years=inp["horizon_years"],
            n_paths=min(inp["n_paths"], 5_000),
            seed=2026,
        )
        safe = find_safe_withdrawal_rate(
            solver_config, assumptions, target_success_probability=target
        )
        with sc2:
            m1, m2 = st.columns(2)
            m1.metric("Safe initial rate", f"{safe.rate:.2%}")
            m2.metric(
                "First-year withdrawal",
                f"${safe.rate * inp['initial_balance']:,.0f}",
            )
            st.caption(
                f"Achieved {safe.achieved_success_probability:.1%} success "
                f"(target {target:.0%}) in {safe.iterations} bisection iterations."
            )
    except Exception as exc:  # noqa: BLE001 -- surface solver bracket issues gracefully
        with sc2:
            st.warning(
                f"Solver could not bracket the target under these assumptions: {exc}"
            )

    st.divider()

    # --- sequence-of-returns risk ---
    st.subheader("Sequence-of-returns risk")
    st.caption(
        "The same set of returns, in a different order, produces a different outcome once "
        "you are withdrawing money. Below: an identical 5-year return set with the crash "
        "in year 1 (forward) versus year 5 (reversed) -- same mean, same volatility."
    )
    seq_returns = np.array([-0.35, 0.18, 0.14, 0.11, 0.09])
    seq_strategy = FixedNominalWithdrawal(initial_rate=0.06)
    comparison = reverse_sequence_comparison(
        inp["initial_balance"], seq_returns, seq_strategy
    )
    q1, q2, q3 = st.columns(3)
    q1.metric("Crash in year 1", f"${comparison.forward_terminal_balance:,.0f}")
    q2.metric("Crash in year 5", f"${comparison.reversed_terminal_balance:,.0f}")
    q3.metric(
        "Difference",
        f"${abs(comparison.difference()):,.0f}",
        delta=f"{comparison.difference() / comparison.reversed_terminal_balance:.1%}",
    )
    st.plotly_chart(figures.sequence_comparison_chart(comparison), width='stretch')

    st.divider()
    st.caption(
        "Built on [nesteggsim](https://github.com/AgentJDrew/nesteggsim) -- a numpy-only "
        "Monte Carlo retirement library. Dashboard is an optional extra; the core library "
        "has no Streamlit/Plotly dependency. Not financial advice."
    )


if __name__ == "__main__":
    main()
