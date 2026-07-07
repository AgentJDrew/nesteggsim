"""Tests for nesteggsim.returns."""

from __future__ import annotations

import numpy as np
import pytest

from nesteggsim.errors import ConfigurationError
from nesteggsim.returns import (
    blend_returns,
    block_bootstrap_paths,
    glide_path_weights,
    iid_normal_paths,
)


class TestIidNormalPaths:
    def test_shape(self):
        rng = np.random.default_rng(0)
        paths = iid_normal_paths(100, 30, mean=0.07, volatility=0.15, rng=rng)
        assert paths.shape == (100, 30)

    def test_deterministic_with_fixed_seed(self):
        paths_a = iid_normal_paths(50, 10, mean=0.07, volatility=0.15, rng=np.random.default_rng(7))
        paths_b = iid_normal_paths(50, 10, mean=0.07, volatility=0.15, rng=np.random.default_rng(7))
        np.testing.assert_array_equal(paths_a, paths_b)

    def test_different_seeds_differ(self):
        paths_a = iid_normal_paths(50, 10, mean=0.07, volatility=0.15, rng=np.random.default_rng(1))
        paths_b = iid_normal_paths(50, 10, mean=0.07, volatility=0.15, rng=np.random.default_rng(2))
        assert not np.array_equal(paths_a, paths_b)

    def test_sample_mean_converges_to_target(self):
        rng = np.random.default_rng(3)
        paths = iid_normal_paths(200_000, 1, mean=0.08, volatility=0.20, rng=rng)
        # E[1 + r] is matched exactly by construction; large N converges the
        # sample mean tightly. Loose tolerance keeps this test fast and non-flaky.
        assert paths.mean() == pytest.approx(0.08, abs=0.01)

    def test_zero_volatility_is_deterministic(self):
        rng = np.random.default_rng(0)
        paths = iid_normal_paths(10, 5, mean=0.05, volatility=0.0, rng=rng)
        np.testing.assert_array_equal(paths, np.full((10, 5), 0.05))

    def test_no_negative_hundred_percent_returns(self):
        # Lognormal by construction cannot produce 1+r <= 0.
        rng = np.random.default_rng(4)
        paths = iid_normal_paths(10_000, 5, mean=0.05, volatility=0.60, rng=rng)
        assert np.all(paths > -1.0)

    @pytest.mark.parametrize("n_paths", [0, -1])
    def test_rejects_non_positive_n_paths(self, n_paths):
        with pytest.raises(ConfigurationError, match="n_paths"):
            iid_normal_paths(n_paths, 10, mean=0.07, volatility=0.15, rng=np.random.default_rng(0))

    @pytest.mark.parametrize("n_periods", [0, -5])
    def test_rejects_non_positive_n_periods(self, n_periods):
        with pytest.raises(ConfigurationError, match="n_periods"):
            iid_normal_paths(
                10, n_periods, mean=0.07, volatility=0.15, rng=np.random.default_rng(0)
            )

    def test_rejects_negative_volatility(self):
        with pytest.raises(ConfigurationError, match="volatility"):
            iid_normal_paths(10, 10, mean=0.07, volatility=-0.1, rng=np.random.default_rng(0))

    def test_rejects_mean_at_or_below_negative_one(self):
        with pytest.raises(ConfigurationError, match="mean"):
            iid_normal_paths(10, 10, mean=-1.0, volatility=0.1, rng=np.random.default_rng(0))


class TestBlockBootstrapPaths:
    def test_shape(self):
        rng = np.random.default_rng(0)
        hist = np.array([0.1, -0.05, 0.2, 0.03, -0.15, 0.08, 0.12, -0.02, 0.25, 0.01])
        paths = block_bootstrap_paths(20, 30, hist, block_size=3, rng=rng)
        assert paths.shape == (20, 30)

    def test_deterministic_with_fixed_seed(self):
        hist = np.array([0.1, -0.05, 0.2, 0.03, -0.15, 0.08])
        a = block_bootstrap_paths(10, 15, hist, block_size=2, rng=np.random.default_rng(5))
        b = block_bootstrap_paths(10, 15, hist, block_size=2, rng=np.random.default_rng(5))
        np.testing.assert_array_equal(a, b)

    def test_all_values_drawn_from_historical_series(self):
        rng = np.random.default_rng(9)
        hist = np.array([0.11, -0.22, 0.33, -0.44, 0.55])
        paths = block_bootstrap_paths(50, 40, hist, block_size=2, rng=rng)
        assert np.all(np.isin(paths, hist))

    def test_block_structure_preserved(self):
        # With block_size == len(hist), every path period-0 must be some
        # rotation of the full historical series; consecutive values within
        # a block must appear consecutively (allowing wraparound) in hist.
        rng = np.random.default_rng(11)
        hist = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        paths = block_bootstrap_paths(30, 5, hist, block_size=5, rng=rng)
        hist_doubled = np.concatenate([hist, hist])
        for row in paths:
            row_str = ",".join(str(v) for v in row)
            assert row_str in ",".join(str(v) for v in hist_doubled)

    def test_truncates_to_exact_n_periods(self):
        rng = np.random.default_rng(2)
        hist = np.array([0.1, 0.2, 0.3, 0.4])
        paths = block_bootstrap_paths(5, 7, hist, block_size=3, rng=rng)
        assert paths.shape[1] == 7

    def test_rejects_empty_historical_returns(self):
        with pytest.raises(ConfigurationError, match="historical_returns"):
            block_bootstrap_paths(
                5, 10, np.array([]), block_size=1, rng=np.random.default_rng(0)
            )

    @pytest.mark.parametrize("n_paths", [0, -3])
    def test_rejects_non_positive_n_paths(self, n_paths):
        hist = np.array([0.1, 0.2, 0.3])
        with pytest.raises(ConfigurationError, match="n_paths"):
            block_bootstrap_paths(n_paths, 10, hist, block_size=1, rng=np.random.default_rng(0))

    @pytest.mark.parametrize("n_periods", [0, -7])
    def test_rejects_non_positive_n_periods(self, n_periods):
        hist = np.array([0.1, 0.2, 0.3])
        with pytest.raises(ConfigurationError, match="n_periods"):
            block_bootstrap_paths(5, n_periods, hist, block_size=1, rng=np.random.default_rng(0))

    def test_rejects_block_size_larger_than_history(self):
        hist = np.array([0.1, 0.2, 0.3])
        with pytest.raises(ConfigurationError, match="block_size"):
            block_bootstrap_paths(5, 10, hist, block_size=10, rng=np.random.default_rng(0))

    def test_rejects_non_positive_block_size(self):
        hist = np.array([0.1, 0.2, 0.3])
        with pytest.raises(ConfigurationError, match="block_size"):
            block_bootstrap_paths(5, 10, hist, block_size=0, rng=np.random.default_rng(0))


class TestGlidePathWeights:
    def test_linear_interpolation(self):
        weights = glide_path_weights(5, start_equity_weight=0.8, end_equity_weight=0.4)
        np.testing.assert_allclose(weights, [0.8, 0.7, 0.6, 0.5, 0.4])

    def test_single_period_uses_start_weight(self):
        weights = glide_path_weights(1, start_equity_weight=0.8, end_equity_weight=0.4)
        np.testing.assert_allclose(weights, [0.8])

    def test_rejects_non_positive_periods(self):
        with pytest.raises(ConfigurationError, match="n_periods"):
            glide_path_weights(0, start_equity_weight=0.8, end_equity_weight=0.4)

    @pytest.mark.parametrize("bad_weight", [-0.1, 1.1])
    def test_rejects_out_of_range_weights(self, bad_weight):
        with pytest.raises(ConfigurationError):
            glide_path_weights(10, start_equity_weight=bad_weight, end_equity_weight=0.4)


class TestBlendReturns:
    def test_scalar_weight_blend(self):
        equity = np.array([[0.10, 0.20], [0.05, -0.10]])
        bonds = np.array([[0.02, 0.03], [0.01, 0.02]])
        blended = blend_returns(equity, bonds, 0.6)
        expected = equity * 0.6 + bonds * 0.4
        np.testing.assert_allclose(blended, expected)

    def test_time_varying_weight_blend(self):
        equity = np.ones((3, 2)) * 0.10
        bonds = np.ones((3, 2)) * 0.02
        weights = np.array([1.0, 0.0])
        blended = blend_returns(equity, bonds, weights)
        np.testing.assert_allclose(blended[:, 0], 0.10)
        np.testing.assert_allclose(blended[:, 1], 0.02)

    def test_mismatched_shapes_rejected(self):
        equity = np.zeros((3, 2))
        bonds = np.zeros((3, 3))
        with pytest.raises(ConfigurationError, match="shape"):
            blend_returns(equity, bonds, 0.5)

    def test_mismatched_weight_length_rejected(self):
        equity = np.zeros((3, 4))
        bonds = np.zeros((3, 4))
        with pytest.raises(ConfigurationError, match="length"):
            blend_returns(equity, bonds, np.array([0.5, 0.5]))

    def test_out_of_range_scalar_weight_rejected(self):
        equity = np.zeros((2, 2))
        bonds = np.zeros((2, 2))
        with pytest.raises(ConfigurationError):
            blend_returns(equity, bonds, 1.2)

    def test_out_of_range_vector_weight_rejected(self):
        equity = np.zeros((2, 3))
        bonds = np.zeros((2, 3))
        with pytest.raises(ConfigurationError):
            blend_returns(equity, bonds, np.array([0.5, 1.5, 0.2]))

    def test_rejects_higher_dimensional_weight_array(self):
        equity = np.zeros((2, 3))
        bonds = np.zeros((2, 3))
        with pytest.raises(ConfigurationError, match="scalar or 1-D"):
            blend_returns(equity, bonds, np.zeros((2, 3)))
