"""Tests for nesteggsim.errors — the exception hierarchy itself."""

from __future__ import annotations

from nesteggsim.errors import ConfigurationError, NestEggError, SolverError


def test_configuration_error_is_a_value_error_and_nest_egg_error():
    err = ConfigurationError("bad input")
    assert isinstance(err, ValueError)
    assert isinstance(err, NestEggError)


def test_solver_error_is_a_runtime_error_and_nest_egg_error():
    err = SolverError("did not converge")
    assert isinstance(err, RuntimeError)
    assert isinstance(err, NestEggError)


def test_nest_egg_error_is_a_plain_exception():
    assert issubclass(NestEggError, Exception)
