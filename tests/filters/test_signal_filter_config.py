"""Building filters from a method and parameters section."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from dataclass_initializer import DataclassInitializer

from signal_filter import (
    Band,
    Boundary,
    ButterworthFilter,
    HampelFilter,
    Phase,
    SignalFilter,
    SignalFilterConfig,
    SignalFilterMethod,
)


def test_builds_the_named_filter_with_its_parameters() -> None:
    config = DataclassInitializer.build(
        SignalFilterConfig,
        {
            "method": "Butterworth",
            "parameters": {
                "band": {"band_type": "bandpass", "lower_edge": 1.0, "upper_edge": 40.0},
                "sampling_rate": 250.0,
                "phase": "causal",
                "order": 2,
            },
        },
    )
    assert config.build_filter() == ButterworthFilter(
        band=Band.bandpass(1.0, 40.0), sampling_rate=250.0, phase=Phase.CAUSAL, order=2
    )


def test_missing_parameters_take_defaults() -> None:
    config = DataclassInitializer.build(
        SignalFilterConfig, {"method": "Hampel", "parameters": {"window_length": 7}}
    )
    assert config.build_filter() == HampelFilter(window_length=7)


def test_invalid_parameters_raise_on_construction() -> None:
    with pytest.raises(ValueError, match="window_length"):
        SignalFilterConfig(SignalFilterMethod.MEDIAN, {"window_length": 4})
    with pytest.raises(ValueError):
        SignalFilterConfig(SignalFilterMethod.MEDIAN, {"window_length": 5, "order": 2})


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError):
        DataclassInitializer.build(SignalFilterConfig, {"method": "Wiener"})


def test_equality_compares_built_filters() -> None:
    assert SignalFilterConfig(
        SignalFilterMethod.MEDIAN, {"window_length": 5}
    ) == SignalFilterConfig(
        SignalFilterMethod.MEDIAN, {"window_length": 5, "boundary": Boundary.REFLECT}
    )
    assert SignalFilterConfig(
        SignalFilterMethod.MEDIAN, {"window_length": 5}
    ) != SignalFilterConfig(SignalFilterMethod.MEDIAN, {"window_length": 7})


def test_from_filter_describes_a_registered_filter(any_filter: SignalFilter) -> None:
    config = SignalFilterConfig.from_filter(any_filter)
    assert config.method is type(any_filter).method
    assert config.build_filter() == any_filter


def test_from_filter_rejects_unregistered_filters() -> None:
    @dataclass(frozen=True, kw_only=True)
    class _Unregistered(HampelFilter):
        pass

    with pytest.raises(TypeError, match="registered"):
        SignalFilterConfig.from_filter(_Unregistered(window_length=5))


def test_a_method_registers_only_one_filter() -> None:
    with pytest.raises(TypeError, match="already"):

        @dataclass(frozen=True, kw_only=True)
        class _Duplicate(HampelFilter, method=SignalFilterMethod.HAMPEL):
            pass
