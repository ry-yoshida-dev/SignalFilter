"""Tests for frequency bands."""

from __future__ import annotations

from typing import cast

import pytest

from signal_filter import Band, BandType


def test_constructors_set_type_and_edges() -> None:
    assert Band.lowpass(5.0) == Band(BandType.LOWPASS, upper_edge=5.0)
    assert Band.highpass(5.0) == Band(BandType.HIGHPASS, lower_edge=5.0)
    assert Band.bandpass(1.0, 5.0) == Band(BandType.BANDPASS, lower_edge=1.0, upper_edge=5.0)
    assert Band.bandstop(1.0, 5.0) == Band(BandType.BANDSTOP, lower_edge=1.0, upper_edge=5.0)


def test_edges_lists_the_edges_in_increasing_order() -> None:
    assert Band.lowpass(5.0).edges == (5.0,)
    assert Band.highpass(5.0).edges == (5.0,)
    assert Band.bandstop(1.0, 5.0).edges == (1.0, 5.0)


@pytest.mark.parametrize(
    ("band_type", "lower_edge", "upper_edge", "message"),
    [
        (BandType.LOWPASS, 1.0, 2.0, "no lower_edge"),
        (BandType.LOWPASS, 1.0, None, "an upper_edge"),
        (BandType.HIGHPASS, None, 1.0, "a lower_edge"),
        (BandType.BANDPASS, 1.0, None, "an upper_edge"),
        (BandType.HIGHPASS, 0.0, None, "positive"),
        (BandType.HIGHPASS, float("nan"), None, "finite"),
        (BandType.BANDSTOP, 1.0, float("inf"), "finite"),
        (BandType.BANDPASS, 5.0, 1.0, "below"),
        (BandType.BANDPASS, 5.0, 5.0, "below"),
    ],
)
def test_invalid_edges_are_rejected(
    band_type: BandType, lower_edge: float | None, upper_edge: float | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Band(band_type, lower_edge, upper_edge)


def test_band_type_must_be_a_band_type() -> None:
    with pytest.raises(TypeError, match="band_type"):
        Band(cast(BandType, _wrong("lowpass")), upper_edge=5.0)


def _wrong(value: object) -> object:
    """Hide the type of a value so it can be passed where another type is expected."""
    return value
