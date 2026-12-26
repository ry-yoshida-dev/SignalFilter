"""Complex frequency response of a filter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Complex128Array, Float64Array


# Arrays compare element-wise, so instances compare and hash by identity instead of by value.
@dataclass(frozen=True, eq=False)
class FrequencyResponse:
    """
    Response of a filter to a sinusoid at each frequency.

    Attributes
    ----------
    frequencies : Float64Array
        The frequencies in hertz, with shape ``(n_frequencies,)``.
    response : Complex128Array
        The complex gain at each frequency.
    """

    frequencies: Float64Array
    response: Complex128Array

    @property
    def magnitude(self) -> Float64Array:
        """
        Get the amplitude gain.

        Returns
        -------
        Float64Array
            ``|H(f)|``; 1 passes a sinusoid unchanged and 0 removes it.
        """
        return np.abs(self.response)

    @property
    def gain_db(self) -> Float64Array:
        """
        Get the amplitude gain in decibels.

        Returns
        -------
        Float64Array
            ``20 log10 |H(f)|``; ``-inf`` where the response is exactly zero.
        """
        with np.errstate(divide="ignore"):
            return 20.0 * np.log10(self.magnitude)

    @property
    def phase(self) -> Float64Array:
        """
        Get the phase shift.

        Returns
        -------
        Float64Array
            The unwrapped phase angle in radians.
        """
        return np.unwrap(np.angle(self.response))
