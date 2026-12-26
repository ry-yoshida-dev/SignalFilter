"""MedianFilter, the median of a centered window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import ndimage

from ...method import SignalFilterMethod
from ..filter import SlidingWindowFilter


@dataclass(frozen=True, kw_only=True)
class MedianFilter(SlidingWindowFilter, method=SignalFilterMethod.MEDIAN):
    """
    Median of the window centered on each sample.

    Removes impulses narrower than half the window while keeping steps sharp;
    every sample is replaced, including those that were not outliers.

    Attributes
    ----------
    window_length : int
        The number of samples the median is taken over, odd.
    boundary : Boundary
        The values assumed beyond the ends of the signal.
    """

    @override
    def _filter(self, samples: Float64Array) -> Float64Array:
        size = (self.window_length,) + (1,) * (samples.ndim - 1)
        filtered = ndimage.median_filter(self._pad(samples), size=size)
        return self._crop(np.asarray(filtered, dtype=np.float64))
