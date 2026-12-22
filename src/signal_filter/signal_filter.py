"""Abstract filter of sampled signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from array_type import Float64Array
from numpy.typing import ArrayLike

from ._samples import as_samples


@dataclass(frozen=True, kw_only=True)
class SignalFilter(ABC):
    """
    Filter that maps a sampled signal to a filtered signal of the same shape.

    Samples run along the first axis; any further axes are independent channels
    (``(n_samples,)``, ``(n_samples, n_channels)``, or more). Filters are
    immutable and keep no state between calls, so one instance can filter any
    number of signals.
    """

    @property
    @abstractmethod
    def minimum_length(self) -> int:
        """
        Get the fewest samples a signal needs to be filtered.

        Returns
        -------
        int
            The number of samples along the first axis.
        """

    def apply(self, signal: ArrayLike) -> Float64Array:
        """
        Filter a signal.

        Parameters
        ----------
        signal : ArrayLike
            Real samples with shape ``(n_samples, *channel_shape)``.

        Returns
        -------
        Float64Array
            The filtered float64 signal with the same shape.

        Raises
        ------
        TypeError
            If the signal is not real-valued numbers.
        ValueError
            If the signal is 0-D, shorter than ``minimum_length``, or not finite.
        """
        samples = as_samples(signal, self.minimum_length)
        return self._filter(samples)

    @abstractmethod
    def _filter(self, samples: Float64Array) -> Float64Array:
        """
        Filter validated samples.

        Parameters
        ----------
        samples : Float64Array
            Finite float64 samples with shape ``(n_samples, *channel_shape)``,
            at least ``minimum_length`` long, owned by the filter.

        Returns
        -------
        Float64Array
            The filtered samples with the same shape.
        """
