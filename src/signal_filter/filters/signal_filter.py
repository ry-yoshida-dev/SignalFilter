"""Abstract filter of sampled signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from array_type import Float64Array
from numpy.typing import ArrayLike

from .method import SignalFilterMethod
from .samples import as_samples


@dataclass(frozen=True, kw_only=True)
class SignalFilter(ABC):
    """
    Filter that maps a sampled signal to a filtered signal of the same shape.

    Samples run along the first axis; any further axes are independent channels
    (``(n_samples,)``, ``(n_samples, n_channels)``, or more). Filters are
    immutable and keep no state between calls, so one instance can filter any
    number of signals.

    A concrete filter names its method in the class statement, such as
    ``class ButterworthFilter(IIRFilter, method=SignalFilterMethod.BUTTERWORTH)``,
    which registers it so that ``SignalFilterConfig`` can build it from a config
    section. Abstract families and one-off subclasses pass no method and are not
    registered.

    Attributes
    ----------
    method : SignalFilterMethod
        The method of a registered filter.
    """

    method: ClassVar[SignalFilterMethod]
    _types: ClassVar[dict[SignalFilterMethod, type[SignalFilter]]] = {}

    def __init_subclass__(cls, *, method: SignalFilterMethod | None = None) -> None:
        """Register a concrete filter under its method."""
        super().__init_subclass__()
        if method is None:
            return
        if method in SignalFilter._types:
            raise TypeError(f"{method.value} already has a filter")
        cls.method = method
        SignalFilter._types[method] = cls

    @staticmethod
    def type_of(method: SignalFilterMethod) -> type[SignalFilter]:
        """
        Get the filter registered for a method.

        Parameters
        ----------
        method : SignalFilterMethod
            The method.

        Returns
        -------
        type[SignalFilter]
            The registered filter.

        Raises
        ------
        KeyError
            If no filter is registered for the method.
        """
        return SignalFilter._types[method]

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
