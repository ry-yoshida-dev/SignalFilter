"""SignalFilterConfig, a filter and its settings from a config section."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import override

from dataclass_initializer import DataclassInitializer

from .method import SignalFilterMethod
from .signal_filter import SignalFilter


@dataclass(frozen=True, eq=False)
class SignalFilterConfig:
    """
    A filter and its settings, as written in a config section.

    Builds from a section such as ``{method: Butterworth, parameters: {order: 6, ...}}``
    through DataclassInitializer or DictConfigHandler. The settings are validated
    on construction, and two configs are equal when they build equal filters.

    Attributes
    ----------
    method : SignalFilterMethod
        The filter, written by value.
    parameters : dict[str, object | None]
        Fields of the filter's dataclass; missing fields take their defaults.
    """

    method: SignalFilterMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the settings."""
        _ = self.build_filter()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the filters the configs build."""
        if not isinstance(other, SignalFilterConfig):
            return NotImplemented
        return self.build_filter() == other.build_filter()

    @override
    def __hash__(self) -> int:
        """Hash the filter the config builds, consistently with equality."""
        return hash(self.build_filter())

    @staticmethod
    def from_filter(signal_filter: SignalFilter) -> SignalFilterConfig:
        """
        Describe a registered filter as a config, for code that builds one directly.

        Parameters
        ----------
        signal_filter : SignalFilter
            The filter, an instance of a class registered with a method.

        Returns
        -------
        SignalFilterConfig
            The config that builds an equal filter.

        Raises
        ------
        TypeError
            If the filter's class is not registered with a method.
        """
        method: SignalFilterMethod | None = getattr(type(signal_filter), "method", None)
        if method is None or SignalFilter.type_of(method) is not type(signal_filter):
            raise TypeError(
                f"{type(signal_filter).__name__} is not a filter registered with a method"
            )
        return SignalFilterConfig(
            method,
            {
                filter_field.name: getattr(signal_filter, filter_field.name)
                for filter_field in fields(signal_filter)
                if filter_field.init
            },
        )

    def build_filter(self) -> SignalFilter:
        """
        Build the filter.

        Returns
        -------
        SignalFilter
            The filter.
        """
        return DataclassInitializer.build(SignalFilter.type_of(self.method), self.parameters)
