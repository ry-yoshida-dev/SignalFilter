"""Finite impulse response filters."""

from .filter import FIRFilter
from .methods import KaiserFIRFilter, WindowFIRFilter, WindowFunction

__all__ = [
    "FIRFilter",
    "KaiserFIRFilter",
    "WindowFIRFilter",
    "WindowFunction",
]
