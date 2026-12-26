"""SignalFilterMethod, the name of each filter in a config section."""

from __future__ import annotations

from enum import Enum


class SignalFilterMethod(Enum):
    """
    Filter, written by value in a config section.

    Attributes
    ----------
    BUTTERWORTH
        Maximally flat IIR band filter.
    CHEBYSHEV_TYPE1
        IIR band filter with passband ripple.
    CHEBYSHEV_TYPE2
        IIR band filter with stopband ripple.
    ELLIPTIC
        IIR band filter with ripple in both bands.
    BESSEL
        IIR band filter with nearly constant group delay.
    NOTCH
        IIR filter that removes one frequency.
    WINDOW_FIR
        FIR band filter of a given length tapered by a window function.
    KAISER_FIR
        FIR band filter designed from a transition width and an attenuation.
    MOVING_AVERAGE
        Mean of a centered window.
    MEDIAN
        Median of a centered window.
    SAVITZKY_GOLAY
        Polynomial fitted to a centered window.
    HAMPEL
        Outliers replaced with the median of a centered window.
    """

    BUTTERWORTH = "Butterworth"
    CHEBYSHEV_TYPE1 = "ChebyshevType1"
    CHEBYSHEV_TYPE2 = "ChebyshevType2"
    ELLIPTIC = "Elliptic"
    BESSEL = "Bessel"
    NOTCH = "Notch"
    WINDOW_FIR = "WindowFIR"
    KAISER_FIR = "KaiserFIR"
    MOVING_AVERAGE = "MovingAverage"
    MEDIAN = "Median"
    SAVITZKY_GOLAY = "SavitzkyGolay"
    HAMPEL = "Hampel"
