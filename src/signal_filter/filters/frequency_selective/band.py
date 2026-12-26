"""Frequency band passed or rejected by a filter."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .band_type import BandType


@dataclass(frozen=True)
class Band:
    """
    Band of frequencies, in hertz, that a filter passes or rejects.

    The band is the interval between ``lower_edge`` and ``upper_edge``: passed
    by lowpass, highpass, and bandpass filters and rejected by bandstop filters.
    A lowpass band starts at 0, so it has no lower edge, and a highpass band
    extends to the Nyquist frequency, so it has no upper edge. Prefer the
    constructors :meth:`lowpass`, :meth:`highpass`, :meth:`bandpass`, and
    :meth:`bandstop`. What an edge means exactly, such as the -3 dB point,
    depends on the filter design.

    Attributes
    ----------
    band_type : BandType
        Whether the band is passed or rejected, and which edges it has.
    lower_edge : float | None
        The lower edge in hertz; None for lowpass bands only.
    upper_edge : float | None
        The upper edge in hertz; None for highpass bands only.

    Raises
    ------
    TypeError
        If ``band_type`` is not a ``BandType`` or an edge is not a real number.
    ValueError
        If the edges given do not match ``band_type``, or the edges are not
        positive, finite, and increasing.
    """

    band_type: BandType
    lower_edge: float | None = None
    upper_edge: float | None = None

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_instances(BandType, band_type=self.band_type)
        match self.band_type:
            case BandType.LOWPASS:
                is_lower_edge_expected, is_upper_edge_expected = False, True
            case BandType.HIGHPASS:
                is_lower_edge_expected, is_upper_edge_expected = True, False
            case BandType.BANDPASS | BandType.BANDSTOP:
                is_lower_edge_expected, is_upper_edge_expected = True, True
        if (self.lower_edge is not None) != is_lower_edge_expected or (
            self.upper_edge is not None
        ) != is_upper_edge_expected:
            raise ValueError(
                f"{self.band_type.name} needs "
                + ("a lower_edge" if is_lower_edge_expected else "no lower_edge")
                + " and "
                + ("an upper_edge" if is_upper_edge_expected else "no upper_edge")
                + f", got lower_edge={self.lower_edge} and upper_edge={self.upper_edge}"
            )
        for name, edge in (("lower_edge", self.lower_edge), ("upper_edge", self.upper_edge)):
            if edge is None:
                continue
            ParameterValidator.require_finite_numbers(**{name: edge})
            if edge <= 0.0:
                raise ValueError(f"{name} must be positive, got {edge}")
        if (
            self.lower_edge is not None
            and self.upper_edge is not None
            and self.lower_edge >= self.upper_edge
        ):
            raise ValueError(
                f"lower_edge {self.lower_edge} must be below upper_edge {self.upper_edge}"
            )

    @property
    def edges(self) -> tuple[float, ...]:
        """
        Get the edges the band has.

        Returns
        -------
        tuple[float, ...]
            The edge frequencies in hertz, increasing: the upper edge of a
            lowpass band, the lower edge of a highpass band, and both edges of a
            bandpass or bandstop band.
        """
        return tuple(edge for edge in (self.lower_edge, self.upper_edge) if edge is not None)

    @classmethod
    def lowpass(cls, cutoff: float) -> Band:
        """
        Pass frequencies below ``cutoff``.

        Parameters
        ----------
        cutoff : float
            The cutoff frequency in hertz.

        Returns
        -------
        Band
            The lowpass band.
        """
        return cls(BandType.LOWPASS, upper_edge=cutoff)

    @classmethod
    def highpass(cls, cutoff: float) -> Band:
        """
        Pass frequencies above ``cutoff``.

        Parameters
        ----------
        cutoff : float
            The cutoff frequency in hertz.

        Returns
        -------
        Band
            The highpass band.
        """
        return cls(BandType.HIGHPASS, lower_edge=cutoff)

    @classmethod
    def bandpass(cls, low: float, high: float) -> Band:
        """
        Pass frequencies between ``low`` and ``high``.

        Parameters
        ----------
        low : float
            The lower edge in hertz.
        high : float
            The upper edge in hertz.

        Returns
        -------
        Band
            The bandpass band.
        """
        return cls(BandType.BANDPASS, lower_edge=low, upper_edge=high)

    @classmethod
    def bandstop(cls, low: float, high: float) -> Band:
        """
        Reject frequencies between ``low`` and ``high``.

        Parameters
        ----------
        low : float
            The lower edge in hertz.
        high : float
            The upper edge in hertz.

        Returns
        -------
        Band
            The bandstop band.
        """
        return cls(BandType.BANDSTOP, lower_edge=low, upper_edge=high)
