"""How one instrument's arrays are laid out, which every stage of a build reads."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Axis(StrEnum):
    """What an axis holds: ground is placed, the others are the instrument's own."""

    GROUND = "ground"
    WAVELENGTH = "wavelength"
    DELAY = "delay"


@dataclass(frozen=True, slots=True)
class Layout:
    """What an instrument's arrays hold, declared once and apart from any stage.

    Attributes:
        instrument: The instrument, as ODE names it.
        axes: What each axis of its measurement holds, in order.
        measurement: The sample attribute holding the main array.
        beside: The sample attributes stored with it, each on the measurement's grid.
        stored: The dtype all of them are written as, or None to keep their own.
        chunk_ground: The samples read back at once along every ground axis, or None
            for the whole axis.
        pixels_per_position: The pixels a side each stored position stands for.
        band_centres_nm: The band centres every sample shares, in nm, or None when
            the instrument has no wavelength axis.
        described: The scalar sample attributes written as its group's attributes.
        patch_ground: The samples one model patch spans on every ground axis, the
            fewest a crop has to hold on each to be kept.
    """

    instrument: str
    axes: tuple[Axis, ...]
    measurement: str
    beside: tuple[str, ...] = ()
    stored: str | None = None
    chunk_ground: int | None = None
    pixels_per_position: int = 1
    band_centres_nm: tuple[float, ...] | None = None
    described: tuple[str, ...] = ()
    patch_ground: int = 1

    def axis_indices(self, kind: Axis) -> tuple[int, ...]:
        """Return where every axis holding one kind sits in the measurement."""
        return tuple(at for at, holds in enumerate(self.axes) if holds == kind)

    def holds_patch(self, shape: tuple[int, ...]) -> bool:
        """Return whether a measurement of this shape holds a whole patch of ground."""
        return all(
            shape[at] >= self.patch_ground for at in self.axis_indices(Axis.GROUND)
        )
