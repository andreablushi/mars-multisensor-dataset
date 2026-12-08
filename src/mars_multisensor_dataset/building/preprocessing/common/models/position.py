"""Where every sample of one observation sits, on the grid it is measured on."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from mars_multisensor_dataset.common.maths.geodesy import PolarGrid


def split_blocks(array: np.ndarray, factor: int) -> np.ndarray:
    """Return an array split into blocks of `factor` along every axis.

    Args:
        array: The array, cut from its first element on every axis.
        factor: How many elements a side one block holds.

    Returns:
        blocks: Each axis split into its blocks and the elements within one, every
            trailing element short of a whole block dropped.
    """
    kept = tuple(slice(0, size - size % factor) for size in array.shape)
    split = [held for size in array.shape for held in (size // factor, factor)]
    return array[kept].reshape(split)


@dataclass(frozen=True, slots=True)
class Position:
    """Where each sample of one observation sits, absolute or from its tile centre.

    Attributes:
        north: The latitude or northing of every sample, one per line if separable.
        east: The longitude or easting, one per column if separable, else per sample.
        separable: Whether the two hold one ground axis each.
        grid: The polar grid the two are metres on, or None for degrees.
    """

    north: np.ndarray
    east: np.ndarray
    separable: bool
    grid: PolarGrid | None = None

    @property
    def sizes(self) -> tuple[int, ...]:
        """Return how many samples each ground axis holds.

        Returns:
            sizes: One count per ground axis, in the order those axes run.
        """
        if self.separable:
            return (self.north.size, self.east.size)
        return self.north.shape

    def crossed_part(self, taken: tuple) -> tuple[np.ndarray, np.ndarray]:
        """Return the northings and eastings of the samples a cut takes, broadcastable.

        Args:
            taken: Which of each ground axis to read, outermost first.

        Returns:
            north: The northings, a column where separable, else one per sample.
            east: The eastings, a row where separable, else one per sample.
        """
        if self.separable:
            return self.north[taken[0]][:, None], self.east[taken[1]][None, :]
        return self.north[taken], self.east[taken]

    def averaged(self, factor: int) -> Position:
        """Return where every block of samples sits, on a separable grid.

        Args:
            factor: How many samples a side one block holds.

        Returns:
            position: The mean place of each whole block.

        Raises:
            ValueError: When the grid does not hold one ground axis each.
        """
        if not self.separable:
            raise ValueError("Cannot average a grid that is not separable.")
        north, east = (
            split_blocks(axis, factor).mean(axis=1) for axis in (self.north, self.east)
        )
        return replace(self, north=north, east=east)
