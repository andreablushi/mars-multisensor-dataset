"""One observation of a tile, read back from the tile's open file."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mars_multisensor_dataset.building import paths
from mars_multisensor_dataset.building.common.layout import Axis
from mars_multisensor_dataset.building.configs import sharad
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata
from mars_multisensor_dataset.common.disk.blocks import EncodedImage


@dataclass(frozen=True, slots=True)
class Observation:
    """One observation of a tile, each array read only where it is asked for.

    Attributes:
        metadata: The observation's index row.
        group: Its arrays, open as long as the tile's file is.
        first_row: The delay row its patches start at, 0 without delay.
    """

    metadata: ObservationMetadata
    group: h5py.Group
    first_row: int = 0

    @classmethod
    def opened(
        cls,
        metadata: ObservationMetadata,
        tile: h5py.File,
        below_atmosphere: bool = False,
    ) -> Observation:
        """Return the observation one index row names, no array read yet.

        Args:
            metadata: The index row.
            tile: The open file of the row's tile.
            below_atmosphere: Whether a sounder's patches start below its atmosphere.

        Returns:
            observation: The observation.
        """
        group = tile[
            paths.observation_group_name(metadata.instrument, metadata.identifier)
        ]
        skipped = group.attrs.get("first_row_below_atmosphere", 0)
        return cls(metadata, group, int(skipped) if below_atmosphere else 0)

    @property
    def label(self) -> dict[str, str]:
        """Return what every product of the observation says about it, merged."""
        return json.loads(self.group["label"][0])

    @property
    def ground_axes(self) -> list[int]:
        """Return which axes of the values run along the ground."""
        axes = self.metadata.axes
        return [at for at, holds in enumerate(axes) if holds == Axis.GROUND]

    @property
    def patch_origin(self) -> np.ndarray:
        """Return the sample the patches start at along each axis, 0 but for delay."""
        return np.where(np.array(self.metadata.axes) == Axis.DELAY, self.first_row, 0)

    @property
    def values(self) -> h5py.Dataset | EncodedImage:
        """Return the measurement, read by window."""
        if "values" in self.group:
            return self.group["values"]
        blocks = self.group["blocks"]
        return EncodedImage(blocks, self.group["block_offsets"], blocks.attrs)

    def read_whole_array(self, name: str) -> np.ndarray:
        """Return one array whole, by HDF5's own call, faster on small ones than h5py's.

        Args:
            name: The array, as its group names it.

        Returns:
            array: The array as stored.
        """
        stored = h5py.h5d.open(self.group.id, name.encode())
        array = np.empty(stored.shape, stored.dtype)
        stored.read(h5py.h5s.ALL, h5py.h5s.ALL, array, stored.get_type())
        return array

    def patch_coordinates(self, shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return where every whole patch holding a measurement sits, no value read.

        Args:
            shape: The shape of one patch.

        Returns:
            cell: Where each sits on the grid of patches, the last axis fastest. (N, D)
            position: The metres east and north of the tile centre midway between its
                first and last pixel, and the delay row it is centred on, the
                areoid's without delay. (N, 3)

        Raises:
            ValueError: When a patch is no whole number of the positions stored.
        """
        axes, ground = self.metadata.axes, self.ground_axes
        # One position may stand for several pixels, so a patch is counted in them
        step = int(self.group.attrs.get("pixels_per_position", 1))
        if any(shape[axis] % step for axis in ground):
            raise ValueError(f"A {shape} patch is no whole number of {step} px steps.")
        sides = [shape[axis] // step for axis in ground]
        counts = (np.array(self.metadata.shape) - self.patch_origin) // shape
        measured = self.read_whole_array("measured" if step == 1 else "covered")
        measured = measured[tuple(map(slice, counts[ground] * sides))]
        measured = measured.reshape(np.column_stack([counts[ground], sides]).ravel())
        measured = measured.any(tuple(range(1, measured.ndim, 2)))
        # The mask covers the ground alone, so it is repeated over the delay
        others = [axis for axis in range(len(axes)) if axis not in ground]
        cell = np.argwhere(np.broadcast_to(np.expand_dims(measured, others), counts))
        first = cell[:, ground] * sides
        last = first + sides - 1
        position = np.full((len(cell), 3), sharad.AREOID_ROW, np.float32)
        for at, name in enumerate(("east_m", "north_m")):
            metres = self.read_whole_array(name)
            position[:, at] = (metres[tuple(first.T)] + metres[tuple(last.T)]) / 2
        if Axis.DELAY in axes:
            delay = axes.index(Axis.DELAY)
            position[:, 2] = self.first_row + (cell[:, delay] + 0.5) * shape[delay]
        return cell, position

    def read_patches(
        self, cell: np.ndarray, shape: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return some patches, out of the one window that holds them all.

        Args:
            cell: Where each patch sits on the grid of patches. (N, D)
            shape: The shape of one patch.

        Returns:
            values: The patches as stored. (N, *P)
            measured: Whether each sample is a measurement, of length 1 along every
                axis but the ground's. (N, *P')
            clutter: The cluttergram under them, or None but for SHARAD. (N, *P)
        """
        ground = self.ground_axes
        low, high = cell.min(0) * shape, (cell.max(0) + 1) * shape
        window = tuple(map(slice, low + self.patch_origin, high + self.patch_origin))
        start = tuple((cell * shape - low).T)
        values = sliding_window_view(self.values[window], shape)[start]
        clutter = self.group.get("clutter")
        if clutter is not None:
            clutter = sliding_window_view(clutter[window], shape)[start]
        measured = sliding_window_view(
            self.group["measured"][tuple(window[axis] for axis in ground)],
            [shape[axis] for axis in ground],
        )[tuple(start[axis] for axis in ground)]
        others = [axis + 1 for axis in range(len(shape)) if axis not in ground]
        return values, np.expand_dims(measured, others), clutter
