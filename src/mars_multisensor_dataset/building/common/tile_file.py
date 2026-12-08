"""The HDF5 file a tile's images are stored in, and one image as it is read back."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from mars_multisensor_dataset.building import paths
from mars_multisensor_dataset.common.disk.slugify import slugify

VALUES = "values"
CLUTTER = "clutter"
MEASURED = "measured"
EAST_M = "east_m"
NORTH_M = "north_m"
LABEL = "label"

FIRST_ROW = "first_row_below_atmosphere"

COMPRESSION_LEVEL = 5


def tile_path(tile: str) -> Path:
    """Return where one tile's file belongs under the dataset's root, by its name."""
    band, column = tile.split("_")
    return Path(band) / f"{column}{paths.IMAGES_SUFFIX}"


def image_group_name(instrument: str, identifier: str) -> str:
    """Return the group one image is stored as, such as "ctx/p13_006277_1982"."""
    return f"{slugify(instrument)}/{slugify(identifier)}"


def write_compressed_array(
    group: h5py.Group,
    name: str,
    values: np.ndarray,
    chunks: tuple[int, ...] | None = None,
) -> None:
    """Write one array of an image, compressed chunk by chunk.

    Args:
        group: The image's group.
        name: What the array is called in it.
        values: The array.
        chunks: The shape read back at once, or None for the whole array.
    """
    shuffle = (
        hdf5plugin.Blosc.SHUFFLE
        if values.dtype.kind == "f"
        else hdf5plugin.Blosc.BITSHUFFLE
    )
    group.create_dataset(
        name,
        data=values,
        chunks=chunks or values.shape,
        **hdf5plugin.Blosc(cname="zstd", clevel=COMPRESSION_LEVEL, shuffle=shuffle),
    )


@dataclass(frozen=True, slots=True)
class StoredImage:
    """One image of an open tile file, each array read only where it is asked for.

    Attributes:
        group: The image's group, open as long as its file is.
    """

    group: h5py.Group

    @property
    def values(self) -> h5py.Dataset:
        """Return the measurement, in the axes the index names."""
        return self.group[VALUES]

    @property
    def clutter(self) -> h5py.Dataset | None:
        """Return the cluttergram on the values' grid, or None but for SHARAD."""
        return self.group.get(CLUTTER)

    @property
    def measured(self) -> h5py.Dataset:
        """Return whether each ground pixel is measured, in every band it has."""
        return self.group[MEASURED]

    @property
    def east_m(self) -> h5py.Dataset:
        """Return how many metres east of the tile centre each ground pixel sits."""
        return self.group[EAST_M]

    @property
    def north_m(self) -> h5py.Dataset:
        """Return how many metres north of the tile centre each ground pixel sits."""
        return self.group[NORTH_M]

    @property
    def first_row_below_atmosphere(self) -> int:
        """Return the delay row a sounder's atmosphere ends at, 0 for the others."""
        return int(self.group.attrs.get(FIRST_ROW, 0))

    @property
    def label(self) -> dict[str, str]:
        """Return what every product of the image says about it, merged."""
        return json.loads(self.group[LABEL][0])
