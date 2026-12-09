"""Writing one crop into the store, its arrays and where they sit in one file."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from mars_multisensor_dataset.building import paths
from mars_multisensor_dataset.building.common.layout import Axis, Layout
from mars_multisensor_dataset.building.preprocessing.common import relative_positioning
from mars_multisensor_dataset.building.preprocessing.common.models.position import (
    split_blocks,
)
from mars_multisensor_dataset.building.preprocessing.common.models.sample import Sample
from mars_multisensor_dataset.common.disk.files import atomic_path
from mars_multisensor_dataset.common.maths import box, physics
from mars_multisensor_dataset.common.models.tile import Tile

COMPRESSION_LEVEL = 5


def sample_path(frame: Tile, instrument: str, identifier: str) -> Path:
    """Return where one crop's file belongs under the root until its tile is packed."""
    group = paths.observation_group_name(instrument, identifier)
    folder = paths.tile_path(frame.name).with_suffix("")
    return folder / f"{group}{paths.IMAGES_SUFFIX}"


def stored_array(values: np.ndarray, dtype: str | None) -> np.ndarray:
    """Return one array in the byte order the machine reads, as it is written.

    Args:
        values: The array, in any byte order.
        dtype: The dtype it is written as, or None to keep its own.

    Returns:
        stored: The array as it is written.
    """
    return values.astype(dtype or values.dtype.newbyteorder("="), copy=False)


def write_compressed_array(
    group: h5py.Group,
    name: str,
    values: np.ndarray,
    chunks: tuple[int, ...] | None = None,
) -> None:
    """Write one array of an observation, compressed chunk by chunk.

    Args:
        group: The observation's group.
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


def write_sample(
    held: Sample, layout: Layout, frame: Tile, identifier: str, root: Path
) -> Path:
    """Write one sample down as the one image of a file laid out as a tile's.

    Args:
        held: The sample, whose mask and place are written beside the values.
        layout: How that instrument's arrays are laid out.
        frame: The tile it was cut to.
        identifier: What that instrument was asked for, its observation or sheet.
        root: The dataset's own root directory.

    Returns:
        path: The file it was written as, relative to the dataset's root.
    """
    encoded = getattr(held, "encoded", None)
    values = (
        stored_array(getattr(held, layout.measurement), layout.stored)
        if encoded is None
        else encoded
    )
    measured = held.measured_ground
    if Axis.WAVELENGTH in layout.axes:
        measured = measured & np.isfinite(values).all(
            layout.axes.index(Axis.WAVELENGTH)
        )
    chunks = tuple(
        min(size, layout.chunk_ground or size) if holds == Axis.GROUND else size
        for size, holds in zip(values.shape, layout.axes, strict=True)
    )
    step = layout.pixels_per_position
    east_m, north_m = relative_positioning.metres_from_centre(
        held.position if step == 1 else held.position.averaged(step), frame
    )
    path = sample_path(frame, layout.instrument, identifier)
    # Written whole then moved, so a crop a reader finds was finished.
    with (
        atomic_path(root / path) as written,
        h5py.File(written, "w", libver="latest") as file,
    ):
        file.attrs.update(
            tile=frame.name,
            centre_lon=frame.centre_lon,
            centre_lat=frame.centre_lat,
            **box.box_edges(frame),
            equatorial_radius_m=physics.EQUATORIAL_RADIUS_M,
            polar_radius_m=physics.POLAR_RADIUS_M,
        )
        group = file.create_group(
            paths.observation_group_name(layout.instrument, identifier)
        )
        group.attrs.update(
            instrument=layout.instrument,
            identifier=identifier,
            measurement=layout.measurement,
            axes=[str(one) for one in layout.axes],
            pixels_per_position=step,
            **{name: getattr(held, name) for name in layout.described},
        )
        if encoded is None:
            write_compressed_array(group, "values", values, chunks)
        else:
            blocks = group.create_dataset("blocks", data=encoded.blocks)
            blocks.attrs.update(encoded.encoding)
            write_compressed_array(group, "block_offsets", encoded.offsets)
        for name in layout.beside:
            beside = stored_array(getattr(held, name), layout.stored)
            write_compressed_array(group, name, beside, chunks)
        if step == 1:
            write_compressed_array(group, "measured", measured)
        else:
            covered = split_blocks(measured, step).any(axis=(1, 3))
            write_compressed_array(group, "measured", measured, chunks)
            write_compressed_array(group, "covered", covered)
        write_compressed_array(group, "east_m", east_m)
        write_compressed_array(group, "north_m", north_m)
        label = np.array([json.dumps(held.label).encode()])
        write_compressed_array(group, "label", label)
    return path
