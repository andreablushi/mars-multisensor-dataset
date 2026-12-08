"""Merging the crops of every tile into its one file, once a build has cut them."""

from __future__ import annotations

import shutil
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import batched, repeat
from pathlib import Path

import h5py

from mars_multisensor_dataset.building import paths
from mars_multisensor_dataset.building.common import tile_file
from mars_multisensor_dataset.building.metadata import observation
from mars_multisensor_dataset.building.metadata.index import read_observation_metadata
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata
from mars_multisensor_dataset.building.models.published import PublishedBuild
from mars_multisensor_dataset.common.disk import parquet
from mars_multisensor_dataset.common.disk.files import atomic_path
from mars_multisensor_dataset.common.pool import cancellable_pool

TILES_AT_ONCE = 1024


def write_tile_file(records: Sequence[ObservationMetadata], root: Path) -> None:
    """Write one tile's file anew from the files its images sit in.

    Args:
        records: The index rows of every image the tile holds.
        root: The dataset's own root directory, holding every file the rows name.
    """
    with (
        atomic_path(root / tile_file.tile_path(records[0].tile)) as written,
        h5py.File(written, "w", libver="latest") as tile,
    ):
        for one in records:
            name = tile_file.image_group_name(one.instrument, one.identifier)
            with h5py.File(root / one.path) as source:
                tile.attrs.update(source.attrs)
                source.copy(name, tile, name)


def pack_tiles(root: Path, workers: int, published: PublishedBuild | None) -> None:
    """Merge the crops of every tile not yet in its one file, and name it in the index.

    Args:
        root: The dataset's own root directory, its index already there.
        workers: How many tiles are merged at once.
        published: The store the build is published in, or None for a local run.
    """
    by_tile: dict[str, list[ObservationMetadata]] = defaultdict(list)
    for one in read_observation_metadata(root):
        by_tile[one.tile].append(one)
    packed = {name: str(tile_file.tile_path(name)) for name in by_tile}
    loose = [
        name
        for name, records in by_tile.items()
        if any(one.path != packed[name] for one in records)
    ]
    for names in batched(loose, TILES_AT_ONCE):
        held = [by_tile[name] for name in names]
        sources = {one.path for records in held for one in records}
        if published:
            published.fetch(sorted(sources))
        with cancellable_pool(ProcessPoolExecutor(workers)) as pool:
            list(pool.map(write_tile_file, held, repeat(root)))
        for name in names:
            by_tile[name] = [replace(one, path=packed[name]) for one in by_tile[name]]
        parquet.write_rows(
            [one for records in by_tile.values() for one in records],
            observation.SCHEMA,
            root / paths.OBSERVATION_METADATA_NAME,
        )
        for name in names:
            shutil.rmtree((root / packed[name]).with_suffix(""), ignore_errors=True)
        if published:
            published.publish()
            published.delete(sorted(sources - set(packed.values())))
