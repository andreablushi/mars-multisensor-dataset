"""Building one dataset here, or on DigitalHub published a checkpoint at a time."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from omegaconf import DictConfig

from dhub import store, submit
from mars_multisensor_dataset.analysis.selector.models.selection import Selection
from mars_multisensor_dataset.building import paths, runner
from mars_multisensor_dataset.building.models.settings import (
    BuildSettings,
    TrainingSettings,
)
from mars_multisensor_dataset.building.preprocessing.ctx.isis import install_isis
from mars_multisensor_dataset.common.console import PLAIN_LOG_ENV

if TYPE_CHECKING:
    from digitalhub.entities.artifact._base.entity import Artifact
    from digitalhub.entities.project._base.entity import Project


@dataclass(frozen=True, slots=True)
class DigitalHubBuild:
    """One build published on DigitalHub, worked through from a job's small disk.

    Attributes:
        project: The DigitalHub project the dataset is logged into.
        name: The name the dataset is published under.
        root: The dataset's own root directory on the job's disk.
        workers: How many files are sent or fetched at once.
    """

    project: Project
    name: str
    root: Path
    workers: int

    def publish(self) -> Artifact:
        """Send every image file the disk holds, then the index, and free the disk.

        Returns:
            dataset: The published dataset.
        """
        images = paths.image_paths(self.root)
        print(f"CHECKPOINT UPLOADING AND CLEANING {len(images):,} files", flush=True)
        # Whatever sits beside the images describes them, so it goes up after them
        index = sorted(one for one in self.root.iterdir() if one.is_file())
        dataset = store.upload_folder(
            self.project, self.name, self.root, images, index, self.workers
        )
        for image in images:
            image.unlink()
        return dataset

    def fetch(self, names: Sequence[str]) -> None:
        """Bring some files of the build back, by their path under its root."""
        store.download_files(self.project, self.name, self.root, names, self.workers)

    def delete(self, names: Sequence[str]) -> None:
        """Delete some files of the build from the store, by the same paths."""
        store.delete_files(self.project, self.name, names)

    def fetch_manifest(self, build: str, into: Path) -> None:
        """Bring the manifest of another build into a directory."""
        store.download_folder(
            self.project, f"dataset-{build}", into, [paths.DATASET_MANIFEST_NAME]
        )


def published_build[T: BuildSettings](
    project: Project,
    settings: T,
    selections: Callable[[T], list[Selection]],
    fetched: Sequence[str],
    force: bool,
) -> Artifact:
    """Build one dataset on DigitalHub and publish what it left on disk.

    Args:
        project: The DigitalHub project the dataset is logged into.
        settings: The settled choices for the build, sized as the job was.
        selections: What reads the tiles to build once everything fetched is down.
        fetched: The artifacts the build reads, brought down first onto the job's
            empty disk.
        force: Whether to build from nothing rather than fill in what is missing.

    Returns:
        dataset: The published dataset, one object per tile.

    Raises:
        RuntimeError: When a product failed.
    """
    os.environ[PLAIN_LOG_ENV] = "1"
    # Only a stage marked isis is told ISISROOT, and its job starts without ISIS
    if "ISISROOT" in os.environ:
        install_isis()
    for one in fetched:
        store.download_folder(project, one, store.ARTIFACTS[one])
    name = f"dataset-{settings.name}"
    root = paths.dataset_root(settings.name)
    # A job starts on an empty disk, so only the index of what is built comes down
    if not force:
        store.download_folder(project, name, root, paths.INDEX_NAMES)
    print(f"building the dataset as {settings.name}", flush=True)
    published = DigitalHubBuild(project, name, root, settings.workers)
    failed = runner.build_dataset(
        settings, selections(settings), force, published, root
    )
    dataset = published.publish()
    # Only a full training build refuses the observations it cropped empty
    if isinstance(settings, TrainingSettings) and settings.prunes_selection:
        store.upload_folder(project, "selection", store.ARTIFACTS["selection"])
    if failed:
        raise RuntimeError(
            "the build had failures; what was published holds what finished"
        )
    print("done", flush=True)
    return dataset


def build_exit_code[T: BuildSettings](
    composed: DictConfig,
    stage: str,
    settled: Callable[[int | None, Sequence[str]], T],
    selections: Callable[[T], list[Selection]],
) -> int:
    """Submit the build a script composed, or run it here.

    Args:
        composed: The script's composed config, read for its switches and platform.
        stage: The stage to submit when dh is true.
        settled: What settles the build, given its cores and the overrides it was
            started with.
        selections: What reads the tiles to build once the build is settled.

    Returns:
        code: A process exit code, non zero when a product failed.
    """
    overrides = submit.stage_config_overrides()
    if composed.dh:
        return submit.submitted(
            stage, composed.ref, composed.digitalhub, overrides, force=composed.force
        )
    settings = settled(None, overrides)
    return runner.build_dataset(settings, selections(settings), composed.force)
