#!/usr/bin/env python
"""The training build: run here by default, or submitted with dh=true."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import hydra
from dhub import build, store
from digitalhub_runtime_python import handler
from omegaconf import DictConfig

from mars_multisensor_dataset.analysis.ground_truth.nomenclature import catalogue
from mars_multisensor_dataset.analysis.selector.artifacts import read_selection
from mars_multisensor_dataset.analysis.selector.models.selection import Selection
from mars_multisensor_dataset.building import draw
from mars_multisensor_dataset.building.config import training_settings
from mars_multisensor_dataset.building.models.settings import TrainingSettings

if TYPE_CHECKING:
    from digitalhub.entities.artifact._base.entity import Artifact
    from digitalhub.entities.project._base.entity import Project


def training_selections(settings: TrainingSettings) -> list[Selection]:
    """Draw the training tiles, none held out or refused, failing without labels."""
    return draw.draw_training(
        read_selection(),
        settings,
        catalogue.read_labels(),
        catalogue.read_refused(),
    )


@handler(outputs=["dataset"])
def run_build(
    project: Project,
    force: bool = False,
    workers: int | None = None,
    overrides: Sequence[str] = (),
) -> Artifact:
    """Build the training dataset on DigitalHub and publish what it left on disk.

    Args:
        project: The DigitalHub project the dataset is logged into.
        force: Whether to build from nothing rather than fill in what is missing.
        workers: How many products to build at once, as the job was sized.
        overrides: Hydra overrides of the build's config file.

    Returns:
        dataset: The published dataset, one object per crop.
    """
    store.download_verdicts(project)
    return build.published_build(
        project,
        training_settings(workers, overrides),
        training_selections,
        ("selection", "labels"),
        force,
    )


@hydra.main(
    config_path="../configs", config_name="scripts/build_training", version_base="1.3"
)
def main(composed: DictConfig) -> None:
    """Run the build where it was asked for, exiting non zero when a product failed.

    Args:
        composed: The build's config, its switches and the `digitalhub` section.
    """
    if code := build.build_exit_code(
        composed, "build_training", training_settings, training_selections
    ):
        raise SystemExit(code)


if __name__ == "__main__":
    main()
