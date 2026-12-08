#!/usr/bin/env python
"""The evaluation build: run here by default, or submitted with dh=true."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import hydra
from dhub import build
from digitalhub_runtime_python import handler
from omegaconf import DictConfig

from mars_multisensor_dataset.analysis.ground_truth.nomenclature import catalogue
from mars_multisensor_dataset.analysis.selector.artifacts import read_selection
from mars_multisensor_dataset.analysis.selector.models.selection import Selection
from mars_multisensor_dataset.building import draw, paths
from mars_multisensor_dataset.building.config import evaluation_settings
from mars_multisensor_dataset.building.models.settings import BuildSettings

if TYPE_CHECKING:
    from digitalhub.entities.artifact._base.entity import Artifact
    from digitalhub.entities.project._base.entity import Project


def evaluation_selections(settings: BuildSettings) -> list[Selection]:
    """Write the drawn labels beside the evaluation build, and read it.

    Args:
        settings: The settled choices for the build, which name its directory.

    Returns:
        picked: The tiles to build, each with the observations its window keeps.

    Raises:
        FileNotFoundError: When the analysis pipeline has written no labels.
    """
    labels = catalogue.read_labels()
    root = paths.dataset_root(settings.name)
    drawn = [one for one in labels if one.drawn]
    catalogue.write_labels(drawn, root)
    return draw.draw_evaluation(read_selection(), labels)


@handler(outputs=["dataset"])
def run_build(
    project: Project,
    force: bool = False,
    workers: int | None = None,
    overrides: Sequence[str] = (),
) -> Artifact:
    """Build the evaluation dataset on DigitalHub and publish what it left on disk.

    Args:
        project: The DigitalHub project the dataset is logged into.
        force: Whether to build from nothing rather than fill in what is missing.
        workers: How many products to build at once, as the job was sized.
        overrides: Hydra overrides of the build's config file.

    Returns:
        dataset: The published dataset, one object per tile.
    """
    return build.published_build(
        project,
        evaluation_settings(workers, overrides),
        evaluation_selections,
        ("selection", "labels"),
        force,
    )


@hydra.main(
    config_path="../configs", config_name="scripts/build_evaluation", version_base="1.3"
)
def main(composed: DictConfig) -> None:
    """Run the build where it was asked for, exiting non zero when a product failed.

    Args:
        composed: The build's config, its switches and the `digitalhub` section.
    """
    if code := build.build_exit_code(
        composed, "build_evaluation", evaluation_settings, evaluation_selections
    ):
        raise SystemExit(code)


if __name__ == "__main__":
    main()
