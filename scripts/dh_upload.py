#!/usr/bin/env python
"""Publish the annotation's verdicts on DigitalHub, under the current version."""

from __future__ import annotations

import digitalhub as dh
import hydra
from dhub import store
from omegaconf import DictConfig


@hydra.main(
    config_path="../configs", config_name="scripts/dh_upload", version_base="1.3"
)
def main(composed: DictConfig) -> None:
    """Upload the verdicts the annotation notebook wrote.

    Args:
        composed: The script's config, read for the `digitalhub` project.
    """
    store.upload_verdicts(dh.get_or_create_project(composed.digitalhub.project))


if __name__ == "__main__":
    main()
