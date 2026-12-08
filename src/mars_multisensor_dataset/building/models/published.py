"""What a build asks of the remote store it is published in."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class PublishedBuild(Protocol):
    """One build kept in a remote store, which a run with a small disk works through."""

    def publish(self) -> object:
        """Send every image file the disk holds, then the index, and free the disk."""

    def fetch(self, names: Sequence[str]) -> None:
        """Bring some files of the build back, by their path under its root."""

    def delete(self, names: Sequence[str]) -> None:
        """Delete some files of the build from the store, by the same paths."""

    def fetch_manifest(self, build: str, into: Path) -> None:
        """Bring the manifest of another build into a directory."""
