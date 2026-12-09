"""One CTX scan cut to the tile it was kept for."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mars_multisensor_dataset.building.preprocessing.common.models.sample import Sample
from mars_multisensor_dataset.common.disk.blocks import EncodedImage

# What the projection writes where the scan swept no ground.
BLANK = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class CtxSample(Sample):
    """The brightness one scan measured over one tile.

    Attributes:
        image: The brightness as lines by samples.
        encoded: The image as the WebP blocks it is stored as, or None before.
    """

    image: np.ndarray
    encoded: EncodedImage | None = None
