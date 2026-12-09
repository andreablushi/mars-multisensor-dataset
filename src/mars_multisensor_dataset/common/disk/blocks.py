"""One image stored as blocks of lossy WebP, and any window of it read back."""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass

import h5py
import numpy as np
from PIL import Image

FORMAT = "webp"

LEVELS = 255


@dataclass(frozen=True, slots=True)
class EncodedImage:
    """One image as 8-bit WebP blocks, in memory or in an open file.

    Attributes:
        blocks: Every block's bytes, row after row of blocks.
        offsets: Where each block starts in them, and where the last one ends.
        encoding: The format, the levels' range, the block side and the image's shape.
    """

    blocks: np.ndarray | h5py.Dataset
    offsets: np.ndarray | h5py.Dataset
    encoding: Mapping[str, object]

    @classmethod
    def encoded(
        cls,
        values: np.ndarray,
        low: float,
        high: float,
        block: int,
        quality: int,
        method: int,
    ) -> EncodedImage:
        """Return one image encoded block by block.

        Args:
            values: The image as lines by samples, every value from low to high.
            low: The value the lowest level stands for.
            high: The value the highest level stands for.
            block: How many pixels a side one block holds, the last ones cut short.
            quality: The WebP quality, 0 to 100.
            method: The WebP encoder effort, 0 to 6.

        Returns:
            image: The encoded image.
        """
        levels = np.round((np.clip(values, low, high) - low) / (high - low) * LEVELS)
        quantized = levels.astype(np.uint8)
        written = []
        for top in range(0, quantized.shape[0], block):
            for left in range(0, quantized.shape[1], block):
                held = io.BytesIO()
                Image.fromarray(quantized[top : top + block, left : left + block]).save(
                    held, "WEBP", quality=quality, method=method
                )
                written.append(np.frombuffer(held.getvalue(), dtype=np.uint8))
        encoding = {
            "format": FORMAT,
            "low": float(low),
            "high": float(high),
            "block": block,
            "quality": quality,
            "method": method,
            "shape": list(quantized.shape),
        }
        offsets = np.cumsum([0, *(len(one) for one in written)], dtype=np.int64)
        return cls(np.concatenate(written), offsets, encoding)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return how many lines and samples the image holds."""
        return tuple(int(size) for size in self.encoding["shape"])

    def __getitem__(self, window: tuple[slice, slice]) -> np.ndarray:
        """Return one window of the image, decoding only the blocks it touches.

        Args:
            window: The lines and then the samples to read, each with a start and stop.

        Returns:
            values: The window's values, as float32 between the levels' range.
        """
        block = int(self.encoding["block"])
        across = -(-self.shape[1] // block)
        lines, samples = window
        levels = np.empty(
            (lines.stop - lines.start, samples.stop - samples.start), np.uint8
        )
        offsets = self.offsets[...]
        for row in range(lines.start // block, -(-lines.stop // block)):
            for column in range(samples.start // block, -(-samples.stop // block)):
                at = row * across + column
                held = self.blocks[offsets[at] : offsets[at + 1]].tobytes()
                decoded = np.asarray(Image.open(io.BytesIO(held)).convert("L"))
                top, left = row * block, column * block
                first, last = max(lines.start, top), min(lines.stop, top + block)
                west, east = max(samples.start, left), min(samples.stop, left + block)
                levels[
                    first - lines.start : last - lines.start,
                    west - samples.start : east - samples.start,
                ] = decoded[first - top : last - top, west - left : east - left]
        low, high = float(self.encoding["low"]), float(self.encoding["high"])
        return low + levels.astype(np.float32) * np.float32((high - low) / LEVELS)
