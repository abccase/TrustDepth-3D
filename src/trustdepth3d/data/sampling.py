from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from itertools import pairwise
from numbers import Integral, Real

import numpy as np

from trustdepth3d.data.tum import TUMFrame


def sample_by_time(frames: Sequence[TUMFrame], interval_s: float) -> list[TUMFrame]:
    """Keep the first frame and later frames at least ``interval_s`` apart."""
    if not isinstance(interval_s, (int, float)) or isinstance(interval_s, bool):
        raise ValueError("interval_s must be finite and positive")  # noqa: TRY004 - public API contract
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("interval_s must be finite and positive")
    if any(
        isinstance(frame.timestamp_s, bool)
        or not isinstance(frame.timestamp_s, Real)
        or not math.isfinite(frame.timestamp_s)
        for frame in frames
    ):
        raise ValueError("frame timestamps must be finite real numbers")
    if any(previous.timestamp_s > current.timestamp_s for previous, current in pairwise(frames)):
        raise ValueError("frames must be time-sorted")
    if not frames:
        return []

    sampled = [frames[0]]
    for frame in frames[1:]:
        if frame.timestamp_s >= sampled[-1].timestamp_s + interval_s:
            sampled.append(frame)
    return sampled


def _stable_seed(seed: int, frame_key: str) -> int:
    key_bytes = frame_key.encode("utf-8")
    seed_bytes = str(seed).encode("ascii")
    payload = len(seed_bytes).to_bytes(4, "big") + seed_bytes + len(key_bytes).to_bytes(4, "big") + key_bytes
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def sample_valid_pixels(
    valid_mask: np.ndarray,
    max_pixels: int,
    seed: int,
    frame_key: str,
) -> np.ndarray:
    """Uniformly sample valid ``[pixel_y, pixel_x]`` coordinates without replacement."""
    if valid_mask.ndim != 2 or valid_mask.dtype != np.bool_:
        raise ValueError("valid_mask must be a 2D boolean array")
    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ValueError("max_pixels must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be a non-boolean integer")  # noqa: TRY004 - public API contract
    if not isinstance(frame_key, str):
        raise ValueError("frame_key must be a string")  # noqa: TRY004 - public API contract

    population = np.argwhere(valid_mask)
    if len(population) <= max_pixels:
        return population
    selected = population[np.random.default_rng(_stable_seed(seed, frame_key)).choice(
        len(population), size=max_pixels, replace=False
    )]
    return selected[np.lexsort((selected[:, 1], selected[:, 0]))]
