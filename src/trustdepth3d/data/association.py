from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class TimedPath:
    timestamp_s: float
    path: Path


def parse_timed_paths(source: Path, sequence_root: Path) -> list[TimedPath]:
    """Parse a TUM timestamp/path listing relative to its sequence root."""
    records: list[TimedPath] = []
    for line_number, raw_line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        columns = line.split()
        if len(columns) != 2:
            raise ValueError(f"{source}: line {line_number}: expected 2 columns")
        try:
            timestamp_s = float(columns[0])
        except ValueError as exc:
            raise ValueError(f"{source}: line {line_number}: invalid timestamp") from exc
        if not isfinite(timestamp_s):
            raise ValueError(f"{source}: line {line_number}: invalid timestamp")
        records.append(TimedPath(timestamp_s, sequence_root / columns[1]))
    return records


def associate_nearest(
    primary: Sequence[TimedPath], secondary: Sequence[TimedPath], max_delta_s: float
) -> list[tuple[TimedPath, TimedPath]]:
    """Match every primary record to its nearest unused secondary record."""
    if not isfinite(max_delta_s) or max_delta_s < 0:
        raise ValueError("max_delta_s must be finite and non-negative")
    if not all(isfinite(record.timestamp_s) for record in (*primary, *secondary)):
        raise ValueError("timestamps must be finite")
    ordered_secondary = sorted(enumerate(secondary), key=lambda item: item[1].timestamp_s)
    sorted_timestamps = [record.timestamp_s for _, record in ordered_secondary]
    candidates = sorted(
        (
            abs(first.timestamp_s - second.timestamp_s),
            first.timestamp_s,
            second.timestamp_s,
            str(first.path),
            str(second.path),
            first_index,
            second_index,
        )
        for first_index, first in enumerate(primary)
        for second_index, second in (
            ordered_secondary[
                bisect_left(sorted_timestamps, first.timestamp_s - max_delta_s) : bisect_right(
                    sorted_timestamps, first.timestamp_s + max_delta_s
                )
            ]
        )
    )
    matches: list[tuple[TimedPath, TimedPath]] = []
    used_primary: set[int] = set()
    used_secondary: set[int] = set()
    for _, _, _, _, _, first_index, second_index in candidates:
        if first_index in used_primary or second_index in used_secondary:
            continue
        used_primary.add(first_index)
        used_secondary.add(second_index)
        matches.append((primary[first_index], secondary[second_index]))
    return sorted(matches, key=lambda match: (match[0].timestamp_s, str(match[0].path)))
