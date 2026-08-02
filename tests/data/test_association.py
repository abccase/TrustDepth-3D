from pathlib import Path

import pytest

from trustdepth3d.data.association import TimedPath, associate_nearest, parse_timed_paths


def test_parse_timed_paths_skips_comments_and_blank_lines_and_resolves_relative_paths(
    tmp_path: Path,
) -> None:
    listing = tmp_path / "rgb.txt"
    listing.write_text("\n# comment\n1.25 rgb/frame.png\n  \n", encoding="utf-8")

    assert parse_timed_paths(listing, tmp_path) == [
        TimedPath(timestamp_s=1.25, path=tmp_path / "rgb/frame.png")
    ]


def test_parse_timed_paths_reports_source_line_for_invalid_column_count(tmp_path: Path) -> None:
    listing = tmp_path / "depth.txt"
    listing.write_text("# comment\n1.0 depth.png extra\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        parse_timed_paths(listing, tmp_path)


def test_parse_timed_paths_reports_source_line_for_invalid_timestamp(tmp_path: Path) -> None:
    listing = tmp_path / "depth.txt"
    listing.write_text("# comment\nnot-a-timestamp depth.png\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"depth\.txt: line 2"):
        parse_timed_paths(listing, tmp_path)


@pytest.mark.parametrize("timestamp", ["nan", "inf"])
def test_parse_timed_paths_rejects_nonfinite_timestamp_with_source_line(
    tmp_path: Path, timestamp: str
) -> None:
    listing = tmp_path / "depth.txt"
    listing.write_text(f"# comment\n{timestamp} depth.png\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"depth\.txt: line 2"):
        parse_timed_paths(listing, tmp_path)


def test_associate_nearest_matches_only_within_inclusive_threshold() -> None:
    primary = [TimedPath(0.00, Path("p0")), TimedPath(0.10, Path("p1"))]
    secondary = [TimedPath(0.01, Path("s0")), TimedPath(0.13, Path("s1"))]

    assert associate_nearest(primary, secondary, 0.02) == [(primary[0], secondary[0])]


def test_associate_nearest_accepts_an_exact_threshold_boundary() -> None:
    primary = [TimedPath(0.00, Path("p0"))]
    secondary = [TimedPath(0.02, Path("s0"))]

    assert associate_nearest(primary, secondary, 0.02) == [(primary[0], secondary[0])]


@pytest.mark.parametrize("threshold", [-0.02, float("nan")])
def test_associate_nearest_rejects_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="max_delta_s must be finite and non-negative"):
        associate_nearest([], [], threshold)


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), -float("inf")])
def test_associate_nearest_rejects_nonfinite_primary_or_secondary_timestamp(timestamp: float) -> None:
    finite = TimedPath(0.0, Path("finite"))
    invalid = TimedPath(timestamp, Path("invalid"))

    with pytest.raises(ValueError, match="timestamps must be finite"):
        associate_nearest([invalid], [finite], 0.02)
    with pytest.raises(ValueError, match="timestamps must be finite"):
        associate_nearest([finite], [invalid], 0.02)


def test_associate_nearest_never_reuses_a_secondary_record() -> None:
    primary = [TimedPath(0.00, Path("p0")), TimedPath(0.01, Path("p1"))]
    secondary = [TimedPath(0.005, Path("s0"))]

    assert associate_nearest(primary, secondary, 0.02) == [(primary[0], secondary[0])]


def test_associate_nearest_prefers_global_minimum_delta_when_edges_compete() -> None:
    primary = [TimedPath(0.000, Path("p0")), TimedPath(0.010, Path("p1"))]
    secondary = [TimedPath(0.001, Path("s0")), TimedPath(-0.019, Path("s1"))]

    assert associate_nearest(primary, secondary, 0.02) == [(primary[0], secondary[0])]


def test_associate_nearest_breaks_equal_distance_ties_by_secondary_timestamp() -> None:
    primary = [TimedPath(0.0, Path("p0"))]
    secondary = [TimedPath(0.01, Path("right")), TimedPath(-0.01, Path("left"))]

    assert associate_nearest(primary, secondary, 0.01) == [(primary[0], secondary[1])]
