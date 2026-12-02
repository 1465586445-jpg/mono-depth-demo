"""STL mesh loading and deterministic surface point-cloud sampling."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STL_PATH = REPO_ROOT / "STL model" / "the Horse Head.stl"
DEFAULT_POINT_COUNT = 120_000
DEFAULT_TARGET_SIZE = 3.0

_BINARY_STL_DTYPE = np.dtype([
    ("normal", "<f4", (3,)),
    ("vertices", "<f4", (3, 3)),
    ("attribute_byte_count", "<u2"),
])


def load_binary_stl(path: str | Path) -> np.ndarray:
    """Load a binary STL as an (N, 3, 3) float32 triangle array."""
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL file is too small: {path}")

    triangle_count = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + triangle_count * 50
    if len(data) != expected_size:
        raise ValueError(
            f"Invalid binary STL size: got {len(data)}, expected {expected_size} "
            f"for {triangle_count} triangles"
        )
    if triangle_count == 0:
        raise ValueError("STL contains no triangles")

    records = np.frombuffer(
        data, dtype=_BINARY_STL_DTYPE, count=triangle_count, offset=84
    )
    return records["vertices"].astype(np.float32, copy=True)


def _uniform_subsample(
    points: np.ndarray,
    target_count: int,
    surface_area: float,
    seed: int,
    min_spacing_factor: float,
) -> np.ndarray:
    """Greedy Poisson-like filtering with a 3D spatial hash."""
    if len(points) <= target_count:
        return np.arange(len(points))

    mean_spacing = math.sqrt(surface_area / target_count)
    min_spacing = mean_spacing * min_spacing_factor
    min_spacing_sq = min_spacing * min_spacing
    inverse_cell = 1.0 / min_spacing
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ]

    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(points))
    grid: dict[tuple[int, int, int], list[int]] = {}
    kept: list[int] = []

    for index in order:
        x, y, z = points[index]
        cell = (
            math.floor(x * inverse_cell),
            math.floor(y * inverse_cell),
            math.floor(z * inverse_cell),
        )
        accepted = True
        for dx, dy, dz in offsets:
            bucket = grid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz))
            if not bucket:
                continue
            for other_index in bucket:
                ox = points[other_index, 0] - x
                oy = points[other_index, 1] - y
                oz = points[other_index, 2] - z
                if ox * ox + oy * oy + oz * oz < min_spacing_sq:
                    accepted = False
                    break
            if not accepted:
                break

        if accepted:
            grid.setdefault(cell, []).append(int(index))
            kept.append(int(index))
            if len(kept) >= target_count:
                break

    return np.asarray(kept, dtype=np.int64)


def sample_stl_points(
    path: str | Path = DEFAULT_STL_PATH,
    point_count: int = DEFAULT_POINT_COUNT,
    *,
    seed: int = 42,
    target_size: float = DEFAULT_TARGET_SIZE,
    min_spacing_factor: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a spaced, centered Y-up point cloud from an STL surface."""
    if point_count < 1:
        raise ValueError("point_count must be positive")
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    if min_spacing_factor <= 0:
        raise ValueError("min_spacing_factor must be positive")

    triangles = load_binary_stl(path).astype(np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0],
                     triangles[:, 2] - triangles[:, 0])
    area_double = np.linalg.norm(cross, axis=1)
    valid = area_double > 1e-12
    if not valid.any():
        raise ValueError("STL contains no non-degenerate triangles")

    triangles = triangles[valid]
    cross = cross[valid]
    area_double = area_double[valid]
    cumulative_area = np.cumsum(area_double)

    candidate_count = point_count * 4
    rng = np.random.default_rng(seed)
    picks = np.searchsorted(
        cumulative_area, rng.random(candidate_count) * cumulative_area[-1], side="right"
    )
    picks = np.minimum(picks, len(triangles) - 1)
    selected = triangles[picks]

    sqrt_r1 = np.sqrt(rng.random(candidate_count))
    r2 = rng.random(candidate_count)
    w0 = 1.0 - sqrt_r1
    w1 = sqrt_r1 * (1.0 - r2)
    w2 = sqrt_r1 * r2
    points = (selected[:, 0] * w0[:, None]
              + selected[:, 1] * w1[:, None]
              + selected[:, 2] * w2[:, None])

    normals = cross[picks] / area_double[picks, None]

    mins = triangles.min(axis=(0, 1))
    maxs = triangles.max(axis=(0, 1))
    center = (mins + maxs) / 2.0
    scale = target_size / float(np.max(maxs - mins))
    points = (points - center) * scale

    # STL is Z-up; Polyscope is configured Y-up in this application.
    points = np.stack((points[:, 0], points[:, 2], -points[:, 1]), axis=1)
    normals = np.stack((normals[:, 0], normals[:, 2], -normals[:, 1]), axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    surface_area = float(area_double.sum() * 0.5 * scale * scale)
    keep = _uniform_subsample(
        points, point_count, surface_area, seed, min_spacing_factor
    )
    points = points[keep]
    normals = normals[keep]

    key_light = np.array([-0.45, 0.80, 0.55])
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.75, 0.25, -0.45])
    fill_light /= np.linalg.norm(fill_light)
    shade = (0.34
             + 0.56 * np.clip(normals @ key_light, 0.0, 1.0)
             + 0.10 * np.clip(normals @ fill_light, 0.0, 1.0))
    base_color = np.array([0.58, 0.68, 0.80])
    colors = np.clip(shade[:, None] * base_color[None, :], 0.0, 1.0)

    return (np.ascontiguousarray(points, dtype=np.float32),
            np.ascontiguousarray(colors, dtype=np.float32))
