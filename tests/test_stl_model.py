"""STL surface sampling acceptance checks."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from stl_model import DEFAULT_STL_PATH, sample_stl_points  # noqa: E402

results = []


def record(name, ok, detail):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def nearest_neighbor_distances(points):
    distances = []
    for start in range(0, len(points), 256):
        chunk = points[start:start + 256]
        delta = chunk[:, None, :] - points[None, :, :]
        squared = np.einsum("ijk,ijk->ij", delta, delta)
        squared[np.arange(len(chunk)), np.arange(start, start + len(chunk))] = np.inf
        distances.extend(np.sqrt(squared.min(axis=1)))
    return np.asarray(distances)


def main():
    if not DEFAULT_STL_PATH.exists():
        record("STL asset exists", False, str(DEFAULT_STL_PATH))
    else:
        record("STL asset exists", True, str(DEFAULT_STL_PATH))
        points, colors = sample_stl_points(DEFAULT_STL_PATH, point_count=20_000)
        points2, colors2 = sample_stl_points(DEFAULT_STL_PATH, point_count=20_000)

        record("fixed point count", points.shape == (20_000, 3), str(points.shape))
        record("float32 output", points.dtype == np.float32 and colors.dtype == np.float32,
               f"{points.dtype}/{colors.dtype}")
        record("finite geometry", np.isfinite(points).all(), str(bool(np.isfinite(points).all())))
        record("color range", colors.shape == points.shape and colors.min() >= 0 and colors.max() <= 1,
               f"shape={colors.shape} range=[{colors.min():.3f}, {colors.max():.3f}]")
        dimensions = points.max(axis=0) - points.min(axis=0)
        record("normalized size", 2.8 < float(dimensions.max()) <= 3.0001,
               f"dimensions={dimensions}")
        record("deterministic sampling", np.array_equal(points, points2) and np.array_equal(colors, colors2),
               "same seed produces identical arrays")

        spacing_points, _ = sample_stl_points(DEFAULT_STL_PATH, point_count=5_000)
        nearest = nearest_neighbor_distances(spacing_points)
        spacing_cv = float(nearest.std() / nearest.mean())
        record("uniform neighbor spacing", spacing_cv < 0.25,
               f"CV={spacing_cv:.3f} min={nearest.min():.5f} max={nearest.max():.5f}")

    passed = sum(ok for _, ok in results)
    total = len(results)
    print("=" * 40)
    print(f"SUMMARY: {passed}/{total} checks passed -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
