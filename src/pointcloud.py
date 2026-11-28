"""Stage 4: point cloud back-projection from metric depth + BGR frame.

Public interface (used by Stage 5 UI):
    backproject(depth, bgr_frame, fov_deg=60.0, stride=4, z_min=0.1, z_max=10.0)
        -> (pts, cols)
        pts:  float32 (N, 3) camera coordinates in meters: x right, y up, z forward
        cols: float32 (N, 3) RGB in [0, 1]
    save_ply(path, pts, cols) -> None   # offline inspection helper (binary little-endian PLY)

Convention notes:
  - Intrinsics are derived per frame size: fx = fy = W / (2*tan(radians(fov_deg)/2)),
    cx = W/2, cy = H/2.
  - Pinhole model: z = depth; x = (u-cx)*z/fx; y = -(v-cy)*z/fy. The y axis is
    negated so that image rows (downward) map to an upright point cloud (y up).
  - Pixels with non-finite depth, depth <= z_min, or depth > z_max are dropped.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def backproject(depth: np.ndarray, bgr_frame: np.ndarray, fov_deg: float = 60.0,
                stride: int = 4, z_min: float = 0.1, z_max: float = 10.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """Back-project a strided pixel grid into a colored 3D point cloud.

    Args:
        depth: (H, W) float metric depth in meters, aligned to bgr_frame.
        bgr_frame: (H, W, 3) BGR uint8 image (OpenCV convention).
        fov_deg: horizontal field of view in degrees; fx = fy derived from it.
        stride: grid sampling step (depth[::stride, ::stride]).
        z_min: points with depth <= z_min are dropped.
        z_max: points with depth > z_max are dropped.

    Returns:
        pts: float32 (N, 3), camera coordinates in meters (x right, y up, z forward).
        cols: float32 (N, 3), RGB in [0, 1].
    """
    depth = np.asarray(depth, dtype=np.float32)
    frame = np.asarray(bgr_frame)
    if depth.ndim != 2:
        raise ValueError(f"depth must be (H, W), got shape {depth.shape}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"bgr_frame must be (H, W, 3), got shape {frame.shape}")
    if frame.shape[:2] != depth.shape:
        raise ValueError(
            f"depth/frame size mismatch: depth {depth.shape} vs frame {frame.shape[:2]}"
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if not (0.0 < fov_deg < 180.0):
        raise ValueError(f"fov_deg must be in (0, 180), got {fov_deg}")

    h, w = depth.shape
    fx = fy = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx, cy = w / 2.0, h / 2.0

    # Strided grid sampling; pixel coordinates are strided the same way.
    z = depth[::stride, ::stride]
    v, u = np.indices(z.shape)  # row/col indices within the sampled grid
    u = (u * stride).astype(np.float32)
    v = (v * stride).astype(np.float32)

    valid = np.isfinite(z) & (z > z_min) & (z <= z_max)
    z_v = z[valid].astype(np.float32)
    u_v = u[valid]
    v_v = v[valid]

    # Pinhole back-projection; y negated (image rows down -> display y up).
    x = (u_v - np.float32(cx)) * z_v / np.float32(fx)
    y = -(v_v - np.float32(cy)) * z_v / np.float32(fy)
    pts = np.stack((x, y, z_v), axis=1).astype(np.float32, copy=False)

    bgr = frame[::stride, ::stride][valid].astype(np.float32) / np.float32(255.0)
    cols = np.ascontiguousarray(bgr[:, ::-1], dtype=np.float32)  # BGR -> RGB
    return pts, cols


def save_ply(path: str | Path, pts: np.ndarray, cols: np.ndarray) -> None:
    """Export a colored point cloud as a binary little-endian PLY file."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(cols, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(f"pts/cols length mismatch: {pts.shape[0]} vs {cols.shape[0]}")
    n = pts.shape[0]
    rgb = (np.clip(cols, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    vertex_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    vertices = np.empty(n, dtype=vertex_dtype)
    vertices["x"], vertices["y"], vertices["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        vertices.tofile(f)
