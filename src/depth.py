"""Stage 3: monocular depth inference layer (YOLO26m-depth).

Public interface (used by Stage 4 point cloud and Stage 5 UI):
    DepthEstimator(weights=None, imgsz=768, device=0, half=True)
    infer(bgr_frame) -> np.ndarray (H, W) float32 metric depth, aligned to input frame
    DepthEstimator.colorize(depth, vmin=0.0, vmax=10.0) -> np.ndarray (H, W, 3) BGR uint8

Weights live in models/yolo26m-depth.pt. On first run the official
Ultralytics weights are downloaded automatically and relocated there.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "yolo26m-depth.pt"


class _HalfDeprecationFilter(logging.Filter):
    """Drop ultralytics' per-call "'half' is deprecated" spam (we use half=True per call)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "'half' is deprecated" not in record.getMessage()


class DepthEstimator:
    """YOLO26m-depth wrapper: metric depth inference + fixed-range colorization."""

    _half_warning_filtered = False

    def __init__(self, weights: str | Path | None = None, imgsz: int = 768,
                 device: int = 0, half: bool = True) -> None:
        from ultralytics import YOLO  # heavy import, kept out of module scope
        from ultralytics.utils import LOGGER

        if half and not DepthEstimator._half_warning_filtered:
            LOGGER.addFilter(_HalfDeprecationFilter())
            DepthEstimator._half_warning_filtered = True

        self.imgsz = imgsz
        self.device = device
        self.half = half
        weights_path = self._resolve_weights(Path(weights) if weights else DEFAULT_WEIGHTS)
        self.model = YOLO(str(weights_path))

    @staticmethod
    def _resolve_weights(path: Path) -> Path:
        """Return local weights path; auto-download then relocate to models/ if missing."""
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ultralytics downloads "<name>" into the current working directory.
        from ultralytics import YOLO

        YOLO(path.name)  # triggers the official download
        downloaded = Path.cwd() / path.name
        if downloaded.exists():
            shutil.move(str(downloaded), str(path))
        if not path.exists():
            raise FileNotFoundError(f"weights not found and download failed: {path}")
        return path

    def infer(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Run depth inference. Returns (H, W) float32 metric depth aligned to input frame."""
        h, w = bgr_frame.shape[:2]
        results = self.model(
            bgr_frame, imgsz=self.imgsz, device=self.device, half=self.half, verbose=False
        )
        depth = np.asarray(results[0].depth.data.cpu().numpy(), dtype=np.float32)
        if depth.shape != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth

    @staticmethod
    def colorize(depth: np.ndarray, vmin: float = 0.0, vmax: float = 10.0) -> np.ndarray:
        """Fixed-range metric colorization -> (H, W, 3) BGR uint8.

        Fixed vmin/vmax keeps the color->distance mapping stable across frames.
        Invalid pixels (depth <= 0) are rendered black. Falls back to a plain
        cv2.applyColorMap implementation if ultralytics' helper is unusable.
        """
        try:
            from ultralytics.utils.plotting import colorize_depth

            return colorize_depth(depth, vmin=vmin, vmax=vmax, cmap="inferno", mode="metric")
        except Exception:
            d = np.asarray(depth, dtype=np.float32)
            valid = d > 0
            rng = max(vmax - vmin, 1e-6)
            dn = np.clip((d - vmin) / rng, 0.0, 1.0)
            idx = (dn * 255).astype(np.uint8)
            color = cv2.applyColorMap(idx, cv2.COLORMAP_INFERNO)  # BGR
            color[~valid] = 0
            return color
