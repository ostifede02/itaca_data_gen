"""Oriented (rotated) 2D bounding boxes from binary masks.

Depends on numpy + OpenCV only, so it is importable both in the backend and inside Blender's Python.

Pixel convention (same as the axis-aligned ``bbox_2d`` / COCO): pixel ``(x, y)`` covers the square
``[x, x+1) x [y, y+1)``. The box returned here is the minimum-area rectangle enclosing the *pixel squares*
of the mask (not just the pixel centres), so for an axis-aligned blob it coincides with ``bbox_2d``.

Returned dict::

    {"center": [cx, cy], "size": [w, h], "angle": a, "corners": [[x, y] * 4]}

* ``w >= h`` (``w`` is the long side),
* ``angle`` in degrees, in ``[-90, 90)`` (``[-45, 45)`` for squares): rotation of the long side from the
  image +x axis, positive clockwise on screen (image y points down) — same as OpenCV's ``RotatedRect``, so
  ``cv2.boxPoints(((cx, cy), (w, h), a))`` reproduces ``corners``,
* ``corners`` are ordered clockwise on screen, starting from the corner with the smallest ``x + y``.
"""
from __future__ import annotations

import cv2
import numpy as np

_CORNER_OFFSETS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


def oriented_bbox(mask: np.ndarray) -> dict | None:
    """Minimum-area rotated rectangle around the non-zero pixels of ``mask`` (None if empty)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    # the min-area rectangle of the union of pixel squares = that of the corners of the hull's pixels
    hull = cv2.convexHull(pts).reshape(-1, 2)
    corners = (hull[:, None, :] + _CORNER_OFFSETS[None]).reshape(-1, 2)
    (cx, cy), (w, h), a = cv2.minAreaRect(corners)
    if w < h:
        w, h, a = h, w, a + 90.0
    a = (a + 90.0) % 180.0 - 90.0
    if abs(w - h) < 1e-3:  # square: any multiple of 90 deg is equivalent, keep it in [-45, 45)
        a = (a + 45.0) % 90.0 - 45.0
    box = cv2.boxPoints(((cx, cy), (w, h), a)).astype(np.float64)
    start = int(np.argmin(box.sum(axis=1)))
    box = np.roll(box, -start, axis=0)
    # cv2.boxPoints order is consistent but make the on-screen winding explicitly clockwise
    # (shoelace area > 0 in a y-down frame means clockwise on screen)
    if _signed_area(box) < 0:
        box = np.concatenate([box[:1], box[1:][::-1]])
    r = lambda v: round(float(v), 3)  # noqa: E731
    return {"center": [r(cx), r(cy)], "size": [r(w), r(h)], "angle": r(a),
            "corners": [[r(x), r(y)] for x, y in box]}


def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
