"""Oriented 2D bounding boxes from masks (itaca_data_gen.obb)."""
import cv2
import numpy as np
import pytest

from itaca_data_gen.obb import oriented_bbox


def test_empty_mask():
    assert oriented_bbox(np.zeros((8, 8), np.uint8)) is None


def test_axis_aligned_matches_bbox_2d():
    m = np.zeros((100, 100), np.uint8)
    m[10:20, 30:70] = 1
    b = oriented_bbox(m)
    assert b["center"] == [50.0, 15.0] and b["size"] == [40.0, 10.0] and b["angle"] == 0.0
    assert b["corners"] == [[30, 10], [70, 10], [70, 20], [30, 20]]


def test_vertical_blob_long_side_first():
    m = np.zeros((100, 100), np.uint8)
    m[10:70, 30:40] = 1
    b = oriented_bbox(m)
    assert b["size"] == [60.0, 10.0] and b["angle"] == -90.0


def test_single_pixel_square():
    m = np.zeros((5, 5), np.uint8)
    m[2, 3] = 1
    b = oriented_bbox(m)
    assert b["size"] == [1.0, 1.0] and b["angle"] == 0.0 and b["corners"][0] == [3.0, 2.0]


@pytest.mark.parametrize("angle", [-75.0, -30.0, 15.0, 30.0, 60.0])
def test_rotated_rectangle(angle):
    m = np.zeros((300, 300), np.uint8)
    cv2.fillConvexPoly(m, np.round(cv2.boxPoints(((150, 150), (160, 40), angle))).astype(np.int32), 1)
    b = oriented_bbox(m)
    assert abs(b["angle"] - angle) < 1.5
    assert b["size"][0] == pytest.approx(160, abs=3) and b["size"][1] == pytest.approx(40, abs=3)
    # every mask pixel (as a unit square) lies inside the box; corners reproduce the rect
    poly = np.array(b["corners"], np.float32)
    ys, xs = np.nonzero(m)
    for px, py in zip(xs[::37], ys[::37], strict=False):
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            assert cv2.pointPolygonTest(poly, (float(px + dx), float(py + dy)), True) >= -1e-2
    ref = cv2.boxPoints((b["center"], b["size"], b["angle"]))
    srt = lambda p: p[np.lexsort((p[:, 1], p[:, 0]))]  # noqa: E731
    np.testing.assert_allclose(srt(ref), srt(poly), atol=0.01)
    # clockwise on screen (y down), starting at the top-left-most corner
    x, y = poly[:, 0], poly[:, 1]
    assert np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) > 0
    assert int(np.argmin(poly.sum(axis=1))) == 0
