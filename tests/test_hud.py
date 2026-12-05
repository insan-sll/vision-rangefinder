import numpy as np
import pytest

from src.hud import DEPTH_CLAMP_M, depth_display_range, depth_to_u8


def test_outlier_pixels_do_not_stretch_range():
    d = np.full((100, 100), 2.0, np.float32)
    d[:50] = 4.0
    d[0, :5] = 140.0                     # a few far outliers (e.g. sky / clamp ceiling)
    lo, hi = depth_display_range(d)
    assert lo == pytest.approx(2.0) and hi == pytest.approx(4.0)


def test_range_bounded_by_metric_clamp():
    d = np.linspace(0.01, 80.0, 10000, dtype=np.float32).reshape(100, 100)
    lo, hi = depth_display_range(d)
    assert DEPTH_CLAMP_M[0] <= lo < hi <= DEPTH_CLAMP_M[1]


def test_flat_scene_keeps_usable_span():
    lo, hi = depth_display_range(np.full((10, 10), 1.5, np.float32))
    assert hi - lo >= 0.1


def test_all_invalid_falls_back_to_clamp():
    assert depth_display_range(np.full((4, 4), np.nan, np.float32)) == DEPTH_CLAMP_M


def test_near_is_bright_and_nan_is_far():
    d = np.array([[1.0, 3.0, np.nan]], np.float32)
    u = depth_to_u8(d, 1.0, 3.0)
    assert u.dtype == np.uint8 and u[0, 0] == 255 and u[0, 1] == 0 and u[0, 2] == 0


def test_outdoor_scene_keeps_far_range():
    d = np.linspace(8.0, 60.0, 10000, dtype=np.float32).reshape(100, 100)
    lo, hi = depth_display_range(d)
    assert lo < 10.0 and hi > 50.0          # an indoor-only clamp would flatten this scene


def test_label_chip_stays_inside_frame():
    from src.hud import _text
    img = np.zeros((100, 600, 3), np.uint8)
    _text(img, "#2 person | Z 3.10m | +0.02m/s", (580, 50))   # would overflow the right edge
    assert img[:, -2:].sum() == 0          # right margin clear: chip was shifted left
    assert img[:, 300:590].any()            # and it is still drawn


def test_place_label_avoids_overlap():
    from src.hud import place_label
    occ = []
    a = place_label(100, 200, 150, 20, occ, 720)
    b = place_label(110, 200, 150, 20, occ, 720)   # same row, overlapping x -> must move
    assert a == (100, 200) and b != a
    r1, r2 = occ
    assert r1[3] <= r2[1] or r2[3] <= r1[1]        # vertically disjoint


def test_place_label_respects_status_bar_and_bottom():
    from src.hud import place_label
    occ = []
    x, y = place_label(10, 35, 100, 20, occ, 720)
    assert occ[-1][1] >= 30
    x, y = place_label(10, 719, 100, 20, occ, 720)
    assert occ[-1][3] <= 720 or (x, y) == (10, 719)
