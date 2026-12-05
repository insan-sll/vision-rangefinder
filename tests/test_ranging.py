import numpy as np
import pytest

from src.ranging import KalmanConfig, RangeKalman1D, TrackRangeManager, center_patch_box, sample_box_depth


def test_inner_box_median_ignores_border_and_invalid():
    d = np.full((100, 100), 9.0, np.float32)
    d[30:70, 30:70] = 2.0                 # object
    d[48:52, 48:52] = np.nan              # holes inside the object
    d[45, 45] = -1.0
    assert sample_box_depth(d, (20, 20, 80, 80), inner_ratio=0.4) == pytest.approx(2.0)


def test_small_box_returns_none():
    d = np.ones((100, 100), np.float32)
    assert sample_box_depth(d, (50, 50, 54, 54)) is None


def test_box_outside_frame_is_clipped_or_none():
    d = np.ones((100, 100), np.float32)
    assert sample_box_depth(d, (200, 200, 300, 300)) is None
    assert sample_box_depth(d, (-50, -50, 150, 150)) == pytest.approx(1.0)


def test_center_patch_scales_with_fov():
    narrow = center_patch_box((720, 1280), hfov_deg=35)
    wide = center_patch_box((720, 1280), hfov_deg=70)
    assert (narrow[2] - narrow[0]) == pytest.approx(2 * (wide[2] - wide[0]))
    assert (wide[0] + wide[2]) / 2 == 640


def test_converges_to_constant_range():
    rng = np.random.default_rng(0)
    f = RangeKalman1D()
    est, raw = [], []
    for i in range(200):
        z = 2.0 + rng.normal(0, 0.1)
        f.update(z, t=i * 0.1)
        est.append(f.x[0])
        raw.append(z)
    tail = slice(100, None)
    assert np.mean(est[tail]) == pytest.approx(2.0, abs=0.03)
    assert np.std(est[tail]) < np.std(raw[tail])  # actually smooths


def test_tracks_closing_velocity():
    f = RangeKalman1D()
    for i in range(60):
        t = i * 0.1
        f.update(5.0 - 0.5 * t, t)
    assert f.x[1] == pytest.approx(-0.5, abs=0.05)  # negative = closing


def _settled(z=2.0, n=30, dt=0.1):
    f = RangeKalman1D()
    for i in range(n):
        f.update(z, i * dt)
    return f, n * dt


def test_single_spike_is_gated():
    f, t = _settled()
    assert f.update(6.0, t) is False
    assert f.x[0] == pytest.approx(2.0, abs=0.05)
    assert f.rejects == 1


def test_reinit_after_consecutive_rejections():
    f, t = _settled()
    n = f.cfg.max_rejects
    results = [f.update(6.0, t + 0.1 * k) for k in range(n)]
    assert results == [False] * (n - 1) + [True]
    assert f.x[0] == pytest.approx(6.0) and f.x[1] == 0.0 and f.rejects == 0


def test_large_dt_stall_resets():
    f, t = _settled()
    f.update(3.0, t + f.cfg.dt_reset + 0.5)
    assert f.x[0] == pytest.approx(3.0) and f.x[1] == 0.0 and f.t_init == f.t


def test_init_state_and_covariance():
    f = RangeKalman1D()
    f.init(4.0, 0.0)
    assert f.x[1] == 0.0
    assert f.P[1, 1] == f.cfg.v0_var
    assert f.P[0, 0] == pytest.approx((0.1 * 4.0) ** 2)


def test_measurement_variance_floor():
    f = RangeKalman1D(KalmanConfig(r_min=0.01))
    assert f.meas_var(0.05) == 0.01
    assert f.meas_var(10.0) == pytest.approx(1.0)


def test_process_noise_scales_with_dt():
    a, b = RangeKalman1D(), RangeKalman1D()
    a.init(2.0, 0.0)
    b.init(2.0, 0.0)
    a.predict(0.05)
    b.predict(0.5)
    assert b.P[0, 0] > a.P[0, 0]
    for f in (a, b):
        assert np.allclose(f.P, f.P.T) and np.all(np.linalg.eigvalsh(f.P) >= 0)


def test_velocity_hidden_until_track_age():
    f = RangeKalman1D()
    f.update(2.0, 0.0)
    f.update(2.0, 0.5)
    assert not f.velocity_visible()
    f.update(2.0, 1.0)
    assert f.velocity_visible()


def test_manager_predict_only_on_skipped_frames():
    m = TrackRangeManager()
    e0 = m.step(1, 0.0, 0, 2.0)
    p_before = m._filters[1].P[0, 0]
    e1 = m.step(1, 0.1, 1, None)       # depth skipped
    assert e0.measured and not e1.measured and e1.nis is None
    assert m._filters[1].P[0, 0] > p_before  # uncertainty grows, no fake update


def test_manager_unmeasured_new_track_has_no_estimate():
    e = TrackRangeManager().step(7, 0.0, 0, None)
    assert e.range_m is None and e.velocity_mps is None


def test_manager_evicts_by_frames():
    m = TrackRangeManager(ttl_frames=30)
    m.step(1, 0.0, 0, 2.0)
    m.step(2, 0.0, 0, 3.0)
    m.step(2, 1.0, 25, 3.0)
    m.evict(31)
    assert len(m) == 1 and 2 in m._filters
