import pytest

from src.app import frame_time, parse_args


class FakeCap:
    def __init__(self, msec):
        self.msec = msec

    def get(self, prop):
        return self.msec


def test_video_uses_media_time():
    assert frame_time(FakeCap(1500.0), "video", 45, 30.0, 1.4) == pytest.approx(1.5)


def test_video_falls_back_to_frame_index_when_pos_msec_missing():
    assert frame_time(FakeCap(0.0), "video", 60, 30.0, 1.9) == pytest.approx(2.0)


def test_video_falls_back_when_pos_msec_not_monotonic():
    assert frame_time(FakeCap(1000.0), "video", 45, 30.0, 1.4) == pytest.approx(1.5)


def test_live_uses_monotonic(monkeypatch):
    import src.app as app
    monkeypatch.setattr(app.time, "monotonic", lambda: 123.0)
    assert frame_time(FakeCap(9999.0), "live", 5, 30.0, None) == 123.0


def test_cli_defaults_and_stride_validation():
    a = parse_args([])
    assert (a.camera, a.det_imgsz, a.depth_imgsz, a.depth_stride, a.conf) == (0, 480, 384, 2, 0.35)
    with pytest.raises(SystemExit):
        parse_args(["--depth-stride", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--camera", "1", "--source", "x.mp4"])


def test_range_mode_raw_by_default_cal_when_scaled():
    assert parse_args([]).range_mode == "RAW"
    assert parse_args(["--depth-scale", "1.6"]).range_mode == "CAL"


def test_calib_json_must_match_depth_imgsz(tmp_path):
    from src.bench import save_calibration
    p = tmp_path / "cal.json"
    save_calibration(p, 1.631, 384, 5, 0.355)
    a = parse_args(["--calib", str(p)])
    assert a.depth_scale == pytest.approx(1.631) and a.range_mode == "CAL"
    with pytest.raises(SystemExit):
        parse_args(["--calib", str(p), "--depth-imgsz", "768"])
