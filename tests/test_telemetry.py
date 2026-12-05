import csv

import pytest

from src.bench import compare_models, fit_scale, load_calibration, load_points, loo_evaluate, save_calibration, to_markdown
from src.telemetry import BENCH_COLUMNS, SESSION_COLUMNS, CsvLogger


def test_session_schema_has_phase2_fields():
    for col in ("timebase", "measured", "range_source_ts_s", "range_host_rx_ts_s", "range_valid", "range_source"):
        assert col in SESSION_COLUMNS


def test_logger_writes_only_when_enabled(tmp_path):
    log = CsvLogger(tmp_path, SESSION_COLUMNS)
    log.write(timestamp_s=0.0, track_id=1)          # disabled: dropped
    path = log.start()
    log.write(timestamp_s=1.23456, timebase="video", frame_id=3, track_id=2, range_m=None, measured=1)
    log.stop()
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 1
    assert list(rows[0]) == SESSION_COLUMNS
    assert rows[0]["timestamp_s"] == "1.2346" and rows[0]["range_m"] == "" and rows[0]["timebase"] == "video"


def test_logger_rejects_unknown_column(tmp_path):
    with CsvLogger(tmp_path, SESSION_COLUMNS) as log:
        log.start()
        with pytest.raises(ValueError):
            log.write(bogus=1)


def test_toggle(tmp_path):
    log = CsvLogger(tmp_path, SESSION_COLUMNS)
    assert log.toggle() is True and log.enabled
    assert log.toggle() is False and not log.enabled


def _bench_csv(tmp_path, scale=1.2, true=(0.5, 1.0, 1.5, 2.0, 3.0), n=4):
    log = CsvLogger(tmp_path, BENCH_COLUMNS, prefix="bench")
    p = log.start()
    for d in true:
        for k in range(n):
            log.write(timestamp_s=float(k), timebase="live", frame_id=k, true_m=d, raw_range_m=scale * d, depth_imgsz=384)
    log.stop()
    return p


def test_fit_scale_is_median_ratio():
    import numpy as np
    assert fit_scale(np.array([1.0, 2.4, 9.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.2)


def test_loo_exact_on_pure_scale(tmp_path):
    s, rows = loo_evaluate(load_points(str(_bench_csv(tmp_path)))[0])
    assert s == pytest.approx(1.2)
    assert len(rows) == 5 and all(abs(r.error_m) < 1e-9 for r in rows)


def test_loo_point_does_not_grade_itself():
    pts = {1.0: [1.0], 2.0: [2.0], 3.0: [6.0]}   # third point is 2x off
    _, rows = loo_evaluate(pts)
    bad = rows[2]
    assert bad.scaled_m == pytest.approx(6.0)      # s fitted on the other two = 1.0
    assert bad.error_m == pytest.approx(3.0)


def test_loo_needs_three_points():
    with pytest.raises(ValueError):
        loo_evaluate({1.0: [1.0], 2.0: [2.0]})


def test_markdown_lists_every_point(tmp_path):
    s, rows = loo_evaluate(load_points(str(_bench_csv(tmp_path)))[0])
    md = to_markdown(s, rows)
    assert md.count("\n| ") == 5 + 1  # header + 5 data rows


def test_csv_records_depth_imgsz(tmp_path):
    pts, imgsz = load_points(str(_bench_csv(tmp_path)))
    assert imgsz == 384 and len(pts) == 5


def test_scale_wins_on_real_benchmark_shape():
    # Medians from the live EMEET run (depth imgsz 384): compressed mid-range, overshoot at 3 m.
    real = {0.5: [1.052], 1.0: [1.631], 1.5: [2.018], 2.0: [2.237], 3.0: [5.257]}
    mae = compare_models(real)
    assert min(mae, key=mae.get) == "scale"
    assert mae["scale"] == pytest.approx(0.355, abs=0.002)


def test_affine_recovers_pure_affine_data():
    pts = {d: [1.5 * d + 0.4] for d in (0.5, 1.0, 1.5, 2.0, 3.0)}
    assert compare_models(pts)["affine"] == pytest.approx(0.0, abs=1e-9)


def test_calibration_roundtrip(tmp_path):
    p = tmp_path / "cal.json"
    save_calibration(p, 1.631, 384, 5, 0.355)
    cal = load_calibration(p)
    assert cal["scale"] == pytest.approx(1.631) and cal["depth_imgsz"] == 384


def test_calibration_rejects_bad_files(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"model": "scale", "scale": -1, "depth_imgsz": 384}')
    with pytest.raises(ValueError):
        load_calibration(p)
