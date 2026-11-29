import math

from src.distance.estimator import DistanceEstimator, calibrate_focal, focal_from_fov

HEIGHTS = {"cone": 0.70, "stop_sign": 0.75}


def test_focal_from_fov_90_degrees():
    # tan(45 deg) = 1 -> focal = half the width
    assert math.isclose(focal_from_fov(1000, 90), 500.0, rel_tol=1e-6)


def test_distance_formula():
    est = DistanceEstimator(HEIGHTS, focal_px=1000)
    # 0.70 m cone appearing 140 px tall at f=1000px -> 0.70*1000/140 = 5 m
    assert math.isclose(est.estimate("cone", 140, 1280), 5.0, rel_tol=1e-6)


def test_closer_object_has_bigger_box():
    est = DistanceEstimator(HEIGHTS, focal_px=1000)
    assert est.estimate("cone", 200, 1280) < est.estimate("cone", 100, 1280)


def test_unknown_class_or_empty_box_returns_none():
    est = DistanceEstimator(HEIGHTS, focal_px=1000)
    assert est.estimate("dog", 100, 1280) is None
    assert est.estimate("cone", 0, 1280) is None


def test_max_distance_drops_far_readings():
    est = DistanceEstimator(HEIGHTS, focal_px=1000, max_distance_m=10)
    assert est.estimate("cone", 10, 1280) is None   # 0.70*1000/10 = 70 m, out of range
    assert est.estimate("cone", 140, 1280) == 5.0   # 5 m, within range


def test_calibration_roundtrip():
    f = calibrate_focal(known_distance_m=5.0, real_height_m=0.70, bbox_height_px=140)
    est = DistanceEstimator(HEIGHTS, focal_px=f)
    assert math.isclose(est.estimate("cone", 140, 1280), 5.0, rel_tol=1e-6)
