"""Pruebas de PoseEstimator: con un landmarker falso y con el modelo real local."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from coach.pose import PoseEstimator

MODELS = Path(__file__).resolve().parents[1] / "models"
LITE = MODELS / "pose_landmarker_lite.task"


def _lm(i):
    return SimpleNamespace(x=i / 100, y=i / 200, z=-i / 300, visibility=0.9, presence=0.8)


class FakeLandmarker:
    def __init__(self, with_pose=True):
        self.timestamps = []
        self.with_pose = with_pose
        self.closed = False

    def detect_for_video(self, mp_image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        poses = [[_lm(i) for i in range(33)]] if self.with_pose else []
        return SimpleNamespace(pose_landmarks=poses)

    def close(self):
        self.closed = True


FRAME = np.zeros((72, 128, 3), dtype=np.uint8)


def test_pose_timestamps_strictly_increasing():
    fake = FakeLandmarker()
    est = PoseEstimator(LITE if LITE.exists() else Path(__file__), landmarker=fake)
    for t in [100, 100, 100, 90, 50, 101, 101, 300]:
        est.detect(FRAME, t)
    ts = fake.timestamps
    assert ts == [100, 101, 102, 103, 104, 105, 106, 300]
    assert all(b > a for a, b in zip(ts, ts[1:]))


def test_detect_returns_33x5_from_fake_result():
    est = PoseEstimator(Path(__file__), landmarker=FakeLandmarker())
    out = est.detect(FRAME, 10)
    assert out.shape == (33, 5)
    assert out.dtype.kind == "f"
    np.testing.assert_allclose(out[5], [0.05, 0.025, -5 / 300, 0.9, 0.8])


def test_detect_none_when_no_pose():
    est = PoseEstimator(Path(__file__), landmarker=FakeLandmarker(with_pose=False))
    assert est.detect(FRAME, 10) is None


def test_close_is_idempotent():
    fake = FakeLandmarker()
    est = PoseEstimator(Path(__file__), landmarker=fake)
    est.close()
    est.close()
    assert fake.closed


def test_detect_after_close_raises_clear_error():
    est = PoseEstimator(Path(__file__), landmarker=FakeLandmarker())
    est.close()
    with pytest.raises(RuntimeError, match="cerrado"):
        est.detect(FRAME, 10)


def test_missing_model_raises_clear_error(tmp_path):
    missing = tmp_path / "no_existe.task"
    with pytest.raises(FileNotFoundError, match="no_existe.task"):
        PoseEstimator(missing)


@pytest.mark.skipif(not LITE.exists(), reason="falta el modelo local pose_landmarker_lite.task")
def test_real_model_black_frame():
    est = PoseEstimator(LITE)
    try:
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        for t in (0, 33):
            out = est.detect(black, t)
            assert out is None
    finally:
        est.close()
