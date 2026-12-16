"""Leer un clip: tiempos del video, escala, orientación y archivos que no sirven."""

import cv2
import numpy as np
import pytest

from dartapp.video import ClipProblem, read_clip
from test_throws import CFG


class FakePose:
    """Anota lo que recibe y devuelve los landmarks que se le den."""

    def __init__(self, landmarks=np.full((33, 5), 0.5)):
        self.landmarks = landmarks
        self.shapes = []

    def detect(self, frame_bgr, t_ms):
        self.shapes.append(frame_bgr.shape)
        return self.landmarks


def make_video(path, size=(640, 360), fps=30.0, seconds=1.0):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert out.isOpened()
    for i in range(round(fps * seconds)):
        out.write(np.full((size[1], size[0], 3), (i * 4) % 255, np.uint8))
    out.release()
    return path


def test_resizes_and_keeps_video_time(tmp_path):
    pose = FakePose()
    frames = read_clip(make_video(tmp_path / "a.mp4", (1920, 1080)), pose, CFG)
    assert {(f.width, f.height) for f in frames} == {(1280, 720)}
    assert set(pose.shapes) == {(720, 1280, 3)}
    gaps = np.diff([f.t_capture_ms for f in frames])
    assert len(frames) == 30 and gaps.min() >= 32 and gaps.max() <= 35


def test_small_video_is_not_enlarged(tmp_path):
    frames = read_clip(make_video(tmp_path / "a.mp4", (640, 360)), FakePose(), CFG)
    assert (frames[0].width, frames[0].height) == (640, 360)


def test_drops_to_30fps(tmp_path):
    frames = read_clip(make_video(tmp_path / "a.mp4", fps=60.0), FakePose(), CFG)
    assert 29 <= len(frames) <= 31


def test_vertical_clip(tmp_path):
    frames = read_clip(make_video(tmp_path / "a.mp4", (1080, 1920), seconds=0.2), FakePose(), CFG)
    assert (frames[0].width, frames[0].height) == (720, 1280)


def test_missing_pose_becomes_nan(tmp_path):
    class Blinks(FakePose):
        def detect(self, frame_bgr, t_ms):
            super().detect(frame_bgr, t_ms)
            return None if len(self.shapes) == 2 else self.landmarks

    frames = read_clip(make_video(tmp_path / "a.mp4", seconds=0.2), Blinks(), CFG)
    assert frames[1].landmarks.shape == (33, 5) and np.isnan(frames[1].landmarks).all()
    assert not np.isnan(frames[0].landmarks).any()


def test_reports_progress(tmp_path):
    seen = []
    read_clip(make_video(tmp_path / "a.mp4"), FakePose(), CFG, seen.append)
    assert seen == sorted(seen) and 0 < seen[0] and 0.95 <= seen[-1] <= 1.0


def test_rejects_not_a_video(tmp_path):
    path = tmp_path / "a.mp4"
    path.write_bytes(b"esto no es un video" * 100)
    with pytest.raises(ClipProblem, match="^No pude leer ese archivo. Elige un video.$"):
        read_clip(path, FakePose(), CFG)


def test_rejects_photo(tmp_path):
    path = tmp_path / "a.jpg"
    cv2.imwrite(str(path), np.zeros((360, 640, 3), np.uint8))
    with pytest.raises(ClipProblem, match="Elige un video"):
        read_clip(path, FakePose(), CFG)


def test_rejects_long_clip(tmp_path):
    cfg = {**CFG, "video": {**CFG["video"], "max_seconds": 1.0}}
    pose = FakePose()
    with pytest.raises(ClipProblem, match="^El clip dura más de 1 s. Graba una ronda a la vez.$"):
        read_clip(make_video(tmp_path / "a.mp4", seconds=2.0), pose, cfg)
    assert pose.shapes == []


def test_rejects_no_person(tmp_path):
    with pytest.raises(ClipProblem, match="^No te veo en el video. Pon el iPhone de lado, de la cabeza a la cadera.$"):
        read_clip(make_video(tmp_path / "a.mp4"), FakePose(None), CFG)
