"""Cámaras por nombre: con macOS de verdad solo se lee la lista, nunca se abre una."""

import sys

import pytest

from dartapp import devices
from dartapp.devices import Camera, open_camera
from dartapp.types import Refused


@pytest.mark.skipif(sys.platform != "darwin", reason="solo macOS")
def test_real_list_is_sorted_like_opencv():
    found = devices.refresh()
    assert [c.id for c in found] == sorted(c.id for c in found)
    assert all(c.id and c.name and c.kind in ("iphone", "mac", "other") for c in found)
    assert isinstance(devices.allowed(), bool)


@pytest.mark.parametrize("ask", [devices.refresh, devices.allowed, devices.list_cameras])
def test_outside_macos_it_says_why(monkeypatch, ask):
    """Dentro de Docker no hay cámaras de la Mac: la página muestra esta frase en vez de un error."""
    monkeypatch.setattr(devices.sys, "platform", "linux")
    with pytest.raises(Refused, match="En vivo.*Docker"):
        ask()


@pytest.mark.parametrize(
    "model, device_type, kind",
    [
        ("iPhone16,2", "AVCaptureDeviceTypeExternal", "iphone"),
        ("Cámara FaceTime HD", "AVCaptureDeviceTypeBuiltInWideAngleCamera", "mac"),
        ("d", "AVCaptureDeviceTypeExternal", "other"),
    ],
)
def test_kind(model, device_type, kind):
    assert devices._kind(model, device_type) == kind


def test_opens_the_chosen_camera_even_if_its_number_changed(monkeypatch):
    opened = []

    class Device:
        def __init__(self, index, backend):
            opened.append(index)

        def set(self, *a):
            pass

    mac, iphone = Camera("z", "Mac", "mac"), Camera("a", "iPhone", "iphone")
    monkeypatch.setattr(devices.cv2, "VideoCapture", Device)
    monkeypatch.setattr(devices, "list_cameras", lambda: [mac])
    open_camera("z", 1280, 720)
    monkeypatch.setattr(devices, "list_cameras", lambda: [iphone, mac])
    open_camera("z", 1280, 720)
    assert opened == [0, 1]
    monkeypatch.setattr(devices, "list_cameras", lambda: [mac])
    with pytest.raises(LookupError):  # el iPhone se fue: no se abre la de la Mac en su lugar
        open_camera("a", 1280, 720)
    assert opened == [0, 1]
