"""Las cámaras de la Mac por nombre.

OpenCV solo acepta un número, y ese número cambia cuando una cámara se conecta o se va. Aquí se le pregunta a macOS
la misma lista que usa OpenCV (ordenada por identificador) para abrir siempre la cámara que se eligió.
"""

import ctypes
import ctypes.util
import sys
from dataclasses import dataclass

import cv2

from dartapp.types import Refused

_ALLOWED = 3  # AVAuthorizationStatusAuthorized
_POOL = b"NSAutoreleasePool"


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    kind: str  # "iphone" | "mac" | "other"


class _ObjC:
    """Lo mínimo para llamar a AVFoundation sin instalar nada."""

    def __init__(self):
        ctypes.CDLL(ctypes.util.find_library("AVFoundation"))
        self._objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        self._cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        for name in ("objc_getClass", "sel_registerName"):
            f = getattr(self._objc, name)
            f.restype, f.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
        self._cf.CFRunLoopRunInMode.restype = ctypes.c_int32
        self._cf.CFRunLoopRunInMode.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
        self._mode = ctypes.c_void_p.in_dll(self._cf, "kCFRunLoopDefaultMode")

    def cls(self, name: bytes) -> int:
        return self._objc.objc_getClass(name)

    def send(self, target: int, selector: bytes, *args, restype=ctypes.c_void_p, argtypes=()):
        call = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", self._objc))
        return call(target, self._objc.sel_registerName(selector), *args)

    def text(self, target: int) -> str:
        return (self.send(target, b"UTF8String", restype=ctypes.c_char_p) or b"").decode("utf-8", "replace")

    def string(self, value: bytes) -> int:
        return self.send(self.cls(b"NSString"), b"stringWithUTF8String:", value, argtypes=(ctypes.c_char_p,))

    def pump(self) -> None:
        """Deja que macOS avise qué cámaras llegaron o se fueron; sin esto la lista se queda como al abrir la app."""
        for _ in range(10):
            if self._cf.CFRunLoopRunInMode(self._mode, 0.0, True) != 4:  # 4: atendió algo, puede haber más
                return


_objc: _ObjC | None = None


def _runtime() -> _ObjC:
    global _objc
    if sys.platform != "darwin":
        raise Refused("En vivo usa las cámaras de la Mac y no funciona dentro de Docker. Elige Con grabaciones.")
    if _objc is None:
        _objc = _ObjC()
    return _objc


def _kind(model: str, device_type: str) -> str:
    if model.startswith("iPhone"):
        return "iphone"
    return "mac" if "BuiltIn" in device_type else "other"


def list_cameras() -> list[Camera]:
    """Las cámaras en el orden de OpenCV: la posición en la lista es su número."""
    o = _runtime()
    pool = o.send(o.send(o.cls(_POOL), b"alloc"), b"init")
    try:
        devices = []
        for media in (b"vide", b"muxx"):
            found = o.send(o.cls(b"AVCaptureDevice"), b"devicesWithMediaType:", o.string(media), argtypes=(ctypes.c_void_p,))
            for i in range(o.send(found, b"count", restype=ctypes.c_ulong)):
                d = o.send(found, b"objectAtIndex:", i, argtypes=(ctypes.c_ulong,))
                model, kind = o.text(o.send(d, b"modelID")), o.text(o.send(d, b"deviceType"))
                devices.append(
                    Camera(o.text(o.send(d, b"uniqueID")), o.text(o.send(d, b"localizedName")).strip(), _kind(model, kind))
                )
        return sorted(devices, key=lambda c: c.id)
    finally:
        o.send(pool, b"drain", restype=None)


def refresh() -> list[Camera]:
    """La lista al día. Solo desde el hilo principal."""
    _runtime().pump()
    return list_cameras()


def to_front() -> None:
    """Pone al frente las ventanas de este proceso. Solo desde el hilo principal y con la ventana ya creada."""
    o = _runtime()
    app = o.send(o.cls(b"NSApplication"), b"sharedApplication")
    o.send(app, b"activateIgnoringOtherApps:", True, restype=None, argtypes=(ctypes.c_bool,))


def allowed() -> bool:
    """Si macOS ya dio permiso de usar la cámara a la terminal que abrió la app."""
    o = _runtime()
    pool = o.send(o.send(o.cls(_POOL), b"alloc"), b"init")
    try:
        args = {"restype": ctypes.c_long, "argtypes": (ctypes.c_void_p,)}
        return o.send(o.cls(b"AVCaptureDevice"), b"authorizationStatusForMediaType:", o.string(b"vide"), **args) == _ALLOWED
    finally:
        o.send(pool, b"drain", restype=None)


def open_camera(camera_id: str, width: int, height: int):
    """Abre esa cámara y ninguna otra; lanza si no está conectada."""
    ids = [c.id for c in list_cameras()]
    if camera_id not in ids:
        raise LookupError("la cámara no está conectada")
    cap = cv2.VideoCapture(ids.index(camera_id), cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap
