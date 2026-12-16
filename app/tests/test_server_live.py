"""Rutas del modo en vivo."""

import json
import threading

import pytest

from dartapp.server import make_server
from test_live import LiveRig
from test_server import KEY, Client
from synthetic import synthetic_throw


@pytest.fixture
def web(tmp_path):
    rig = LiveRig(tmp_path)
    server = make_server(rig.service, KEY, {"server": {"port": 0, "max_upload_mb": 1}}, tmp_path, host="127.0.0.1")
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield Client(rig, server)
    server.shutdown()
    server.server_close()
    rig.service.close()
    rig.session.close()


def order(web, **data):
    """Manda la orden mientras el hilo principal trabaja."""
    out = []
    t = threading.Thread(target=lambda: out.append(web.post("/api/live", data)))
    t.start()
    while t.is_alive():
        web.rig.service.run_once(0)
        t.join(0.001)
    return out[0]


def test_place_preview_and_start(web):
    assert web.request("GET", "/api/live/preview.jpg")[0] == 404
    assert order(web, do="place", camera=None)[0] == 200
    web.rig.play(synthetic_throw(t0_ms=web.rig.now).frames[:10])
    status, body, r = web.request("GET", "/api/live/preview.jpg?n=1")
    assert status == 200 and body.startswith(b"\xff\xd8") and r.getheader("Content-Type") == "image/jpeg"
    assert r.getheader("Cache-Control") == "no-store"
    assert order(web, do="start", mode="routine")[0] == 200
    assert web.state()["live"]["phase"] == "playing"
    assert web.request("GET", "/api/live/preview.jpg")[0] == 404
    assert order(web, do="stop")[0] == 200
    assert web.state()["live"] is None


def test_preview_needs_the_key(web):
    order(web, do="place", camera=None)
    web.rig.play(synthetic_throw(t0_ms=web.rig.now).frames[:10])
    assert web.request("GET", "/api/live/preview.jpg", key="otra")[0] == 404


@pytest.mark.parametrize(
    "data",
    [{}, {"do": "borrar"}, {"do": "place"}, {"do": "place", "camera": 0}, {"do": "place", "camera": "id-a", "x": 1},
     {"do": "start", "mode": "routine"}, {"do": ["place"], "camera": "id-a"}],
)
def test_bad_orders_are_400(web, data):
    assert order(web, **data)[0] == 400
    assert web.state()["live"] is None


def test_clip_start_while_live_is_409(web):
    order(web, do="place", camera=None)
    status, body = web.post("/api/start", {"mode": "free"})
    assert (status, body["message"]) == (409, "La app está en el modo en vivo")


def test_order_that_breaks_is_500_and_logged(web, monkeypatch):
    monkeypatch.setattr(web.rig.live, "_make_pose", lambda: 1 / 0)
    assert order(web, do="place", camera=None)[0] == 500
    assert "ZeroDivisionError" in [e for e in web.rig.lines("diagnostics") if e["event"] == "request_failed"][0]["traceback"]


def test_board_orders(web):
    order(web, do="place", camera="id-z")
    assert order(web, do="board_open", cameras=["id-a"])[0] == 200
    assert web.state()["live"]["board"]["status"] == "open"
    assert order(web, do="board_open", cameras=["id-a", "id-a"])[0] == 400
    assert order(web, do="board_close")[0] == 200


def test_replay_route(web):
    web.rig.board()
    order(web, do="place", camera="id-a")
    order(web, do="start", mode="free")
    for i in range(3):
        web.rig.throw("S20", seed=i)
    (first, *_) = web.state()["live"]["game"]["replays"]
    status, body, _ = web.request("GET", f"/api/live/replay/{first}")
    assert status == 200 and len(json.loads(body)["frames"]) > 15
    assert web.request("GET", f"/api/live/replay/{first}", key="otra")[0] == 404
    for bad in ("nada", "..%2f..%2fconfig.toml", "a/b", ""):
        assert web.request("GET", f"/api/live/replay/{bad}")[0] == 404


def test_projector_position(web, tmp_path):
    assert web.state()["projector"] == {"x": 0.0, "y": 0.0, "k": 1.0, "guide": False}
    good = {"x": 12.5, "y": -40, "k": 1.1, "guide": True}
    assert web.post("/api/projector", good)[0] == 200
    assert web.state()["projector"] == good
    for bad in ({}, {**good, "k": 0}, {**good, "x": "1"}, {**good, "guide": 1}, {**good, "z": 1}, {**good, "y": float("nan")}):
        assert web.post("/api/projector", bad)[0] == 400
    assert web.state()["projector"] == good
    (tmp_path / "diana").rename(tmp_path / "ayer")
    again = LiveRig(tmp_path)  # otro día; la guía no se queda prendida
    assert again.service.state()["projector"] == {**good, "guide": False}
    again.service.close()
    again.session.close()


def test_broken_projector_file_is_ignored(tmp_path):
    (tmp_path / "baselines").mkdir()
    (tmp_path / "baselines" / "projector.json").write_text("[1]")
    rig = LiveRig(tmp_path)
    assert rig.service.state()["projector"]["k"] == 1.0
    rig.service.close()
    rig.session.close()


def test_quit_is_asked_from_the_page(web):
    assert not web.rig.service.quitting
    assert web.post("/api/quit", {})[0] == 200
    assert web.rig.service.quitting


def test_a_refusal_says_why(web):
    order(web, do="place", camera=None)
    status, body = order(web, do="start", mode="501")
    assert status == 409 and "diana" in body["message"]


def test_the_guide_goes_off_to_play(web):
    order(web, do="place", camera=None)
    web.post("/api/projector", {"x": 5, "y": 0, "k": 1, "guide": True})
    order(web, do="start", mode="free")
    assert web.state()["projector"] == {"x": 5.0, "y": 0.0, "k": 1.0, "guide": False}
