"""Piso de ruido: `noise_floor_from_frames` y `scripts/noise_floor.py` (spec §8, coach/AGENTS.md C3)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from coach.config import load_config
from coach.logs import Session
from coach.kinematics import smooth_window
from coach.metrics import DURATION_FLOOR_INTERVALS, noise_floor_from_frames, noise_floors_from_values
from coach.recording import Recorder
from coach.kinematics import ARM_LANDMARKS
from synthetic import arm_frames, frame_times

COACH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = COACH_DIR / "config.toml"
RULES_PATH = COACH_DIR / "rules.toml"
SCRIPT = COACH_DIR / "scripts" / "noise_floor.py"
CFG = load_config(CONFIG_PATH)
KEYS = {
    "elbow_drift",
    "trunk_drift",
    "elbow_min_angle_deg",
    "follow_through_angle_deg",
    "throw_duration_ms",
    "elbow_drop",
}

spec = importlib.util.spec_from_file_location("noise_floor_script", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def still(duration_s=10.0, jitter_px=0.0, seed=0, visibility=0.95, side="right"):
    """Brazo apuntando quieto (codo 90 grados, muñeca sobre el codo), sin lanzar."""
    times = frame_times(int(duration_s * 30) + 1)
    return arm_frames(
        times,
        shoulder=lambda t: (560.0, 360.0),
        upper_deg=lambda t: 10.0,
        elbow_deg=lambda t: 90.0,
        side=side,
        visibility=visibility,
        jitter_px=jitter_px,
        seed=seed,
    )


def test_still_recording_gives_zero_floors():
    floors, info = noise_floor_from_frames(still(), CFG)
    assert set(floors) == KEYS
    assert all(type(v) is float for v in floors.values())
    for k in KEYS - {"throw_duration_ms"}:
        assert floors[k] == pytest.approx(0.0, abs=1e-9), k
    assert info["windows_used"] >= 3 and info["windows_skipped"] == 0
    assert info["frames"] == 301


def test_jitter_gives_positive_floors_that_grow_with_jitter():
    low, _ = noise_floor_from_frames(still(jitter_px=1.0, seed=1), CFG)
    high, _ = noise_floor_from_frames(still(jitter_px=4.0, seed=1), CFG)
    for k in KEYS - {"throw_duration_ms"}:
        assert low[k] > 0.0, k
        assert high[k] > low[k], k


def test_noise_floor_is_deterministic():
    a, _ = noise_floor_from_frames(still(jitter_px=2.0, seed=3), CFG)
    b, _ = noise_floor_from_frames(still(jitter_px=2.0, seed=3), CFG)
    assert a == b


def test_duration_floor_is_the_frame_interval():
    frames = still()
    floors, info = noise_floor_from_frames(frames, CFG)
    dt = np.median(np.diff([f.t_capture_ms for f in frames]))
    # La duración es la diferencia de dos instantes cuantizados a un frame: el piso es 2 intervalos.
    assert floors["throw_duration_ms"] == 2.0 * float(dt)
    assert DURATION_FLOOR_INTERVALS == 2
    assert info["frame_interval_ms"] == float(dt)


def test_window_count_follows_window_duration():
    # window_before_s + window_after_s = 1,5 s: 10 s -> 6 ventanas completas (la cola corta se descarta).
    _, info = noise_floor_from_frames(still(10.0), CFG)
    assert info["windows_used"] == 6
    assert info["duration_s"] == pytest.approx(10.0, abs=0.05)


def test_too_short_recording_raises():
    with pytest.raises(ValueError, match="demasiado corta"):
        noise_floor_from_frames(still(3.0), CFG)
    with pytest.raises(ValueError, match="demasiado corta"):
        noise_floor_from_frames([], CFG)


def test_invisible_arm_raises():
    with pytest.raises(ValueError, match="visible"):
        noise_floor_from_frames(still(visibility=0.1), CFG)


def test_windows_failing_quality_gate_are_skipped():
    frames = still(10.0)
    # Oculta el codo durante la tercera ventana (3,0 s a 4,5 s).
    out = []
    for f in frames:
        if 3000 <= f.t_capture_ms < 4500:
            lm = f.landmarks.copy()
            lm[ARM_LANDMARKS["right"][1], 3] = 0.0
            f = type(f)(f.t_capture_ms, f.width, f.height, lm)
        out.append(f)
    _, info = noise_floor_from_frames(out, CFG)
    assert info["windows_skipped"] == 1 and info["windows_used"] == 5


def test_noise_floor_uses_arm_side_of_config():
    cfg = json.loads(json.dumps(CFG))
    cfg["arm"]["side"] = "left"
    floors, _ = noise_floor_from_frames(still(side="left", jitter_px=1.0, seed=2), cfg)
    assert floors["elbow_drop"] > 0.0


def test_estimator_pins_center_zero_for_drift_and_drop_metrics():
    vals = {k: [1.0, 2.0, 3.0] for k in KEYS}
    floors = noise_floors_from_values(vals, 33.0)
    # c = 0: 1,4826 * mediana(|1, 2, 3|) = 1,4826 * 2 (con c = mediana daría 1,4826 * 1).
    for k in ("elbow_drift", "trunk_drift", "elbow_drop"):
        assert floors[k] == pytest.approx(1.4826 * 2.0, abs=1e-12), k


def test_estimator_pins_median_center_for_angles_and_mad_factor():
    vals = {k: [1.0, 1.0, 1.0] for k in KEYS}
    vals["elbow_min_angle_deg"] = [10.0, 11.0, 15.0]  # centro 11, |desv| = 1, 0, 4 -> mediana 1
    vals["follow_through_angle_deg"] = [170.0, 172.0, 180.0, 171.0]  # centro 171,5, |desv| .5 .5 8.5 1.5 -> 1,0
    floors = noise_floors_from_values(vals, 33.0)
    assert floors["elbow_min_angle_deg"] == pytest.approx(1.4826, abs=1e-12)
    assert floors["follow_through_angle_deg"] == pytest.approx(1.4826 * 1.0, abs=1e-12)
    assert floors["throw_duration_ms"] == 66.0  # 2 x el intervalo de 33 ms
    assert set(floors) == KEYS
    assert all(type(v) is float for v in floors.values())


def test_estimator_zero_spread_gives_zero_for_angles():
    vals = {k: [5.0, 5.0, 5.0] for k in KEYS}
    floors = noise_floors_from_values(vals, 40.0)
    assert floors["elbow_min_angle_deg"] == 0.0 and floors["follow_through_angle_deg"] == 0.0


def expected_floors_independently(frames, cfg):
    """Piso esperado con unas pocas líneas de numpy propias (sin usar compute_metrics)."""
    n_frames = 45  # 1,5 s a 30 fps; las marcas de tiempo redondeadas caen exactas cada 45 frames
    per = {k: [] for k in ("drift", "trunk", "drop", "amin", "afol")}
    for k in range(len(frames) // n_frames):
        block = frames[k * n_frames : (k + 1) * n_frames]
        if block[-1].t_capture_ms - block[0].t_capture_ms < 1400:
            continue
        sm = smooth_window(block, cfg)
        n = len(block)
        a, r = n // 4, 3 * n // 4
        sh, el, wr = sm[:, 12], sm[:, 14], sm[:, 16]
        upper = np.median(np.hypot(*(sh - el).T))
        mid = (sm[:, 11] + sm[:, 12]) / 2
        hip = (sm[:, 23] + sm[:, 24]) / 2
        trunk = np.median(np.hypot(*(mid - hip).T))

        u, v = sh - el, wr - el
        ang = np.degrees(np.arccos((u * v).sum(axis=1) / (np.hypot(*u.T) * np.hypot(*v.T))))

        b = n // 2  # backswing_end: las métricas de intervalo parten de ahí
        per["drift"].append(np.hypot(*(el[r] - el[b])) / upper)
        per["trunk"].append(np.hypot(*(mid[r] - mid[b])) / trunk)
        per["drop"].append((el[r, 1] - el[b, 1]) / upper)
        per["amin"].append(ang[a : r + 1].min())  # mínimo del codo en aim_end..release
        per["afol"].append(ang[r:].max())  # máximo del codo en release..fin

    def mad(v, c):
        return 1.4826 * np.median(np.abs(np.array(v) - c))

    return {
        "elbow_drift": mad(per["drift"], 0.0),
        "trunk_drift": mad(per["trunk"], 0.0),
        "elbow_drop": mad(per["drop"], 0.0),
        "elbow_min_angle_deg": mad(per["amin"], np.median(per["amin"])),
        "follow_through_angle_deg": mad(per["afol"], np.median(per["afol"])),
    }


@pytest.mark.parametrize("seed", [11, 12])
def test_end_to_end_floors_match_an_independent_computation(seed):
    frames = still(10.0, jitter_px=2.0, seed=seed)
    floors, info = noise_floor_from_frames(frames, CFG)
    assert info["windows_used"] == 6
    expected = expected_floors_independently(frames, CFG)
    for k, v in expected.items():
        assert floors[k] > 0.0
        assert floors[k] == pytest.approx(v, rel=1e-9), k


def test_pseudo_phases_are_quarter_half_three_quarters_and_last(monkeypatch):
    import coach.metrics as metrics_mod

    seen = []
    real = metrics_mod.compute_metrics

    def spy(window, phases, smoothed, side):
        seen.append((len(window.frames), phases, window.peak_index))
        return real(window, phases, smoothed, side)

    monkeypatch.setattr(metrics_mod, "compute_metrics", spy)
    noise_floor_from_frames(still(jitter_px=0.5, seed=3), CFG)
    assert seen
    for n, ph, peak in seen:
        assert (ph.aim_end, ph.backswing_end, ph.release, ph.follow_end) == (n // 4, n // 2, 3 * n // 4, n - 1)
        assert peak == ph.release


# --- script ------------------------------------------------------------------------
@pytest.fixture
def recording(tmp_path):
    session = Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH)
    rec = Recorder(session)
    rec.toggle(player_id="jugador_1")
    for f in still(10.0, jitter_px=1.0, seed=7):
        rec.add(f)
    rec.toggle()
    session.close()
    return session.dir / "recording.jsonl"


def test_script_round_trip_with_a_real_recording(recording, tmp_path, capsys):
    out = tmp_path / "baselines" / "noise_floor.json"
    assert script.main([str(recording), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert list(data) == sorted(KEYS)
    assert all(isinstance(v, float) and v > 0 for k, v in data.items() if k != "throw_duration_ms")
    shown = capsys.readouterr().out
    assert all(k in shown for k in KEYS)
    # Las cifras del archivo son las de la función pura sobre los mismos frames.
    from coach.recording import load_recording

    frames, _ = load_recording(recording)
    floors, _ = noise_floor_from_frames(frames, CFG)
    assert data == floors


def test_script_refuses_to_overwrite_without_force(recording, tmp_path, capsys):
    out = tmp_path / "nf.json"
    out.write_text(json.dumps({"elbow_drift": 123.0}), encoding="utf-8")
    assert script.main([str(recording), "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8")) == {"elbow_drift": 123.0}
    shown = capsys.readouterr().out
    assert "123.0" in shown and "elbow_drop" in shown
    assert script.main([str(recording), "--out", str(out), "--force"]) == 0
    assert set(json.loads(out.read_text(encoding="utf-8"))) == KEYS


def test_script_missing_file_fails_cleanly(tmp_path, capsys):
    rc = script.main([str(tmp_path / "no_existe.jsonl"), "--out", str(tmp_path / "x.json")])
    err = capsys.readouterr().err
    assert rc != 0 and not (tmp_path / "x.json").exists()
    assert "no_existe.jsonl" in err and "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_script_too_short_recording_fails_cleanly(tmp_path, capsys):
    session = Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH)
    rec = Recorder(session)
    rec.toggle()
    for f in still(2.0):
        rec.add(f)
    rec.toggle()
    session.close()
    out = tmp_path / "x.json"
    rc = script.main([str(session.dir / "recording.jsonl"), "--out", str(out)])
    err = capsys.readouterr().err
    assert rc != 0 and not out.exists()
    assert "demasiado corta" in err and len(err.strip().splitlines()) == 1


def test_script_unwritable_out_fails_cleanly(recording, tmp_path, capsys):
    # --out es un directorio (con y sin --force) o cuelga de un archivo: una línea en stderr, código 2.
    for argv in (
        ["--out", str(tmp_path)],
        ["--out", str(tmp_path), "--force"],
        ["--out", str(recording / "x.json"), "--force"],
    ):
        assert script.main([str(recording), *argv]) == 2
        err = capsys.readouterr().err.strip().splitlines()
        assert len(err) == 1 and "Traceback" not in err[0]


def test_script_warns_with_fewer_than_twelve_windows(recording, tmp_path, capsys):
    assert script.main([str(recording), "--out", str(tmp_path / "w.json")]) == 0  # 10 s = 6 ventanas
    captured = capsys.readouterr()
    assert "Aviso" in captured.err and "30 s" in captured.err


def test_script_no_warning_with_enough_windows(tmp_path, capsys):
    session = Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH)
    rec = Recorder(session)
    rec.toggle()
    for f in still(20.0, jitter_px=1.0, seed=8):  # 13 ventanas
        rec.add(f)
    rec.toggle()
    session.close()
    assert script.main([str(session.dir / "recording.jsonl"), "--out", str(tmp_path / "n.json")]) == 0
    assert "Aviso" not in capsys.readouterr().err


def test_script_runs_as_a_command(recording, tmp_path):
    out = tmp_path / "cmd.json"
    env = {"PYTHONPATH": str(COACH_DIR / "src"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run(
        [sys.executable, str(SCRIPT), str(recording), "--out", str(out)],
        capture_output=True,
        text=True,
        env=env,
        cwd=COACH_DIR,
    )
    assert r.returncode == 0, r.stderr
    assert set(json.loads(out.read_text(encoding="utf-8"))) == KEYS
