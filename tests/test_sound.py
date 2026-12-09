"""Sound model: clicks on valve commands, actuator air, vent hiss (no audio device needed)."""
import time

import numpy as np
import pytest

pytest.importorskip("scipy")

from owlfluids.app import sound  # noqa: E402
from owlfluids.sim.simulation import Simulation  # noqa: E402

EXAMPLE = "examples/pneumatic-valves.yaml"


def _drive(sim, model, seconds, blocks):
    """Step in 5 ms chunks like the runner, probing after each and rendering 5 ms of audio."""
    for _ in range(int(round(seconds / 0.005))):
        sim.step(5)
        model.probe()
        blocks.append(model.render(sound.SR // 200))


def test_clicks_air_and_vent():
    sim = Simulation.from_file(EXAMPLE)
    m = sound.SoundModel(sim, volume=1.0)
    assert m.valve_ids == ["V-FILL", "V-VENT"]
    assert m._no.tolist() == [False, True]
    assert len(m._ak) == 2 and len(m._vl) == 1  # the compressor intake and actuator exhaust are not vents
    m.start_audio()
    out = []
    _drive(sim, m, 0.1, out)
    assert not m._events and np.abs(np.concatenate(out)).max() < 0.02  # nothing happening: near silence
    sim.command("V-VENT", 0.0)  # normally open: the pilot is energized to close it
    sim.step(5)
    m.probe()
    assert list(m._events) == ["pilot_on"]
    out = []
    _drive(sim, m, 1.0, out)
    assert m._hiss_targets()[1] == 0.0
    assert np.abs(np.concatenate(out)).max() > 0.05
    sim.command("V-VENT", 1.0)  # pilot off: the actuator exhausts and the tank vents
    sim.command("V-FILL", 1.0)
    _drive(sim, m, 0.05, [])
    assert m._hiss_targets()[1] > 0.1  # exhaust blast
    _drive(sim, m, 1.0, [])
    tg = m._hiss_targets()
    assert tg[2] > 0.3 and tg[3] > 0.3 and tg[4] == 0.0  # gas vent


def test_solenoid_clicks_without_knock():
    sim = Simulation.from_file(EXAMPLE)
    for c in sim.system.components:
        if c.type == "valve":
            c.params["actuator"] = "solenoid"
    sim = Simulation(sim.system)
    m = sound.SoundModel(sim)
    assert m._solenoid.all() and len(m._ak) == 0
    m.start_audio()
    m.probe()  # the first probe only takes the starting state
    sim.command("V-FILL", 1.0)
    seen = []
    for _ in range(40):
        sim.step(5)
        m.probe()
        seen += list(m._events)
        m.render(220)
    assert seen == ["solenoid_on"]


def test_hiss_fades_when_probes_stop():
    sim = Simulation.from_file(EXAMPLE)
    m = sound.SoundModel(sim)
    m.start_audio()
    m._hiss_targets = lambda: np.ones(len(sound.BANDS))
    assert np.abs(m.render(512)).max() > 0
    del m._hiss_targets
    sim.step(5)
    m.probe()
    m._probed -= 1.0  # paused: no probes for a while
    m.render(512)
    assert np.abs(m.render(512)).max() == 0.0


def test_cost_is_small():
    sim = Simulation.from_file("examples/test-stand.yaml")
    m = sound.SoundModel(sim)
    m.start_audio()
    sim.step(5)
    m.probe()
    t = time.perf_counter()
    for _ in range(2000):
        m.probe()
    probe = (time.perf_counter() - t) / 2000
    m._hiss_targets = lambda: np.ones(len(sound.BANDS))  # every hiss at once
    t = time.perf_counter()
    for _ in range(500):
        m.render(512)
    render = (time.perf_counter() - t) / 500
    print(f"probe {probe * 1e6:.1f} us per chunk, render {render * 1e6:.1f} us per 512 samples")
    assert probe < 200e-6  # per 5 ms chunk; typically ~20 us
    assert render < 2e-3  # per 11.6 ms of audio


class _FakeStream:
    """Stands in for sounddevice.OutputStream: pulls blocks when asked, as the device would."""

    made = []

    def __init__(self, callback=None, blocksize=512, **_kw):
        self.callback, self.blocksize, self.open = callback, blocksize, False
        _FakeStream.made.append(self)

    def start(self):
        self.open = True

    def stop(self):
        self.open = False

    def close(self):
        pass

    def pull(self):
        out = np.zeros((self.blocksize, 1), dtype=np.float32)
        self.callback(out, self.blocksize, None, None)
        return out


@pytest.mark.gui
def test_view_sound_toggle(monkeypatch, tmp_path):
    import os
    import sys
    import types

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("OWLFLUIDS_SETTINGS", str(tmp_path / "settings.ini"))
    fake = types.SimpleNamespace(OutputStream=_FakeStream, query_devices=lambda kind=None: {"name": "fake"})
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    from owlfluids.app import prefs
    from owlfluids.app.window import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    assert not w.a_sound.isChecked()  # off until turned on
    w.load_example("pneumatic-valves")
    w.run()
    end = time.time() + 30
    while w.runner is None and time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    assert w.runner is not None and w.sound is None
    n_listeners = len(w.runner._listeners)
    w.a_sound.trigger()  # on mid-run
    assert prefs.sound()[0] and w.sound is not None
    assert len(w.runner._listeners) == n_listeners + 1
    w.runner.command("V-FILL", 1.0)
    time.sleep(0.3)
    blocks = [_FakeStream.made[-1].pull() for _ in range(20)]
    assert np.abs(np.concatenate(blocks)).max() > 0.01
    w.a_sound.trigger()  # off: the listener goes and the stream closes
    assert w.sound is None and len(w.runner._listeners) == n_listeners and not _FakeStream.made[-1].open
    w.a_sound.trigger()
    w.stop()
    assert w.sound is None and not _FakeStream.made[-1].open
    w.close()
