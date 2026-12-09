"""Realistic sensor noise and lag, level sensors and default display units."""
import numpy as np
import pytest

from owlfluids import units
from owlfluids.examples import lox_feed, n2o_blowdown
from owlfluids.io.system import System
from owlfluids.sim.simulation import Simulation


def _reads(sim, sid, n=300):
    """One reading per step: noise is drawn once per sample."""
    out = []
    for _ in range(n):
        sim.step(1)
        out.append(sim.read(sid))
    return np.array(out)


@pytest.fixture(scope="module")
def lox():
    return Simulation(lox_feed(), step_budget=200)


def test_noise_is_repeatable_and_can_be_turned_off(lox):
    lox.reset()
    a = _reads(lox, "PT-TK", 20)
    lox.reset()
    assert np.array_equal(a, _reads(lox, "PT-TK", 20))  # same seed, same noise
    assert a.std() > 0
    assert lox.read("PT-TK") == lox.read("PT-TK")  # reading twice gives the same sample
    quiet = lox_feed()
    quiet.settings["sensor_noise"] = "off"
    exact = Simulation(quiet, step_budget=200)
    for _ in range(5):
        exact.step(1)
        assert exact.read("PT-TK") == exact.pressure("TK.top")
    one = lox_feed()
    one.sensors[0].noise = 0.0  # a sensor can opt out on its own
    solo = Simulation(one, step_budget=200)
    solo.step(3)
    assert solo.read("PT-TK") == solo.pressure("TK.top")


def test_clean_reading_drops_only_the_noise(lox):
    """The schematic shows sensors without noise; lag and sampling still apply."""
    lox.reset()
    lox.open("V-M")
    noisy, clean = [], []
    for _ in range(200):
        lox.step(1)
        noisy.append(lox.read("PT-INJ"))
        clean.append(lox.read_clean("PT-INJ"))
    noisy, clean = np.array(noisy), np.array(clean)
    assert not np.array_equal(noisy, clean)
    assert np.abs(np.diff(clean[-20:])).max() < np.abs(np.diff(noisy[-20:])).max()  # no jitter
    assert lox.clean_sensors().keys() == lox.sensors().keys()
    quiet = lox_feed()
    quiet.settings["sensor_noise"] = "off"
    exact = Simulation(quiet, step_budget=200)
    exact.step(3)
    assert exact.read_clean("PT-TK") == exact.read("PT-TK")
    with pytest.raises(KeyError):
        lox.read_clean("NOPE")


def test_noise_follows_what_the_sensor_sees(lox):
    lox.reset()
    lox.run(0.1)
    still = _reads(lox, "PT-INJ").std()
    assert np.all(np.abs(_reads(lox, "FM-LOX", 20)) < 1e-9)  # a meter on a still line reads 0
    lox.open("V-M")
    lox.run(1.0)
    flowing = _reads(lox, "PT-INJ").std()
    assert flowing > 1.5 * still
    fm = _reads(lox, "FM-LOX")
    assert 0.003 < fm.std() / fm.mean() < 0.03  # about 1% of reading


def test_thermocouples_lag_and_read_fahrenheit(lox):
    assert units.DEFAULT_UNITS["temperature"] == "F"
    assert next(s for s in lox_feed().sensors if s.id == "TC-INJ").units == "F"
    assert units.convert(77.15, "F") == pytest.approx(-320.8, abs=0.1)
    lox.reset()
    lox.open("V-M")
    lox.run(0.4)
    exact = lox.temperature("INJ.in")
    assert abs(np.mean(_reads(lox, "TC-INJ")) - exact) > 1.0  # still catching up with the cold LOX


def test_level_sensors():
    sim = Simulation(lox_feed(), step_budget=200)
    assert np.mean(_reads(sim, "LL-LOX")) == pytest.approx(0.85, abs=0.005)
    assert units.convert(0.85, "%") == pytest.approx(85.0)
    n2o = Simulation(n2o_blowdown(), step_budget=200)
    assert np.mean(_reads(n2o, "LL-N2O")) == pytest.approx(0.8, abs=0.01)
    bad = lox_feed()
    bad.sense("LL-BAD", "level", "V-M")
    with pytest.raises(ValueError, match="tank"):
        Simulation(bad, step_budget=200)


def test_sensor_noise_settings_round_trip():
    s = System.from_dict({"name": "x", "components": [], "sensors": [
        {"id": "A", "type": "pressure", "at": "K.top"},
        {"id": "B", "type": "pressure", "at": "K.top", "noise": "off"},
        {"id": "C", "type": "temperature", "at": "K.top", "lag": 0.1, "noise": 0.5}]})
    a, b, c = s.sensors
    assert (a.noise, a.lag) == (None, None) and b.noise == 0.0 and (c.lag, c.noise) == (0.1, 0.5)
    d = System.from_dict(s.to_dict())
    assert [(x.lag, x.noise) for x in d.sensors] == [(None, None), (None, 0.0), (0.1, 0.5)]


def test_valve_transient_noise_stays_below_redline_scale():
    from owlfluids.sim.sensors import sigma

    psi = units.PSI
    # a 20 000 psi/s swing at 266 psi: capped at 0.5% + 1 psi on top of the steady terms
    assert sigma("pressure", 280 * psi, 20000 * psi, 1.0) < 4 * psi
