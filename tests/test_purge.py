"""Purges: any purge gas pushes a propellant out of a line, in real time."""
import time

import numpy as np
import pytest

from owlfluids.core import layout as L
from owlfluids.core.network import BuildError, build_network
from owlfluids.examples import lox_purge, nitrous_fill
from owlfluids.fluids.registry import PURGE_GASES
from owlfluids.io.system import System
from owlfluids.sim.simulation import Simulation


def _rig(liquid="water", gas="nitrogen", vent=True):
    """Run tank feeding a line and injector, with a purge bottle teed in through a check valve."""
    s = System("purge")
    kw = {"temperature": "90 K"} if liquid == "oxygen" else {}
    s.add("TK", "tank", fluid=liquid, pressurant="nitrogen", volume="20 L", fill=0.8,
          pressure="200 psi", **kw)
    s.add("MV", "valve", cv=1.0, open_time="100 ms")
    s.add("B", "tank", fluid=gas, volume="10 L", pressure="2000 psi", temperature="293 K")
    s.add("REG", "regulator", setpoint="300 psi", cv=0.5)
    s.add("PV", "valve", cv=0.3, open_time="50 ms")
    s.add("CK", "check_valve", cv=0.3)
    for a, b in [("TK.bottom", "MV.in"), ("B.top", "REG.in"), ("REG.out", "PV.in"), ("PV.out", "CK.in"),
                 ("CK.out", "MV.out")]:
        s.connect(a, b)
    if vent:
        s.add("INJ", "orifice", diameter="4 mm", cd=0.7)
        s.add("AMB", "boundary", fluid=liquid)
        s.connect("MV.out", "INJ.in")
        s.connect("INJ.out", "AMB.port")
    s.sense("TC", "temperature", "MV.out", units="K")
    return s


def _gas(sim, ref):
    """Share of the fluid at ``ref`` that is purge gas."""
    return float(sim.nout[sim.node(ref), L.O_GAS])


def _flow_then_purge(sim, purge=2.0):
    sim.open("MV")
    sim.run(0.5)
    sim.close("MV")
    sim.run(0.3)
    sim.open("PV")
    sim.run(purge)


@pytest.mark.parametrize("gas", PURGE_GASES)
def test_every_purge_gas_clears_a_water_line(gas):
    sim = Simulation(_rig("water", gas))
    _flow_then_purge(sim)
    assert _gas(sim, "MV.out") > 0.95
    assert sim.solver_stats()["forced_steps"] < 100


@pytest.mark.parametrize("liquid,gas", [("oxygen", "nitrogen"), ("ethanol", "helium"), ("methane", "air")])
def test_purge_pushes_propellant_out(liquid, gas):
    sim = Simulation(_rig(liquid, gas))
    _flow_then_purge(sim, purge=3.0)
    assert _gas(sim, "MV.out") > 0.95
    assert sim.nout[sim.node("MV.out"), L.O_RHO] < 50  # gas only: no liquid left
    if liquid == "oxygen":
        assert sim.read("TC") > 200  # the line warms once the LOX is gone
    assert sim.solver_stats()["forced_steps"] < 100


def test_purge_conserves_mass():
    """Dead-ended line: every gram the bottle loses ends up in the line."""
    sim = Simulation(_rig("water", "helium", vent=False))
    vol = [i for i in range(len(sim.net.NI)) if sim.net.NI[i, L.N_KIND] != L.NODE_BOUNDARY]
    m0 = sim.nout[vol, L.O_M].sum()
    _flow_then_purge(sim, purge=1.0)
    assert sim.nout[vol, L.O_M].sum() == pytest.approx(m0, rel=1e-6)


def test_only_lines_both_fluids_can_flow_into_carry_both():
    sim = Simulation(_rig("oxygen", "nitrogen"))
    net = sim.net
    i = sim.node("PV.out")  # behind the purge check valve: oxygen cannot get there
    assert net.fluids.names[net.NI[i, L.N_FLUID]] == "nitrogen" and net.NI[i, L.N_GX] < 0
    j = sim.node("MV.out")
    assert net.NI[j, L.N_GX] >= 0 and sim.nout[j, L.O_GAS] < 0.01  # starts full of LOX


def test_builder_names_foreign_fluid_conversions():
    net = build_network(_rig("oxygen", "helium"))
    assert any("TK holds only oxygen" in w and "helium" in w for w in net.warnings)


def test_a_propellant_cannot_purge():
    s = _rig("methane", "nitrogen")
    s.component("B").params["fluid"] = "oxygen"
    with pytest.raises(BuildError):
        build_network(s)


@pytest.mark.slow
def test_lox_purge_example_runs_in_real_time():
    sim = Simulation(lox_purge())
    sim.run(0.2)
    times = []
    for step, dur in (("V-M", 1.0), (None, 0.0), ("V-PG", 2.0)):
        if step == "V-PG":
            sim.close("V-M")
            sim.run(0.3)
        if step:
            sim.open(step)
        for _ in range(int(round(dur / 0.01))):
            t0 = time.perf_counter()
            sim.run(0.01)
            times.append(time.perf_counter() - t0)
    t = np.array(times) / 0.01
    assert t.mean() < 0.5
    assert t.max() < 1.5
    assert _gas(sim, "INJ.in") > 0.95
    assert sim.read("TC-INJ") > 200


@pytest.mark.slow
def test_nitrous_fill_purge_and_refill():
    """The nitrous fill example: fill, dump, air purge, then fill again, in real time."""
    sim = Simulation(nitrous_fill())
    times = []
    vented = [0.0]  # out of the run tank's vent, left open throughout

    def run(duration):
        for _ in range(int(round(duration / 0.01))):
            t0 = time.perf_counter()
            sim.run(0.01)
            times.append(time.perf_counter() - t0)
            vented[0] += sim.mass_flow("RTV") * 0.01

    sim.open("OFTV", "RTV")
    run(0.5)
    sim.open("OFV")
    run(5.0)
    filled = sim.mass("RT")
    assert filled > 1.0
    vent_at_fill = vented[0]
    sim.close("OFV")
    run(0.5)
    sim.open("ODV")
    run(2.0)
    sim.open("OPGS")
    run(3.0)
    assert _gas(sim, "OFV.out") > 0.9  # shop air has swept the fill line
    # the run tank's check valve kept its load: all it lost went out of its vent (what
    # was left in the line past the fill valve still runs in after it shuts)
    assert sim.mass("RT") + vented[0] - vent_at_fill > 0.99 * filled
    sim.close("OPGS", "ODV")
    run(0.5)
    before = sim.mass("RT")
    sim.open("OFV")
    run(4.0)
    assert sim.mass("RT") > before + 0.5  # the fill restarts through the air-filled line
    assert _gas(sim, "OFV.out") < 0.01
    t = np.array(times) / 0.01
    assert t.mean() < 0.5
    assert t.max() < 1.5
