"""Regression checks from the fluids validation batch (expected values from hand
calculations, NIST data or published flow models; see each test)."""
import math

import pytest

from owlfluids.io.system import System
from owlfluids.sim.simulation import Simulation

PSI = 6894.757
ATM = 101325.0


def _dead_headed(fluid, t, vol):
    s = System("deadhead")
    s.add("SUP", "boundary", fluid=fluid, pressure="500 psig", temperature=f"{t} K")
    s.add("TUBE", "fitting", k=10, diameter="10.2 mm")
    s.add("L", "volume", volume=vol, fluid=fluid, pressure="500 psig", temperature=f"{t} K")
    s.add("V", "valve", diameter="5 mm", cd=0.9, actuator="solenoid", open_time="5 ms", close_time="5 ms")
    s.add("A", "boundary", fluid=fluid, temperature=f"{t} K")
    s.connect("SUP.port", "TUBE.in")
    s.connect("TUBE.out", "L.a")
    s.connect("L.b", "V.in")
    s.connect("V.out", "A.port")
    return Simulation(s)


@pytest.mark.parametrize("fluid,t,vol", [("water", 293.15, "0.4 L"), ("water", 293.15, "5 L"),
                                         ("oxygen", 90.0, "0.4 L"), ("ethanol", 293.15, "0.4 L")])
def test_dead_headed_liquid_line_equalizes(fluid, t, vol):
    """A liquid volume behind a shut valve comes up to its supply, and stays there.

    It used to sit 70 psi low 50 ms after the close, with a phantom flow: a stiff liquid
    needs only micrograms to move tens of psi. Now the moving column first slams into the
    shut valve (water hammer), then rings down against the volume and the supply line.
    """
    sim = _dead_headed(fluid, t, vol)
    sim.open("V")
    sim.run(0.5)
    sim.close("V")
    peak = 0.0
    for _ in range(50):
        sim.run(0.001)
        peak = max(peak, sim.pressure("V.in"))
    assert (peak - ATM) / PSI > 2000.0
    sim.run(0.95)
    assert abs(sim.mass_flow("TUBE")) < 1e-4
    assert (sim.pressure("L") - ATM) / PSI == pytest.approx(500.0, abs=0.05)


@pytest.mark.parametrize("psia", [2400, 4500])
def test_helium_bottle_holds_its_real_mass(psia):
    """A 49 L helium bottle: helium is 8 % denser than ideal at 2,400 psia and 15 % at 4,500 (NIST)."""
    import CoolProp.CoolProp as CP

    s = System("bottle")
    s.add("K", "tank", fluid="helium", volume="49 L", pressure=f"{psia} psi", temperature="293.15 K")
    s.add("O", "orifice", cda="1 mm2")
    s.add("A", "boundary", fluid="helium")
    s.connect("K.top", "O.in")
    s.connect("O.out", "A.port")
    sim = Simulation(s)
    expected = CP.PropsSI("D", "P", psia * PSI, "T", 293.15, "Helium") * 0.049
    assert sim.mass("K") == pytest.approx(expected, rel=0.005)


def test_helium_warms_through_a_regulator():
    """Helium is above its inversion temperature: 3,000 to 500 psig isenthalpic warms it 10.6 K."""
    import CoolProp.CoolProp as CP

    s = System("reg")
    s.add("SUP", "boundary", fluid="helium", pressure="3000 psi", temperature="293.15 K")
    s.add("R", "regulator", cv=0.2, setpoint="500 psig", droop_on="off")
    s.add("V", "volume", volume="1 L", fluid="helium", pressure="1 atm", temperature="293.15 K")
    s.add("O", "orifice", cda="2 mm2")
    s.add("A", "boundary", fluid="helium")
    s.connect("SUP.port", "R.in")
    s.connect("R.out", "V.a")
    s.connect("V.b", "O.in")
    s.connect("O.out", "A.port")
    sim = Simulation(s)
    sim.run(10.0)
    h = CP.PropsSI("H", "P", 3000 * PSI, "T", 293.15, "Helium")
    t_jt = CP.PropsSI("T", "P", sim.pressure("V"), "H", h, "Helium")
    assert t_jt - 293.15 > 10.0
    assert sim.temperature("V") == pytest.approx(t_jt, abs=1.0)


def _dyer_hem(cpn, t, p_up, p_dn=ATM):
    """Dyer's blend of incompressible flow and the true (isentropic, choked) HEM flux, kg/s/m2."""
    import CoolProp.CoolProp as CP
    import numpy as np

    psat = CP.PropsSI("P", "T", t, "Q", 0, cpn)
    rho = CP.PropsSI("D", "T", t, "Q", 0, cpn)
    h1, s1 = CP.PropsSI("H", "T", t, "Q", 0, cpn), CP.PropsSI("S", "T", t, "Q", 0, cpn)
    g_hem = 0.0
    for p in np.linspace(p_dn * 1.5, psat * 0.999, 300):
        h, d = CP.PropsSI("H", "P", p, "S", s1, cpn), CP.PropsSI("D", "P", p, "S", s1, cpn)
        g_hem = max(g_hem, d * math.sqrt(max(2 * (h1 - h), 0.0)))
    g_hem = math.sqrt(g_hem ** 2 + 2 * rho * (p_up - psat))
    g_spi = math.sqrt(2 * rho * (p_up - p_dn))
    k = math.sqrt((p_up - p_dn) / (psat - p_dn))
    return k / (1 + k) * g_spi + 1 / (1 + k) * g_hem


@pytest.mark.parametrize("fluid,cpn,t", [("nitrous", "NitrousOxide", 293.15), ("nitrous", "NitrousOxide", 273.15),
                                         ("oxygen", "Oxygen", 110.0), ("nitrogen", "Nitrogen", 90.0)])
def test_saturated_tank_drains_at_dyer_flux(fluid, cpn, t):
    """Saturated liquid flashing through an orifice to the atmosphere matches Dyer's model
    with the real HEM flux (it read 17 to 20 % low for nitrous, whose HEM term was about 0)."""
    import CoolProp.CoolProp as CP

    psat = CP.PropsSI("P", "T", t, "Q", 0, cpn)
    s = System("flash")
    s.settings["line_friction"] = "off"  # Dyer's flux is the orifice's alone
    s.add("TK", "tank", fluid=fluid, volume="100 L", fill=0.8, pressure=f"{psat} Pa", temperature=f"{t} K",
          diameter="0.3 m")
    s.add("O", "orifice", cda="1 mm2")
    s.add("VV", "volume", volume="0.1 L", fluid=fluid, pressure="1 atm", temperature="300 K")
    s.add("O2", "orifice", cda="5000 mm2")
    s.add("DN", "boundary", fluid=fluid, pressure="1 atm", temperature="300 K")
    s.connect("TK.bottom", "O.in")
    s.connect("O.out", "VV.a")
    s.connect("VV.b", "O2.in")
    s.connect("O2.out", "DN.port")
    sim = Simulation(s)
    sim.run(0.3)
    expected = _dyer_hem(cpn, t, sim.pressure("TK.bottom"))
    assert sim.mass_flow("O") / 1e-6 == pytest.approx(expected, rel=0.06)


def _real_choked_flux(cpn, p0, t0):
    """Largest rho sqrt(2 (h0 - h)) along the isentrope from (p0, T0): the real choked flux."""
    import CoolProp.CoolProp as CP
    import numpy as np

    h0, s0 = CP.PropsSI("H", "P", p0, "T", t0, cpn), CP.PropsSI("S", "P", p0, "T", t0, cpn)
    best = 0.0
    for p in np.linspace(0.2 * p0, 0.9999 * p0, 600):
        h, d = CP.PropsSI("H", "P", p, "S", s0, cpn), CP.PropsSI("D", "P", p, "S", s0, cpn)
        best = max(best, d * math.sqrt(max(2 * (h0 - h), 0.0)))
    return best


@pytest.mark.parametrize("fluid,cpn,psia,t", [("nitrous", "NitrousOxide", 800, 300.0),
                                              ("nitrogen", "Nitrogen", 300, 120.0),
                                              ("nitrogen", "Nitrogen", 500, 140.0),
                                              ("nitrogen", "Nitrogen", 5000, 300.0),
                                              ("methane", "Methane", 3000, 300.0)])
def test_dense_gas_chokes_at_its_real_flux(fluid, cpn, psia, t):
    """Choked flow of a dense real gas: cp/cv in the ideal formula read 17 to 42 % high."""
    s = System("choke")
    s.add("UP", "boundary", fluid=fluid, pressure=f"{psia} psi", temperature=f"{t} K")
    s.add("O", "orifice", cda="1 mm2")
    s.add("VV", "volume", volume="0.1 L", fluid=fluid, pressure="1 atm", temperature=f"{t} K")
    s.add("O2", "orifice", cda="2000 mm2")
    s.add("DN", "boundary", fluid=fluid, pressure="1 atm", temperature=f"{t} K")
    s.connect("UP.port", "O.in")
    s.connect("O.out", "VV.a")
    s.connect("VV.b", "O2.in")
    s.connect("O2.out", "DN.port")
    sim = Simulation(s)
    sim.run(0.05)
    assert sim.mass_flow("O") / 1e-6 == pytest.approx(_real_choked_flux(cpn, psia * PSI, t), rel=0.02)


@pytest.mark.parametrize("material,cp_room,dh", [("steel", 470.5, 80.3e3), ("aluminum", 942.9, 157.1e3)])
def test_wall_gives_up_nist_heat_from_room_to_lox_temperature(material, cp_room, dh):
    """Heat a kilogram of wall gives up from 293 K to 90 K: NIST's 304 stainless and
    6061-T6 fits (a constant room cp read 26 % and 16 % high, so chilldown took too much LOX)."""
    import numpy as np

    from owlfluids.components.library import MATERIALS
    from owlfluids.core.kernel import _wall_cp

    mat = MATERIALS[material]
    assert mat["cp"] == pytest.approx(cp_room)
    t = np.linspace(90.0, 293.15, 400)
    cp = np.array([mat["cp"] * _wall_cp(mat["curve"], tk) for tk in t])
    assert np.trapezoid(cp, t) == pytest.approx(dh, rel=0.01)


def test_tank_without_a_diameter_has_liquid_head():
    """A tank with no diameter is a cylinder four diameters long, liquid head included."""
    s = System("head")
    s.add("TK", "tank", fluid="water", pressurant="nitrogen", volume="100 L", fill=0.5, pressure="50 psi",
          temperature="293.15 K")
    sim = Simulation(s)
    d = (0.1 / math.pi) ** (1.0 / 3.0)
    head = 998.2 * 9.80665 * 0.05 / (math.pi * d * d / 4.0)
    assert sim.pressure("TK.bottom") - sim.pressure("TK.top") == pytest.approx(head, rel=0.01)


def test_boundary_to_boundary_orifice_runs():
    """An orifice straight between two boundaries has no states; it still flows (GN2 choked, 100 psia)."""
    s = System("bb")
    s.add("UP", "boundary", fluid="nitrogen", pressure="100 psi", temperature="300 K")
    s.add("O", "orifice", cda="1 mm2")
    s.add("DN", "boundary", fluid="nitrogen")
    s.connect("UP.port", "O.in")
    s.connect("O.out", "DN.port")
    sim = Simulation(s)
    sim.run(0.01)
    assert sim.mass_flow("O") / 1e-6 == pytest.approx(_real_choked_flux("Nitrogen", 100 * PSI, 300.0), rel=0.01)


def test_runs_shorter_than_a_step_add_up(gas_blowdown):
    sim = Simulation(gas_blowdown())
    for _ in range(40):
        sim.run(sim.dt / 4)
    assert sim.steps == 10
    sim.run(0.0015)
    sim.run(0.0015)
    assert sim.steps == 13


@pytest.mark.parametrize("cpn,t", [("NitrousOxide", 293.15), ("NitrousOxide", 273.15)])
def test_saturated_liquid_boundary_flashes_at_dyer_flux(cpn, t):
    """A boundary exactly at the vapor pressure supplies saturated liquid when asked to
    (it was read as vapor, flowing at half the flux)."""
    import CoolProp.CoolProp as CP

    psat = CP.PropsSI("P", "T", t, "Q", 0, cpn)
    s = System("flash")
    s.settings["line_friction"] = "off"  # Dyer's flux is the orifice's alone
    s.add("UP", "boundary", fluid="nitrous", pressure=f"{psat} Pa", temperature=f"{t} K", phase="liquid")
    s.add("O", "orifice", cda="1 mm2")
    s.add("DN", "boundary", fluid="nitrous", pressure="1 atm", temperature="300 K")
    s.connect("UP.port", "O.in")
    s.connect("O.out", "DN.port")
    sim = Simulation(s)
    sim.run(1.0)  # the line to it gets flowing, flashing as it does
    assert sim.mass_flow("O") / 1e-6 == pytest.approx(_dyer_hem(cpn, t, psat), rel=0.06)
    s.component("UP").params["phase"] = "auto"
    assert any("vapor pressure" in w for w in Simulation(s).net.warnings)


def _water_line(length="10 m"):
    """100 psig water through 10 m of 10 mm bore tubing to a fast valve that dumps to the air."""
    s = System("hammer")
    s.add("SUP", "boundary", fluid="water", pressure="100 psig", temperature="293.15 K")
    s.add("V", "valve", diameter="8 mm", cd=0.9, actuator="solenoid", open_time="1 ms", close_time="1 ms")
    s.add("A", "boundary", fluid="water", temperature="293.15 K")
    s.connect("SUP.port", "V.in", length=length, diameter="10 mm")
    s.connect("V.out", "A.port", length=0)
    return Simulation(s)


def test_fast_close_on_a_long_water_line_surges_to_joukowsky():
    """Shutting a valve faster than a wave crosses the line (L/c = 6.7 ms here) stops the
    column against it: the surge is rho*c*v (Joukowsky), about 4600 psi at 21 m/s."""
    import CoolProp.CoolProp as CP

    sim = _water_line()
    sim.open("V")
    sim.run(1.0)
    p0 = sim.pressure("V.in")
    rho = CP.PropsSI("D", "T", 293.15, "P", p0, "Water")
    c = CP.PropsSI("A", "T", 293.15, "P", p0, "Water")
    v = sim.mass_flow("V") / rho / (math.pi * 0.01**2 / 4)
    sim.close("V")
    peak = 0.0
    for _ in range(60):
        sim.run(0.0005)
        peak = max(peak, sim.pressure("V.in"))
    # the lumped line (one mass of fluid, its volume at the valve) gives rho*c*v exactly;
    # backward Euler and the 1 ms close take a little off
    assert 0.8 < (peak - p0) / (rho * c * v) < 1.05


def test_a_long_line_takes_time_to_get_flowing():
    """Opening onto 10 m of still water: the supply's pressure has to accelerate the whole
    column, so the flow rises as v_ss*tanh(t/tau), tau = rho*L*v_ss/dp = 0.31 s here."""
    sim = _water_line()
    sim.open("V")
    sim.run(2.0)
    q_ss = sim.mass_flow("V")
    tau = 998.2 * 10.0 * (q_ss / 998.2 / (math.pi * 0.01**2 / 4)) / (sim.pressure("SUP") - ATM)
    sim = _water_line()
    sim.open("V")
    for t in (0.05, 0.1, 0.2):
        sim.run(0.05 if t < 0.2 else 0.1)
        assert sim.mass_flow("V") / q_ss == pytest.approx(math.tanh(t / tau), rel=0.03)
    short = _water_line("0.5 m")
    short.open("V")
    short.run(0.05)
    assert short.mass_flow("V") / q_ss > 0.9


def _empty_fill(**tank):
    """35 psig saturated LN2 into a warm, empty 5 L tank with a steel shell, vented on top."""
    s = System("fill")
    s.settings["sensor_noise"] = "off"
    s.add("D", "boundary", fluid="nitrogen", pressure="35 psig", phase="liquid", temperature="89.0 K")
    s.add("FV", "valve", cv=0.2, actuator="solenoid")
    s.add("R", "tank", fluid="nitrogen", volume="5 L", wall_mass="2 kg", wall_material="stainless",
          diameter="0.15 m", **tank)
    s.add("VENT", "orifice", cda="10 mm2")
    s.add("ATM", "boundary", fluid="nitrogen")
    s.connect("D.port", "FV.in")
    s.connect("FV.out", "R.bottom")
    s.connect("R.top", "VENT.in")
    s.connect("VENT.out", "ATM.port")
    s.sense("LV", "level", at="R")
    return s


def test_an_empty_warm_tank_fills_with_liquid_and_overflows_its_vent():
    """fill 0 is an empty tank of warm gas: LN2 pools under it, boils off until the shell is
    cold, collects, and once the tank is full spills out the vent as fast as it comes in.
    It used to error (no liquid above 126 K), and a gas tank of the same start oscillated
    between 12 and 88 psia once full."""
    import CoolProp.CoolProp as CP

    sim = Simulation(_empty_fill(fill=0), step_budget=200)  # forced steps the same on any machine
    assert sim.read("LV") == 0.0 and sim.temperature("R.top") == pytest.approx(293.15, abs=0.1)
    sim.open("FV")
    # the line under the empty tank starts full of its warm gas: the LN2 slamming into it
    # and flashing is a hard first few milliseconds, which may take a forced step
    sim.run(1.0)
    forced = sim.solver_stats()["forced_steps"]
    assert forced <= 1
    sim.run(59.0)
    assert 0.05 < sim.read("LV") < 0.5 and sim.temperature("R.top") > 110.0  # chilling, gas still warm
    lowest = 1.0
    for _ in range(170):
        sim.run(1.0)
        lowest = min(lowest, sim.mass_flow("VENT"))
    assert lowest > 0.0  # the vent never draws air back in
    # full: the liquid region takes the tank, at the density it holds liquid at (saturated
    # at the tank's starting 1 atm; the warmer liquid it fills with would fit 4 % less)
    rho_l = CP.PropsSI("D", "P", ATM, "Q", 0, "Nitrogen")
    assert sim.mass("R") == pytest.approx(rho_l * 5e-3, rel=0.01)
    assert sim.read("LV") > 0.99
    assert sim.mass_flow("VENT") == pytest.approx(sim.mass_flow("FV"), rel=0.02)
    assert sim.solver_stats()["forced_steps"] == forced
    # a gas tank its own liquid can reach is made the same empty tank, with a note
    gas = Simulation(_empty_fill(pressure="1 atm", temperature="293.15 K"))
    assert any(w.startswith("R: nitrogen liquid can be filled into") for w in gas.net.warnings)
    assert gas.net.comp_nodes["R"] == sim.net.comp_nodes["R"]
