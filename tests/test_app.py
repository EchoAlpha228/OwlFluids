"""Desktop app smoke tests (offscreen)."""
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QPointF  # noqa: E402

from owlfluids import units  # noqa: E402
from owlfluids.app.window import MainWindow  # noqa: E402
from owlfluids.io.system import System  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


@pytest.mark.gui
def test_edit_save_and_run(app, tmp_path):
    w = MainWindow()
    w.show()
    sc = w.scene
    from PySide6.QtCore import QPointF

    sc.add_component("tank", QPointF(0, 0))
    sc.add_component("valve", QPointF(150, 0))
    sc.add_component("boundary", QPointF(300, 0))
    sc.connect_ports("NT-1.top", "XV-1.in")  # the valve takes the tank's nitrogen once wired to it
    sc.connect_ports("NV-1.out", "BND-1.port")
    sc.system.sense("PT-K1", "pressure", "NT-1.top", units="psi")
    assert w.dirty
    w.path = tmp_path / "s.yaml"
    assert w.save()
    w.open_file(tmp_path / "s.yaml")
    assert [c.id for c in w.scene.system.components] == ["NT-1", "NV-1", "BND-1"]

    w.run()
    deadline = time.time() + 60
    while w.runner is None and time.time() < deadline:
        pump(app, 0.05)
    assert w.runner is not None, w.status_time.text()
    p0 = w.runner.frame.sensors["PT-K1"]
    w._toggle_valve("NV-1")
    pump(app, 1.0)
    assert w.runner.frame.commands["NV-1"] == 1.0
    assert w.runner.frame.sensors["PT-K1"] < p0
    f = w.runner.frame
    assert f.clean_sensors["PT-K1"] != f.sensors["PT-K1"]  # noisy for plots and logs
    shown = w._sensor_values(f)["PT-K1"]
    assert shown == f"{units.convert(f.clean_sensors['PT-K1'], 'psi'):.4g} psi"  # clean on the schematic
    w.stop()
    assert w.runner is None
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_examples_load_and_lay_out(app):
    w = MainWindow()
    for name in ("gn2-blowdown", "lox-feed", "test-stand", "nitrous-fill"):
        w.load_example(name)
        assert len(w.scene.items_by_id) == len(w.scene.system.components)
        assert all(c.position is not None for c in w.scene.system.components)
    w.dirty = False
    w.close()


def test_near_zero_flows_show_as_zero():
    from owlfluids.app.window import _flow_text

    assert _flow_text(3e-7) == "0 kg/s" and _flow_text(-5e-5) == "0 kg/s"
    assert _flow_text(0.0123) == "0.0123 kg/s" and _flow_text(-2.5) == "-2.5 kg/s"


@pytest.mark.gui
def test_update_check_reports_through_the_gui_thread(app, monkeypatch, tmp_path):
    from owlfluids import update
    from owlfluids.app import updates

    monkeypatch.setattr(update, "CONFIG", tmp_path / "update.json")
    shown = []
    monkeypatch.setattr(updates.QMessageBox, "information", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(update, "latest_release", lambda: None)
    w = MainWindow()
    assert [a.text() for a in w.menuBar().actions()][-1] == "&Help"
    w.updater.check_on_start()  # not frozen: no check
    w.updater.check()
    pump(app, 0.3)
    assert shown and "up to date" in shown[0]
    d = updates.UpdateSettings(w)
    d.token.setText(" tok ")
    d._ok()
    assert update.load_config() == {"token": "tok", "check_on_start": True}
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_quiet_update_notice_does_not_interrupt_a_run(app, monkeypatch):
    from owlfluids import update
    from owlfluids.app import updates

    monkeypatch.setattr(update, "frozen", lambda: True)
    monkeypatch.setattr(updates.QMessageBox, "exec", lambda *a: pytest.fail("no dialog during a run"))
    rel = update.Release(version="99.0.0", tag="v99.0.0", url="u", asset_name="a.exe", asset_api_url="x", size=1)
    w = MainWindow()
    w.runner = object()  # a run in progress
    w.updater._on_checked(rel, True)
    assert "99.0.0" in w.statusBar().currentMessage()
    w.runner = None
    w.dirty = False
    w.close()


def test_recent_files_and_last_folder(tmp_path):
    from owlfluids.app import prefs

    files = []
    for i in range(prefs.RECENT_MAX + 2):
        f = tmp_path / f"s{i}.yaml"
        f.write_text("name: s\n")
        files.append(f)
        prefs.add_recent(f)
    prefs.add_recent(files[3])  # opening one again moves it to the top, once
    recent = prefs.recent()
    assert recent[0] == str(files[3].resolve())
    assert len(recent) == prefs.RECENT_MAX and len(set(recent)) == len(recent)
    files[3].unlink()  # a deleted file drops out of the list
    assert str(files[3].resolve()) not in prefs.recent()
    assert prefs.last_dir() == str(tmp_path.resolve())


@pytest.mark.gui
@pytest.mark.parametrize("example, a, b", [
    ("test-stand", "V-OXM.in", "TEE-OXD.a"),
    ("test-stand", "V-FUM.in", "TEE-FUD.a"),
    ("lox-purge", "V-PG.out", "CK-PG.in"),
])
def test_wires_route_around_parts(app, example, a, b):
    """Lines whose simple shapes all run through a part (here the wire's own valve) take a clear detour."""
    from owlfluids.app import routing

    w = MainWindow()
    w.load_example(example)
    sc = w.scene
    wire = next(x for x in sc.wires if {x.a, x.b} == {a, b})
    obstacles = [it.obstacle() for it in sc.items_by_id.values()]
    assert routing.cost(wire.points, obstacles) < routing.HIT_COST
    w.close()


@pytest.mark.gui
def test_sensors_on_lines(app):
    w = MainWindow()
    w.show()
    w.load_example("lox-feed")
    sc = w.scene
    wire = next(x for x in sc.wires if {x.a, x.b} == {"V-M.out", "INJ.in"})
    p = sc.add_line_sensor(wire, "pressure")
    q = sc.add_line_sensor(wire, "mass_flow")
    assert (p.id, q.id) == ("OPT-1", "OFM-1")  # oxidizer pressure and flow
    assert q.line == ("V-M.out", "INJ.in")  # positive the way the valve passes fluid
    assert set(sc.sensor_items) >= {"OPT-1", "OFM-1", "PT-TK"}
    a, b = sc.sensor_items["OPT-1"].pos(), sc.sensor_items["OFM-1"].pos()
    assert a != b and a.y() == b.y()  # kept clear of each other, above the line
    w.run()
    deadline = time.time() + 60
    while w.runner is None and time.time() < deadline:
        pump(app, 0.05)
    assert w.runner is not None
    w._toggle_valve("V-M")
    pump(app, 1.0)
    assert sc.sensor_labels["OFM-1"][1].text().endswith("kg/s")
    assert float(sc.sensor_labels["OFM-1"][1].text().split()[0]) > 0.5
    assert sc.sensor_labels["OPT-1"][1].text().endswith("psi")
    w.stop()
    sc.clearSelection()
    sc.sensor_items["OPT-1"].setSelected(True)
    assert w.properties.findChild(QtWidgets.QLineEdit).text() == "OPT-1"  # the sensor's own panel
    sc.delete_selected()
    assert "OPT-1" not in [s.id for s in sc.system.sensors] and "OPT-1" not in sc.sensor_items
    sc.clearSelection()
    wire.setSelected(True)
    sc.delete_selected()  # the line goes; its sensors stay where they were, on no line
    fm = next(s for s in sc.system.sensors if s.id == "OFM-1")
    assert fm.line is None and fm.pos is not None and not sc.sensor_items["OFM-1"].attached
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_sensors_go_anywhere_on_a_line(app, tmp_path):
    from owlfluids.app.schematic import _length, _point_at

    w = MainWindow()
    w.show()
    w.load_example("lox-feed")
    sc = w.scene
    feed = next(x for x in sc.wires if {x.a, x.b} == {"TK.bottom", "F1.in"})
    n = _length(feed.points)
    spot, level = _point_at(feed.points, 0.3 * n)
    s = sc.add_sensor("pressure", spot + (QPointF(0, 8) if level else QPointF(8, 0)))  # beside the line: snaps on
    assert s.line == ("TK.bottom", "F1.in") and s.along == pytest.approx(0.3, abs=0.02)
    assert s.id == "OPT-1" and sc.sensor_items[s.id].attached
    tap = sc.sensor_items[s.id].pos() + sc.sensor_items[s.id].anchor
    assert (tap - spot).manhattanLength() < 2  # the tap is where it was dropped

    # dragged onto another line, it reads there; dropped far from every line, it is loose
    press = next(x for x in sc.wires if {x.a, x.b} == {"REG.out", "V-P.in"})
    to, _ = _point_at(press.points, _length(press.points) / 2)
    item = sc.sensor_items[s.id]
    sc.drag_sensor(item, to, drop=True)
    assert set(s.line) == {"REG.out", "V-P.in"} and s.id == "NPT-1"  # its default name follows the nitrogen
    sc.drag_sensor(sc.sensor_items[s.id], QPointF(2000, 2000), drop=True)
    assert s.line is None and s.pos == (2000, 2000) and not sc.sensor_items[s.id].attached

    # a flow meter dropped between two tees reads the flow along that line
    t = sc.add_sensor("mass_flow", QPointF(-3000, -3000))
    assert t.line is None and t.pos is not None
    sc.drag_sensor(sc.sensor_items[t.id], _point_at(feed.points, n / 2)[0], drop=True)
    assert t.line == ("TK.bottom", "F1.in")  # out of the tank
    path = tmp_path / "placed.yaml"
    sc.system.save(path)
    again = System.load(path)
    assert [x.to_dict() for x in again.sensors] == [x.to_dict() for x in sc.system.sensors]
    assert not again.notes
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_middle_button_drags_the_schematic(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    w.load_example("test-stand")
    v = w.view
    pump(app, 0.1)
    k = v.transform().m11()
    vp = v.viewport()
    start = vp.rect().center()
    before = v.mapToScene(start)
    QTest.mousePress(vp, Qt.MiddleButton, Qt.NoModifier, start)
    QTest.mouseMove(vp, start + QPoint(80, 40))
    QTest.mouseRelease(vp, Qt.MiddleButton, Qt.NoModifier, start + QPoint(80, 40))
    moved = v.mapToScene(start) - before  # the drawing follows the mouse, even past its edge
    assert moved.x() == pytest.approx(-80 / k, abs=3 / k) and moved.y() == pytest.approx(-40 / k, abs=3 / k)
    w.dirty = False
    w.close()


def test_tank_drawing_follows_its_fill():
    from owlfluids.app import symbols
    from owlfluids.app.schematic import _tank_state

    w, h = 60, 110
    assert symbols.level_height(0.5, w, h) == pytest.approx(h / 2, abs=0.1)  # symmetric
    assert symbols.level_height(0.0, w, h) == 0 and symbols.level_height(1.0, w, h) == pytest.approx(h)
    # the rounded bottom holds less per unit height, so a low fill stands higher than its share
    assert symbols.level_height(0.05, w, h) > 0.05 * h
    st = _tank_state({"fluid": "oxygen", "pressurant": "helium", "fill": 0.3})
    assert st["fill"] == 0.3 and st["gas_colour"] == symbols.fluid_colour("helium", gas=True)
    assert _tank_state({"fluid": "nitrous", "fill": "0.6"})["gas_colour"] == symbols.fluid_colour("nitrous", gas=True)
    assert "fill" not in _tank_state({"fluid": "nitrogen", "pressure": "1000 psi"})  # a gas bottle
    assert _tank_state({"fluid": "water"})["fill"] == 1.0


def test_labels_show_normally_open_and_set_pressures():
    from owlfluids.app.schematic import name_text
    from owlfluids.io.system import Component

    def label(ctype, **prm):
        return name_text(Component(id="X", type=ctype, params=prm))

    assert label("valve", normally="open") == "X  NO" and label("valve") == "X"
    assert label("solenoid", normally="open") == "X  NO"
    assert label("manual_valve", position=1) == "X  NO" and label("manual_valve", position=0) == "X"
    assert label("regulator", setpoint="100 psig") == "X  100 psig"
    assert label("relief_valve", set_pressure="940  psi") == "X  940 psi"
    assert label("burst_disk", burst_pressure="1500 psi") == "X  1500 psi"
    assert label("regulator", setpoint="100 psig") != name_text(
        Component(id="X", type="regulator", params={"setpoint": "100 psig"}), "120 psig")  # a knob turned in a run
    assert label("tee") == ""  # plumbing goes unnamed


@pytest.mark.gui
def test_turned_regulator_and_edited_valve_relabel(app):
    from owlfluids import units

    w = MainWindow()
    w.load_example("lox-feed")
    sc = w.scene
    vp = sc.system.component("V-P")
    assert sc.labels["V-P"][0].text() == "V-P  NO"
    vp.params["normally"] = "closed"
    sc.refresh_names()
    assert sc.labels["V-P"][0].text() == "V-P"
    reg = sc.system.component("REG")
    assert sc.labels["REG"][0].text() == "REG  300 psi"
    sc.running = True
    sc.show_setpoint(reg.id, f"{units.convert(units.parse('80 psig'), 'psig'):.0f} psig")
    assert sc.labels[reg.id][0].text() == f"{reg.id}  80 psig"
    sc.set_running(False)  # Stop: back to the system's setpoint
    assert sc.labels[reg.id][0].text().endswith(str(reg.params["setpoint"]))
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_default_names_follow_commodity(app):
    w = MainWindow()
    w.show()
    sc = w.scene
    from PySide6.QtCore import QPointF

    tank = sc.add_component("tank", QPointF(0, 0))
    v1 = sc.add_component("valve", QPointF(150, 0))
    v2 = sc.add_component("valve", QPointF(300, 0))
    cv = sc.add_component("check_valve", QPointF(450, 0))
    rv = sc.add_component("relief_valve", QPointF(600, 0))
    tee = sc.add_component("tee", QPointF(0, 150))
    assert [c.id for c in sc.system.components] == ["NT-1", "XV-1", "XV-2", "XC-1", "XRV-1", "TEE-1"]
    assert sc.labels["TEE-1"][0].text() == ""  # plumbing goes unnamed
    assert sc.labels["XRV-1"][0].text() == "XRV-1  500 psi"  # with its set pressure
    sc.connect_ports("NT-1.top", "XV-1.in")
    sc.connect_ports("NV-1.out", "XV-2.in")
    assert (v1.id, v2.id) == ("NV-1", "NV-2")
    tank.params["fluid"] = "LOX"
    sc.refresh_media()
    assert (tank.id, v1.id, v2.id, cv.id, rv.id, tee.id) == ("OT-1", "OV-1", "OV-2", "XC-1", "XRV-1", "TEE-1")
    assert ("OT-1.top", "OV-1.in") in sc.system.connections
    wire = next(x for x in sc.wires if "OV-1.out" in (x.a, x.b))
    s = sc.add_line_sensor(wire, "pressure")
    assert s.id == "OPT-1"
    w._rename("OV-2", "MAIN")  # named by hand: it keeps that name
    tank.params["fluid"] = "ethanol"
    sc.refresh_media()
    assert (tank.id, v1.id, v2.id, s.id) == ("FT-1", "FV-1", "MAIN", "FPT-1")
    sc.clearSelection()
    sc.items_by_id["FV-1"].setSelected(True)
    w.properties.focus_id()
    assert w.properties._ident.text() == "FV-1" and w.properties._ident.selectedText() == "FV-1"
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_synnax_setup_saves_mapping_with_system_and_login_with_user(app):
    from PySide6.QtCore import Qt

    from owlfluids.app import prefs
    from owlfluids.app.synnax_setup import SynnaxDialog
    from owlfluids.examples import lox_feed

    s = lox_feed()
    d = SynnaxDialog(s)
    ids = [d.sensor_table.item(r, 1).text() for r in range(d.sensor_table.rowCount())]
    assert ids == [x.id for x in s.sensors]
    assert d.sensor_table.item(0, 3).text() == ids[0].lower().replace("-", "_")
    d.host.setText("stand-01")
    d.password.setText("secret")
    d.mode.setCurrentIndex(1)  # HITL
    d.sensor_table.item(1, 0).setCheckState(Qt.Unchecked)
    d.sensor_table.item(0, 3).setText("pt_tank")
    d._ok()
    assert d.result() == QtWidgets.QDialog.Accepted and d.changed
    assert s.synnax["mode"] == "hitl" and s.synnax["exclude"] == [ids[1]]
    assert s.synnax["sensors"][ids[0]] == "pt_tank" and ids[1] not in s.synnax["sensors"]
    assert "password" not in s.synnax and "host" not in s.synnax
    assert prefs.synnax_connection()["host"] == "stand-01"

    again = SynnaxDialog(s)
    assert again.host.text() == "stand-01" and again.password.text() == "secret"
    assert again.sensor_table.item(1, 0).checkState() == Qt.Unchecked
    assert again.sensor_table.item(0, 3).text() == "pt_tank"
    cfg = again.config()
    assert cfg.mode == "hitl" and cfg.exclude == [ids[1]]

    again.sensor_table.item(2, 3).setText("pt_tank")  # the same channel twice is refused
    again._ok()
    assert again.result() != QtWidgets.QDialog.Accepted and not again.error.isHidden()
    assert "pt_tank" in again.error.text()


@pytest.mark.gui
def test_synnax_test_connection_reports_in_the_dialog(app):
    from owlfluids.app.synnax_setup import SynnaxDialog
    from owlfluids.examples import lox_feed

    class Link:
        warnings = []

        def __init__(self, cfg):
            pass

        def existing(self, names):
            return names[:1]

        def core_version(self):
            return "0.60.0"

        def disconnect(self):
            pass

    class Down:
        def __init__(self, cfg):
            raise ConnectionError("connection refused")

    d = SynnaxDialog(lox_feed())
    for factory, expect in ((Link, "Connected to Synnax Core 0.60.0"), (Down, "connection refused")):
        d.link_factory = factory
        d.test_connection()
        deadline = time.time() + 5
        while not d.test_button.isEnabled() and time.time() < deadline:
            pump(app, 0.05)
        assert expect in d.test_status.text()


@pytest.mark.gui
def test_synnax_setup_starts_from_synnax_desktop_when_it_shares_its_core(app):
    import json
    import socket

    from owlfluids.app import prefs
    from owlfluids.app.synnax_setup import SynnaxDialog
    from owlfluids.drivers.synnax import desktop_file
    from owlfluids.examples import lox_feed

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    desktop_file().write_text(json.dumps({"host": "127.0.0.1", "port": port, "secure": False, "api_key": "k"}))
    try:
        d = SynnaxDialog(lox_feed())
        assert d.core.currentData() is True and not d.password.isVisibleTo(d) and not d.host.isVisibleTo(d)
        assert f"127.0.0.1:{port}" in d.desktop_note.text() and "API key" in d.desktop_note.text()
        d._ok()
        assert d.result_config.desktop and prefs.synnax_connection()["desktop"] is True
        d = SynnaxDialog(lox_feed())
        d.core.setCurrentIndex(1)  # a Core at an address
        assert d.host.isVisibleTo(d) and d.password.isVisibleTo(d) and d.desktop_note.isHidden()
        d._ok()
        assert prefs.synnax_connection()["desktop"] is False
        assert SynnaxDialog(lox_feed()).core.currentData() is False  # the choice is remembered
    finally:
        listener.close()


@pytest.mark.gui
def test_synnax_setup_says_when_synnax_desktop_shares_nothing(app):
    from owlfluids.app.synnax_setup import SynnaxDialog
    from owlfluids.examples import lox_feed

    d = SynnaxDialog(lox_feed())
    assert d.core.currentData() is False  # no desktop.json: start from an address
    d.core.setCurrentIndex(0)
    assert "1.0 and older" in d.desktop_note.text()


@pytest.mark.gui
def test_quick_start_guide_opens_from_help(app):
    from owlfluids.app.guide import GUIDE, GuideWindow

    assert GUIDE.is_file()
    w = MainWindow()
    w.show_guide()
    g = w._guide
    assert isinstance(g, GuideWindow) and g.isVisible()
    text = g.browser.toPlainText()
    assert "Synnax Desktop" in text and "Test connection" in text
    titles = [g.contents.item(i).text().strip() for i in range(g.contents.count())]
    assert "5. Connecting to Synnax" in titles and "Synnax Desktop (easiest)" in titles
    assert g.browser.verticalScrollBar().value() == 0  # opens at the top
    assert g.show_section("troubleshooting") and not g.show_section("no such heading")
    g.find_box.setText("desktop.json")
    assert g.browser.textCursor().selectedText() == "desktop.json"
    w.show_guide()  # F1 again raises the same window
    assert w._guide is g
    g.close()
    w.dirty = False
    w.close()


def test_quick_start_guide_names_real_menus_and_examples():
    """The guide names menu items, examples and settings that exist, so it can't drift silently."""
    from owlfluids.app.guide import guide_text
    from owlfluids.drivers.synnax import SynnaxConfig
    from owlfluids.examples import EXAMPLES

    text = guide_text()
    for name in EXAMPLES:
        assert f"`{name}`" in text, name
    for field in SynnaxConfig.__dataclass_fields__:
        assert f"`{field}`" in text, field
    src = (Path(__file__).parents[1] / "owlfluids" / "app" / "window.py").read_text(encoding="utf-8")
    for item in ("Synnax setup…", "Connect to Synnax…", "Check for updates…", "Update settings…", "Quick start guide"):
        assert item in src and item in text, item


@pytest.mark.gui
def test_a_selected_line_edits_its_length_and_diameter(app, tmp_path):
    w = MainWindow()
    w.show()
    w.load_example("lox-feed")
    sc = w.scene
    wire = next(x for x in sc.wires if {x.a, x.b} == {"V-M.out", "INJ.in"})
    sc.clearSelection()
    wire.setSelected(True)
    eds = {w.properties._layout.itemAt(2).widget().layout().labelForField(e).text(): e
           for e in w.properties.findChildren(QtWidgets.QLineEdit)}
    assert set(eds) == {"length", "diameter"}
    friction = w.properties.findChild(QtWidgets.QCheckBox)
    assert friction.isChecked()
    friction.setChecked(False)
    assert sc.system.line_spec("V-M.out", "INJ.in")["friction"] == "off"
    friction.setChecked(True)  # back to the setting
    assert "friction" not in sc.system.line_spec("V-M.out", "INJ.in")
    eds["length"].setText("3 m")
    eds["length"].editingFinished.emit()
    eds["diameter"].setText("-1 m")  # a bad size reads red and changes nothing
    eds["diameter"].editingFinished.emit()
    assert "diameter" not in sc.system.line_spec("V-M.out", "INJ.in")
    eds["diameter"].setText("12 mm")
    eds["diameter"].editingFinished.emit()
    assert sc.system.line_spec("INJ.in", "V-M.out") == {"length": "3 m", "diameter": "12 mm"}
    assert w.dirty
    sc.rename("V-M", "V-MAIN")  # the line keeps its size under the part's new name
    assert sc.system.line_spec("V-MAIN.out", "INJ.in") == {"length": "3 m", "diameter": "12 mm"}
    sc.clearSelection()
    wire.setSelected(True)
    eds = dict(zip(("length", "diameter"), w.properties.findChildren(QtWidgets.QLineEdit), strict=True))
    assert eds["diameter"].text() == "12 mm"
    eds["diameter"].setText("")  # blank goes back to the line_diameter setting
    eds["diameter"].editingFinished.emit()
    path = tmp_path / "sized.yaml"
    sc.system.save(path)
    assert System.load(path).line_spec("V-MAIN.out", "INJ.in") == {"length": "3 m"}
    w.dirty = False
    w.close()


@pytest.mark.gui
def test_make_a_tank_empty_in_one_click(app):
    w = MainWindow()
    w.show()
    w.load_example("ln2-wet-dress")
    sc = w.scene
    tank = next(c for c in sc.system.components if c.type == "tank")
    sc.clearSelection()
    sc.items_by_id[tank.id].setSelected(True)
    button = next(b for b in w.properties.findChildren(QtWidgets.QPushButton) if b.text() == "make it empty")
    button.click()
    assert tank.params["fill"] == 0.0 and "temperature" not in tank.params
    assert w.dirty
    w.dirty = False
    w.close()
