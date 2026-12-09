"""Sounds of a running system: valve clicks, actuator air and vents.

- A solenoid valve clicks when its coil is energized or released.
- A pneumatic valve's pilot solenoid ticks, its actuator hisses softly while it fills
  and blasts its air out when it exhausts, and the valve knocks when it reaches a stop.
- Gas leaving through a vent (a boundary, or the open outlet of a relief valve or burst
  disk) roars and hisses, louder with more flow and brighter when the jet is choked;
  liquid gushes.

Nothing here runs unless sound is on. Then the work is split in two:

- ``SoundModel.probe`` runs on the runner thread after every chunk (5 ms) and copies a
  few numbers out of the solver's arrays: a few microseconds.
- ``SoundModel.render`` runs on the audio thread. It mixes a handful of precomputed noise
  loops, one per kind of hiss whatever the size of the system, and the one-shot clicks.
  It never filters anything per block, so it is cheap and holds Python's lock briefly.

The audio device is opened through sounddevice (PortAudio) only when sound is turned on
during a run; ``available`` says why it can't be, if it can't.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from ..components import get_type
from ..core import layout as L

SR = 44100  # audio sample rate
LOOP = 2 * SR  # length of each noise loop: long enough that a steady hiss does not audibly repeat
MAX_VOICES = 24  # one-shot sounds playing at once; the oldest go first
STALE = 0.15  # s without a probe (paused, stopped): the hiss fades out
NOT_VENTS = ("air_pump", "pneumatic_supply")  # their boundary nodes are an intake and the actuators' exhaust

# hiss bands: (low Hz, high Hz, level at full loudness)
BANDS = {
    "fill": (1500, 9000, 0.10),  # air into an actuator
    "exhaust": (2500, 14000, 0.22),  # an actuator dumping its air through the pilot
    "roar": (200, 1500, 0.25),  # gas vent, low part
    "hiss": (2500, 12000, 0.30),  # gas vent jet; brighter when choked
    "gush": (150, 1800, 0.35),  # liquid out of a vent
}
BAND_NAMES = tuple(BANDS)


# ---------------------------------------------------------------------- synthesis helpers
def _sos_band(lo: float, hi: float, order: int = 2):
    from scipy.signal import butter

    return butter(order, [lo, min(hi, 0.45 * SR)], btype="band", fs=SR, output="sos")


def _band_noise(n: int, lo: float, hi: float, rng, order: int = 2) -> np.ndarray:
    from scipy.signal import sosfilt

    return sosfilt(_sos_band(lo, hi, order), rng.standard_normal(n))


def _damped(freqs, decay: float, n: int, amps=None) -> np.ndarray:
    t = np.arange(n) / SR
    amps = amps or [1.0] * len(freqs)
    return sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / decay) for f, a in zip(freqs, amps, strict=True))


def _norm(x: np.ndarray, peak: float) -> np.ndarray:
    return x * (peak / (np.max(np.abs(x)) + 1e-12))


def _click(decay: float, partials, bounce: float, gain: float, rng) -> np.ndarray:
    """An armature hitting its stop: a near-impulse, bright noise, a short metal ring, then a smaller bounce."""
    from scipy.signal import butter, sosfilt

    n = int(0.03 * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    x[0], x[1] = 1.0, -0.7
    x += 0.5 * _band_noise(n, 3000, 16000, rng) * np.exp(-t / decay)
    x += 0.35 * _damped(partials, decay * 1.5, n, [1.0, 0.7, 0.5])
    b = int(bounce * SR)
    x[b:] += 0.35 * x[: n - b]
    x = sosfilt(butter(2, 1500, btype="high", fs=SR, output="sos"), x)  # no body below ~1.5 kHz: not woody
    return _norm(x, gain).astype(np.float32)


def make_samples(seed: int = 7) -> dict[str, np.ndarray]:
    """The one-shot sounds."""
    rng = np.random.default_rng(seed)
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    knock = (0.6 * _click(0.002, [2300, 4100, 6700], 0.004, 1.0, rng) + 0.5 * _damped([180], 0.007, n)
             + 0.3 * _band_noise(n, 400, 3000, rng) * np.exp(-t / 0.003))
    return {
        "solenoid_on": _click(0.0012, [3150, 5730, 8340], 0.0035, 0.7, rng),
        "solenoid_off": _click(0.0009, [3400, 6100, 8900], 0.0025, 0.5, rng),
        "pilot_on": _click(0.0008, [4100, 7300, 10200], 0.0025, 0.35, rng),
        "pilot_off": _click(0.0006, [4400, 7800, 10900], 0.002, 0.25, rng),
        "stop": _norm(knock, 0.55).astype(np.float32),
    }


def make_loops(seed: int = 11) -> np.ndarray:
    """One looped, band-limited noise per hiss band, normalized to unit RMS: shape (bands, LOOP)."""
    from scipy.signal import sosfilt

    rng = np.random.default_rng(seed)
    out = np.zeros((len(BANDS), LOOP), dtype=np.float32)
    for j, (lo, hi, _level) in enumerate(BANDS.values()):
        sos = _sos_band(lo, hi, 3)
        x = sosfilt(sos, rng.standard_normal(LOOP + SR // 2))[SR // 2:]  # drop the filter's start-up
        # crossfade the end into the start so the loop has no seam
        k = SR // 20
        w = np.linspace(0.0, 1.0, k)
        head = sosfilt(sos, rng.standard_normal(SR // 2 + k))[-k:]
        x[:k] = x[:k] * w + head * (1 - w)
        out[j] = x / (np.sqrt(np.mean(x ** 2)) + 1e-12)
    return out


def loudness(x, ref: float):
    """Flow to 0-1 on a log scale: ref is full, a thousandth of it is silent."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-15)
    return np.clip(np.log10(x / ref) / 3 + 1, 0.0, 1.0) ** 1.5


def _combine(g: np.ndarray) -> float:
    """Several sources in one band add by power, up to full."""
    return float(min(np.sqrt(np.sum(np.square(g))), 1.0)) if len(g) else 0.0


# ---------------------------------------------------------------------- the model
class SoundModel:
    """Turns a simulation's state into sound. ``probe`` on the runner thread, ``render`` on the audio thread."""

    FILL_REF = 2e-3  # kg/s into an actuator for full fill hiss
    EXHAUST_REF = 2e6  # Pa/s of actuator pressure leaving for a full exhaust blast
    VENT_REF = 0.05  # kg/s out of a vent for full roar

    def __init__(self, sim, volume: float = 0.5):
        self.sim = sim
        self.volume = float(volume)
        net = sim.net
        system = sim.system
        valves = [v for v in sim.automated_valves() if v in net.valves]
        self.valve_ids = valves
        self._vk = np.array([net.valves[v] for v in valves], dtype=np.int64)
        kinds, no = [], []
        for v in valves:
            c = system.component(v)
            ct = get_type(c.type)
            kinds.append(c.params.get("actuator", "solenoid" if c.type == "solenoid" else "pneumatic"))
            try:
                no.append(ct.param(c, "normally") == "open")
            except Exception:  # noqa: BLE001 - a valve type without the parameter is normally closed
                no.append(False)
        self._solenoid = np.array([k == "solenoid" for k in kinds], dtype=bool)
        self._no = np.array(no, dtype=bool)
        self._ak = np.array([net.actuators[v] for v in valves if v in net.actuators], dtype=np.int64)
        # vents: every flow element into a boundary node, except intakes and actuator exhausts
        vents = []
        for i in range(net.NI.shape[0]):
            if net.NI[i, L.N_KIND] != L.NODE_BOUNDARY:
                continue
            owner = net.node_owner[i] if i < len(net.node_owner) else ""
            owner = str(owner).split(".")[0] if owner else ""
            try:
                if owner and get_type(system.component(owner).type).type_name in NOT_VENTS:
                    continue
            except KeyError:
                pass
            for k in range(net.LI.shape[0]):
                if net.LI[k, L.L_CTRL] == L.CTRL_AIR:
                    continue
                if net.LI[k, L.L_B] == i:
                    vents.append((k, i, int(net.LI[k, L.L_A]), 1.0))
                elif net.LI[k, L.L_A] == i:
                    vents.append((k, i, int(net.LI[k, L.L_B]), -1.0))
        self._vl = np.array([v[0] for v in vents], dtype=np.int64)
        self._vb = np.array([v[1] for v in vents], dtype=np.int64)
        self._vu = np.array([v[2] for v in vents], dtype=np.int64)
        self._vs = np.array([v[3] for v in vents])
        self._vn = np.concatenate([self._vu, self._vb])  # upstream nodes, then the vents' own
        self.samples = make_samples()
        self.loops = make_loops()
        self.reset()

    # -------------------------------------------------------------- runner thread
    def reset(self) -> None:
        self._energized = None
        self._pos = None
        self._moving = None
        self._snaps = (None, None)
        self._probed = 0.0
        self._events: deque[str] = deque(maxlen=256)

    def probe(self, _frame=None) -> None:
        """Read the solver after a chunk: queue clicks and keep the raw flows for the audio thread.

        Kept to a few array copies (microseconds), since it runs between solver chunks; the
        loudness of each hiss is worked out on the audio thread, in ``_hiss_targets``.
        """
        sim = self.sim
        LV = sim.LV
        if len(self._vk):
            en = (LV[self._vk, L.V_CMD] > 0.5) != self._no  # a normally open valve is energized to close
            pos = LV[self._vk, L.V_POS]
            if self._energized is None:
                self._moving = np.zeros(len(pos), dtype=bool)
            else:
                if (en != self._energized).any():
                    for j in np.nonzero(en != self._energized)[0]:
                        head = "solenoid" if self._solenoid[j] else "pilot"
                        self._events.append(f"{head}_{'on' if en[j] else 'off'}")
                moving = pos != self._pos
                if self._moving.any():
                    stopped = self._moving & ~moving & ((pos < 0.02) | (pos > 0.98)) & ~self._solenoid
                    for _ in range(int(np.count_nonzero(stopped))):
                        self._events.append("stop")
                self._moving = moving
            self._energized, self._pos = en, pos
        snap = (sim.t, LV[self._ak] if len(self._ak) else None, sim.lout[self._vl, L.LO_MDOT],
                sim.nout[self._vn] if len(self._vl) else None)
        self._snaps = (self._snaps[1], snap)  # replaced whole: the audio thread reads a consistent pair
        self._probed = time.perf_counter()

    def _hiss_targets(self) -> np.ndarray:
        """How loud each hiss band should be (0-1), from the last two probes."""
        prev, snap = self._snaps
        tg = np.zeros(len(BANDS))
        if snap is None or time.perf_counter() - self._probed > STALE:
            return tg  # paused or stopped: fade out
        t, act, mdot, nodes = snap
        if act is not None:
            pact = act[:, L.V_PACT]
            fill = np.maximum(act[:, L.V_Q], 0.0)
            tg[0] = _combine(loudness(fill, self.FILL_REF) * (fill > 1e-9))
            if prev is not None and t > prev[0]:
                rate = np.maximum(prev[1][:, L.V_PACT] - pact, 0.0) / (t - prev[0])
                tg[1] = _combine(loudness(rate, self.EXHAUST_REF) * (rate > 1.0))
        if nodes is not None:
            nv = len(mdot)
            p_up, p_b, x_up = nodes[:nv, L.O_P], nodes[nv:, L.O_P], nodes[:nv, L.O_X]
            m = np.maximum(mdot * self._vs, 0.0)
            g = loudness(m, self.VENT_REF) * (m > 1e-7)
            choke = np.clip(p_up / np.maximum(p_b, 1.0) - 1.0, 0.0, 1.0)  # past a ratio of ~1.9 the jet is choked
            gas = x_up > 0.5
            tg[2] = _combine(g[gas])
            tg[3] = _combine((g * (0.4 + 0.6 * choke))[gas])
            tg[4] = _combine(g[~gas])
        return tg

    # -------------------------------------------------------------- audio thread
    def start_audio(self) -> None:
        self._gain = np.zeros(len(BANDS))
        self._levels = np.array([b[2] for b in BANDS.values()])
        self._loop_pos = 0
        self._voices: list[list] = []  # [sample, position]

    def render(self, n: int) -> np.ndarray:
        """The next ``n`` samples, mono float32."""
        out = np.zeros(n, dtype=np.float32)
        target = self._hiss_targets()
        p0 = self._loop_pos
        idx = None
        ramp = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        for j in range(len(BANDS)):
            g0, g1 = self._gain[j], target[j]
            if g0 < 1e-4 and g1 < 1e-4:
                self._gain[j] = 0.0
                continue
            if p0 + n <= LOOP:
                seg = self.loops[j, p0:p0 + n]
            else:
                if idx is None:
                    idx = np.arange(p0, p0 + n) % LOOP
                seg = self.loops[j, idx]
            out += seg * ((g0 + (g1 - g0) * ramp) * self._levels[j])
            self._gain[j] = g1
        self._loop_pos = (p0 + n) % LOOP
        while self._events:
            try:
                name = self._events.popleft()
            except IndexError:
                break
            self._voices.append([self.samples[name], 0])
        del self._voices[:-MAX_VOICES]
        keep = []
        for v in self._voices:
            s, p = v
            k = min(n, len(s) - p)
            out[:k] += s[p:p + k]
            v[1] = p + k
            if v[1] < len(s):
                keep.append(v)
        self._voices = keep
        out *= self.volume
        np.clip(out, -1.0, 1.0, out=out)
        return out


# ---------------------------------------------------------------------- the audio device
def available() -> tuple[bool, str]:
    """Whether sound can play here, and why not if it can't."""
    try:
        import sounddevice as sd
    except ImportError:
        return False, "sound needs the sounddevice package (pip install sounddevice)"
    except OSError as e:  # no PortAudio library on this machine
        return False, f"no audio library: {e}"
    try:
        sd.query_devices(kind="output")
    except Exception as e:  # noqa: BLE001
        return False, f"no audio output device: {e}"
    return True, ""


class SoundPlayer:
    """Plays a SoundModel on the default output device while a run is going."""

    def __init__(self, model: SoundModel, runner):
        self.model = model
        self.runner = runner
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        m = self.model
        m.start_audio()

        def callback(outdata, frames, _time, _status):
            outdata[:, 0] = m.render(frames)

        # a roomy buffer: the solver thread holds Python's lock in bursts, so the device must not run dry
        self._stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", blocksize=512,
                                       latency=0.06, callback=callback)
        self._stream.start()
        self.runner.add_listener(m.probe)

    def stop(self) -> None:
        self.runner.remove_listener(self.model.probe)
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:  # noqa: BLE001 - the device may already be gone
                pass
