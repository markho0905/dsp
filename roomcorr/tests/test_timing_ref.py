"""Acoustic timing reference + clock-drift fix (roomcorr_measure.run_sweep_timed).

A fake playrec simulates a USB microphone on its own clock: every call has a different latency and the mic's sample
rate is off by 60 ppm.  With the timing reference the L, R and L+R measurements must share one time base (L+R equals
the complex sum of L and R) and have a clean direct sound; without it they must not (that is the failure seen in the
real measurements of 2026-11-08)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_measure as RM  # noqa: E402

FS = 48000


def _room_ir(delay_ms, seed):
    rng = np.random.default_rng(seed)
    n = int(0.6 * FS)
    h = np.zeros(n)
    d = int(delay_ms * 1e-3 * FS)
    h[d] = 1.0
    for k in range(6):                                  # a few early reflections
        h[d + int(rng.uniform(1.5, 12) * 1e-3 * FS)] += rng.uniform(-0.5, 0.5)
    t = np.arange(n) / FS
    tail = rng.standard_normal(n) * 0.03 * np.exp(-t / 0.06)
    tail[:d + int(0.002 * FS)] = 0
    return h + tail


H = {1: _room_ir(8.0, 1), 2: _room_ir(9.3, 2)}         # output channel -> room response at the mic


class FakeDevice:
    def __init__(self, ppm=60.0, seed=0):
        self.ppm, self.rng = ppm, np.random.default_rng(seed)

    def playrec(self, data, samplerate, input_mapping, output_mapping, device, blocking):
        acoustic = np.zeros(len(data) + len(H[1]) - 1)
        for j, ch in enumerate(output_mapping):
            acoustic += np.convolve(data[:, j].astype(float), H[ch])
        lat = self.rng.uniform(20, 90) * 1e-3 * FS + self.rng.uniform(0, 1)     # changes every call
        r = 1 + self.ppm * 1e-6                                                # mic clock vs DAC clock
        n = np.arange(len(data), dtype=float)
        rec = RM._warp(acoustic, n * r - lat)
        rec += self.rng.standard_normal(len(rec)) * 1e-5
        return rec[:, None].astype(np.float32)


def _measure(dev, timed, out_chs):
    if timed:
        return RM.run_sweep_timed(FS, 0, 1, 1, out_chs, 1, 3, -20, playrec=dev.playrec)[0]
    import types
    sys.modules["sounddevice"] = types.SimpleNamespace(playrec=dev.playrec)
    try:
        return RM.run_sweep(FS, 0, 1, 1, out_chs, 3, -20)[0]
    finally:
        sys.modules.pop("sounddevice", None)


def _session_irs(timed, seed):
    dev = FakeDevice(seed=seed)
    full = {k: _measure(dev, timed, chs) for k, chs in (("L", [1]), ("R", [2]), ("LR", [1, 2]))}
    pk = int(np.argmax(np.abs(full["L"][:len(full["L"]) // 2])))   # Session.save: first measurement sets the origin
    start = pk - int(0.010 * FS)
    return {k: RM.R.crop(v, start, FS) for k, v in full.items()}, full


def test_timed_measurements_share_a_time_base():
    irs, full = _session_irs(True, 3)
    assert RM.LAST_TIMING["ok"]
    drift = RM.LAST_TIMING["repeats"][0]["drift_ppm"]
    assert abs(abs(drift) - 60) < 2, drift      # sign depends on which clock is faster
    c = RM.lr_consistency(irs["L"], irs["R"], irs["LR"], FS)
    assert c > 0.98, c
    for k in ("L", "R"):           # L+R has two direct sounds: checked by lr_consistency instead
        assert RM.ir_quality(full[k], FS)["ok"]


def test_untimed_path_reproduces_the_problem():
    irs, _ = _session_irs(False, 3)
    assert RM.lr_consistency(irs["L"], irs["R"], irs["LR"], FS) < 0.9


def test_quality_flags_a_smeared_ir():
    rng = np.random.default_rng(5)
    t = np.arange(FS) / FS
    smeared = rng.standard_normal(FS) * np.exp(-t / 0.05)          # noise-like, no direct sound
    assert not RM.ir_quality(np.r_[np.zeros(4800), smeared], FS)["ok"]
    good = np.r_[np.zeros(4800), _room_ir(8.0, 9), np.zeros(FS)]
    assert RM.ir_quality(good, FS)["ok"]


def test_option_off_is_the_original_code_path():
    """Option off = run_sweep, which this change leaves byte-for-byte as it was on main."""
    import inspect
    import subprocess
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        old = subprocess.run(["git", "show", "origin/main:roomcorr/roomcorr_measure.py"], cwd=here,
                             capture_output=True, text=True, check=True).stdout
    except Exception:  # noqa: BLE001  (no git / no origin: nothing to compare against)
        return
    ns = {}
    start = old.index("def run_sweep(")
    end = old.index("\ndef ", start + 1)
    assert old[start:end].rstrip() == inspect.getsource(RM.run_sweep).rstrip()
