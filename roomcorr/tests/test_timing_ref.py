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
    def body(src):                      # the function up to its first non-indented line
        lines = src[src.index("def run_sweep("):].splitlines()
        out = [lines[0]]
        for ln in lines[1:]:
            if ln and not ln[0].isspace():
                break
            out.append(ln)
        return "\n".join(out).rstrip()
    assert body(old) == body(inspect.getsource(RM))


def test_strong_reflection_does_not_break_the_clock_estimate():
    """A reflection as strong as the direct sound at 5-20 kHz: the largest-peak choice used to differ between marker A
    and B (278 ppm error, 17-sample jitter).  The clock ratio now comes from marker A vs B themselves."""
    saved = H[1]
    try:
        h = _room_ir(8.0, 1)
        h[int(8e-3 * FS) + int(1.5e-3 * FS)] += 1.0
        H[1] = h
        peaks = []
        for seed in range(4):
            full = RM.run_sweep_timed(FS, 0, 1, 1, [1], 1, 3, -20, playrec=FakeDevice(seed=seed).playrec)[0]
            info = RM.LAST_TIMING["repeats"][0]
            assert info["ok"] and abs(abs(info["drift_ppm"]) - 60) < 1, info
            peaks.append(int(np.argmax(np.abs(full[:len(full) // 2]))))
        assert max(peaks) - min(peaks) <= 1, peaks
    finally:
        H[1] = saved


class _FakeStreams:
    """sounddevice stand-in with InputStream / OutputStream: entering the OutputStream renders the whole buffer
    through the fake room and feeds it to the input callback (input started `pre` s earlier + a device latency)."""

    def __init__(self, fail_input=False, ppm=60.0, seed=0):
        self.fail_input, self.dev = fail_input, FakeDevice(ppm=ppm, seed=seed)
        self.icb = None
        outer = self

        class InputStream:
            def __init__(self, callback=None, channels=1, **k):
                if outer.fail_input:
                    raise RuntimeError("no such device")
                outer.icb, outer.in_ch = callback, channels

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class OutputStream:
            def __init__(self, callback=None, channels=2, **k):
                self.cb, self.ch = callback, channels

            def __enter__(self):
                blocks, n = [], 0
                while True:
                    buf = np.zeros((512, self.ch), np.float32)
                    self.cb(buf, 512, None, None)
                    blocks.append(buf)
                    n += 512
                    if not buf.any() and n > 48000 * 30:
                        break
                    if n > 48000 * 60:
                        break
                played = np.concatenate(blocks)
                rec = outer.dev.playrec(played, samplerate=FS, input_mapping=[1],
                                        output_mapping=list(range(1, self.ch + 1)), device=(0, 1), blocking=True)[:, 0]
                rec = np.r_[np.zeros(int(0.3 * FS) + 777), rec]           # input started earlier
                for i in range(0, len(rec), 512):
                    blk = np.zeros((512, outer.in_ch), np.float32)
                    seg = rec[i:i + 512]
                    blk[:len(seg), 0] = seg
                    outer.icb(blk, 512, None, None)
                return self

            def __exit__(self, *a):
                return False

        self.InputStream, self.OutputStream = InputStream, OutputStream
        self.playrec = self.dev.playrec
        self.get_status = lambda: __import__("types").SimpleNamespace(
            input_overflow=False, input_underflow=False, output_underflow=False, output_overflow=False)


def _with_sd(fake, fn):
    sys.modules["sounddevice"] = fake
    try:
        return fn()
    finally:
        sys.modules.pop("sounddevice", None)


def test_split_streams_share_a_time_base():
    fake = _FakeStreams(seed=11)
    full = {k: _with_sd(fake, lambda c=chs: RM.run_sweep_timed(FS, 0, 1, 1, c, 1, 3, -20, split=True)[0])
            for k, chs in (("L", [1]), ("R", [2]), ("LR", [1, 2]))}
    assert RM.LAST_TIMING["split"] is True and RM.LAST_TIMING["ok"]
    pk = int(np.argmax(np.abs(full["L"][:len(full["L"]) // 2]))) - int(0.010 * FS)
    irs = {k: RM.R.crop(v, pk, FS) for k, v in full.items()}
    assert RM.lr_consistency(irs["L"], irs["R"], irs["LR"], FS) > 0.98


def test_split_falls_back_to_duplex():
    fake = _FakeStreams(fail_input=True, seed=12)
    _with_sd(fake, lambda: RM.run_sweep_timed(FS, 0, 1, 1, [1], 1, 3, -20, split=True))
    assert str(RM.LAST_TIMING["split"]).startswith("failed") and RM.LAST_TIMING["ok"]


def test_band_spread_flags_dropouts():
    """Samples lost part-way through the sweep shift every octave band above that point."""
    class Dropping(FakeDevice):
        def playrec(self, data, **k):
            rec = super().playrec(data, **k)[:, 0]
            cut = int(0.3 * FS) + int(0.2 * FS) + int(0.7 * FS) + int(0.80 * 3 * FS)   # 80 % into the 3 s sweep
            rec = np.r_[rec[:cut], rec[cut + 240:], np.zeros(240, np.float32)]        # 5 ms lost
            return rec[:, None]
    good = RM.run_sweep_timed(FS, 0, 1, 1, [1], 1, 3, -20, playrec=FakeDevice(seed=21).playrec)[0]
    bad = RM.run_sweep_timed(FS, 0, 1, 1, [1], 1, 3, -20, playrec=Dropping(seed=21).playrec)[0]
    assert RM.band_arrival_spread(good, FS) <= 0.5
    assert RM.band_arrival_spread(bad, FS) > 0.5
    assert not RM.ir_quality(bad, FS)["ok"]


def test_repeats_with_dropouts_are_dropped():
    class Sometimes(FakeDevice):
        n = 0

        def playrec(self, data, **k):
            rec = super().playrec(data, **k)[:, 0]
            Sometimes.n += 1
            if Sometimes.n == 2:                  # the second of three repeats loses 5 ms
                cut = int(0.3 * FS) + int(0.2 * FS) + int(0.7 * FS) + int(0.8 * 3 * FS)
                rec = np.r_[rec[:cut], rec[cut + 240:], np.zeros(240, np.float32)]
            return rec[:, None]
    full = RM.run_sweep_timed(FS, 0, 1, 1, [1], 1, 3, -20, repeats=3, playrec=Sometimes(seed=31).playrec)[0]
    assert RM.LAST_TIMING.get("dropped") == [2]
    assert RM.ir_quality(full, FS)["ok"]
