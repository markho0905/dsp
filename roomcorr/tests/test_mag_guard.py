"""Magnitude-fidelity guard (guard_mag): the excess-phase correction of a mixed-phase filter needs a pre-response.
When that pre-response is longer than the filter delay, its start is cut off and the filter's magnitude no longer
matches the designed correction (seen on a real room: 7.6 dB too much cut at 77 Hz with the 30 ms delay).
The guard scales the phase correction down, per band, until the magnitude is back within guard_mag_db.

Run:  python roomcorr/tests/test_mag_guard.py     (about half a minute, no audio device needed)
"""
import os
import sys

import numpy as np
from scipy.fft import rfft

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr as R  # noqa: E402
import roomcorr_guard as G  # noqa: E402
import roomcorr_phase as PH  # noqa: E402

FS = 48000
_ROOM = {}


def room(sharp=True):
    """Synthetic 5-position room.  sharp=True adds a high-Q all-pass at 80 Hz to every position: an excess phase
    whose correction needs roughly 100 ms of pre-response, far more than the 30 ms filter delay."""
    if sharp not in _ROOM:
        p = R.build_parser().parse_args(["design", "--meas", "x", "--out", "y", "--taps", "16384"])
        p.phase_fmax = 400.0
        nfft = R.nfft_for(p.taps)
        irs = [R.synth_ir(FS, 300 + q) for q in range(1, 6)]
        f, Hs = R.analyse(irs, FS, nfft, p, None)
        if sharp:
            Hs = Hs * PH.ap_response([dict(f=80.0, q=12.0, order=2)], f, FS)[None, :]
        _ROOM[sharp] = (p, f, R.prep(f, Hs, p), nfft)
    return _ROOM[sharp]


def design(sharp=True, **opts):
    p, f, d, nfft = room(sharp)
    for k in ("guard_pre", "guard_pre_bands", "guard_pre_self", "guard_mag"):
        setattr(p, k, False)
    p.guard_mag_db, p.phase_mode = 1.0, "mixed"
    for k, v in opts.items():
        setattr(p, k, v)
    h, info = R.design_filter(f, d, FS, nfft, p, d["ref"])
    return h, info, f, nfft, p


def mag_error(h, ref, f, nfft, lo=30.0, hi=2000.0):
    """Largest difference (dB) between two filters' magnitudes in lo..hi."""
    sel = (f >= lo) & (f <= hi)
    a = 20 * np.log10(np.abs(rfft(h, nfft))[sel] + 1e-12)
    b = 20 * np.log10(np.abs(rfft(ref, nfft))[sel] + 1e-12)
    return float(np.max(np.abs(a - b)))


def test_truncated_phase_correction_bends_the_magnitude():
    """The defect: without the guard the mixed-phase filter is several dB away from the minimum-phase filter
    (which realises the designed magnitude)."""
    h_min, *_ = design(phase_mode="min")
    h, info, f, nfft, _ = design()
    assert mag_error(h, h_min, f, nfft) > 3.0
    assert "mag_scale" not in info["guard"]


def test_guard_restores_the_magnitude():
    h_min, *_ = design(phase_mode="min")
    h, info, f, nfft, p = design(guard_mag=True, guard_mag_db=1.0)
    g = info["guard"]
    assert g["mag_before"] > 3.0 and g["mag_after"] <= 1.0 + 1e-6
    assert g["mag_scale"] < 1.0
    assert mag_error(h, h_min, f, nfft) <= 1.0 + 0.3          # the returned (tapered) filter, not only the internal check
    assert 30.0 < g["mag_hz"] < 200.0                          # the offender is reported near the 80 Hz section


def test_guard_keeps_phase_correction_where_it_fits():
    """Only the bands whose pre-response does not fit are scaled down; the rest keep their phase correction."""
    _, info, f, nfft, p = design(guard_mag=True, guard_mag_db=1.0)
    sc = info["guard"]["mag_scales"]
    assert min(sc.values()) < 1.0 and max(sc.values()) == 1.0
    assert np.any(np.abs(info["phi"]) > 1e-3)                  # not reduced to plain minimum phase


def test_guard_is_inactive_when_the_correction_fits():
    h0, i0, f, nfft, _ = design(sharp=False)
    h1, i1, *_ = design(sharp=False, guard_mag=True, guard_mag_db=20.0)
    assert np.array_equal(h0, h1)
    assert i1["guard"]["mag_scale"] == 1.0 and i1["guard"]["mag_before"] == i1["guard"]["mag_after"]


def test_off_by_default_and_ignored_for_minimum_phase():
    h0, i0, *_ = design()
    h1, i1, *_ = design(guard_mag=False)
    assert np.array_equal(h0, h1) and "mag_scale" not in i1["guard"]
    _, i2, *_ = design(phase_mode="min", guard_mag=True)
    assert "mag_scale" not in i2["guard"]


def test_works_together_with_the_preringing_guard():
    h_min, *_ = design(phase_mode="min")
    h, info, f, nfft, _ = design(guard_mag=True, guard_pre=True, guard_pre_bands=True)
    assert "pre_scale" in info["guard"] and "mag_scale" in info["guard"]
    assert mag_error(h, h_min, f, nfft) <= 1.0 + 0.3


def test_magnitude_error_helper():
    f = np.fft.rfftfreq(1 << 12, 1 / FS)
    a = np.zeros(1 << 12)
    a[0] = 1.0
    b = a * 10 ** (-2.0 / 20)
    worst, per = G.magnitude_error(a, b, f, 1 << 12, 20.0, 16000.0)
    assert abs(worst[0] - 2.0) < 1e-6 and all(abs(v - 2.0) < 1e-6 for v in per.values())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
