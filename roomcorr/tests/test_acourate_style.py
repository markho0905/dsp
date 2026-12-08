"""Tests for the Acourate-inspired magnitude options: peak-following envelope and target under the curve.

Run:  python roomcorr/tests/test_acourate_style.py     (about half a minute, no audio device needed)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr as R  # noqa: E402
import roomcorr_analysis as A  # noqa: E402
import mimo_selftest as S  # noqa: E402

FS = 48000


def test_envelope_rides_peaks_and_bridges_dips():
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    lf = np.log2(np.maximum(f, 1e-3))
    M = 3.0 * np.sin(2 * np.pi * lf * 2.0)                       # broad ripple, 0.5 octave period
    dip = np.abs(lf - np.log2(1000.0)) < 1 / 48                   # a narrow 12 dB notch at 1 kHz
    M = np.where(dip, M - 12.0, M)
    E = R.peak_envelope_db(f, M, 1 / 6)
    band = f >= 20
    assert np.all(E[band] >= M[band] - 1e-9), "envelope must never be under the curve"
    k = int(np.argmin(np.abs(f - 1000.0)))
    assert E[k] - M[k] > 8.0, "a notch narrower than the width must be bridged"
    peaks = band & (np.abs(np.sin(2 * np.pi * lf * 2.0) - 1) < 1e-3)
    assert np.max(np.abs(E[peaks] - M[peaks])) < 1.0, "broad peaks must be followed closely"


def test_target_under_shift_leaves_the_requested_share_under():
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    rng = np.random.default_rng(3)
    M = np.interp(np.log2(np.maximum(f, 1)), np.linspace(0, 15, 200), rng.normal(0, 3, 200))
    tgt = np.zeros_like(f)
    for share in (0.1, 0.2, 0.3):
        s = R.target_under_shift(f, [M], tgt, 25.0, 5000.0, share)
        lg = np.geomspace(25, 5000, 2000)
        under = np.mean(np.interp(lg, f, M) < np.interp(lg, f, tgt) - s)
        assert abs(under - share) < 0.03, (share, under)


def test_design_target_under_is_cut_only_and_saves_headroom():
    an = A.Analysis(S.build_session(FS, 3), {}, FS)
    base = A.slot_settings("std")
    ds0 = an.design(A.params_from_settings(base))
    ds1 = an.design(A.params_from_settings(dict(base, target_under=True)))
    f = an.f
    band = (f >= 25) & (f <= 5000)
    for c in "LR":
        assert ds1.info[c]["corr"][band].max() <= 0.05, "target-under must not boost"
    assert ds1.scale > ds0.scale, "a cut-only filter needs less output attenuation"
    assert any(line.startswith("目標放在量測下方") for line in an.design_text(ds1))


def test_defaults_unchanged():
    an = A.Analysis(S.build_session(FS, 3), {}, FS)
    base = A.slot_settings("std")
    ds0 = an.design(A.params_from_settings(base))
    ds1 = an.design(A.params_from_settings(dict(base, env_smooth=False, target_under=False)))
    assert all(np.array_equal(ds0.h[c], ds1.h[c]) for c in "LR")
    assert ds0.under is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
