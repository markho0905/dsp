"""Phase tools from the all-pass notes: all-pass sections, robust sweep averaging, off-by-default design stage."""
import os
import sys

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_measure as M  # noqa: E402
import roomcorr_phase as PH  # noqa: E402

FS = 48000


def test_allpass_unit_magnitude_and_reverse_is_opposite_phase():
    f = np.geomspace(20, 20000, 400)
    for sec in (dict(f=271, q=6.5, order=2), dict(f=1100, order=1)):
        H = PH.ap_response([sec], f, FS)
        Hr = PH.ap_response([dict(sec, rev=True)], f, FS)
        assert np.allclose(np.abs(H), 1.0) and np.allclose(Hr, np.conj(H))
        assert np.allclose(np.abs(PH.ap_response([sec, dict(sec, rev=True)], f, FS) - 1.0), 0.0, atol=1e-9)


def test_match_lr_finds_injected_section():
    f = PH.GRID
    epL = np.zeros(len(f))
    epR = PH.ap_phase_deg([dict(f=271, q=6.5, order=2)], f, FS)
    r = PH.match_lr(f, epL, epR, FS, f_lo=60, f_hi=2000)
    secs = r["L"] + r["R"]
    assert secs and abs(np.log2(secs[0]["f"] / 271)) < 0.1
    assert r["after"] < 0.3 * r["before"]


def test_robust_average_subsample_and_outlier():
    rng = np.random.default_rng(0)
    n = 2 * FS
    x = np.zeros(n)
    x[4800] = 1.0
    x[4800:4800 + 2000] += 0.05 * rng.standard_normal(2000) * np.exp(-np.arange(2000) / 400)
    f = rfftfreq(n, 1 / FS)
    reps = [irfft(rfft(x) * np.exp(-2j * np.pi * f * d / FS), n) for d in (0.0, 0.37, -0.29, 0.11)]
    reps[2][9000:11000] += 0.05 * rng.standard_normal(2000)
    full, info = M.robust_average(reps, FS)
    assert info["rejected"] == [3]
    assert np.allclose(info["shift"], [0.0, -0.37, 0.29, -0.11], atol=0.03)


def test_phase_stage_off_by_default():
    class P:
        pass
    hs = {"L": np.ones(4), "R": np.ones(4)}
    out = PH.phase_stage(None, P(), hs, {}, 1024)
    assert out[0] is hs and out[2] is None
