"""Tests for the per-band pre-ringing guard, the filter-self pre-ringing check and the ICCC metric.

Run:  python roomcorr/tests/test_preringing_iccc.py     (about half a minute, no audio device needed)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr as R  # noqa: E402
import roomcorr_firopt as FO  # noqa: E402
import roomcorr_guard as G  # noqa: E402
import roomcorr_tf as T  # noqa: E402

FS = 48000
_ROOM = {}


def room(base=200, phase_fmax=1500.0):
    """Synthetic 5-position room (roomcorr.synth_ir) analysed like a real measurement."""
    key = (base, phase_fmax)
    if key not in _ROOM:
        p = R.build_parser().parse_args(["design", "--meas", "x", "--out", "y", "--taps", "16384"])
        p.phase_fmax = phase_fmax
        nfft = R.nfft_for(p.taps)
        irs = [R.synth_ir(FS, base + q) for q in range(1, 6)]
        f, Hs = R.analyse(irs, FS, nfft, p, None)
        _ROOM[key] = (p, f, R.prep(f, Hs, p), nfft)
    return _ROOM[key]


def design(**opts):
    p, f, d, nfft = room()
    for k in ("guard_pre", "guard_pre_bands", "guard_pre_self"):
        setattr(p, k, False)
    for k, v in opts.items():
        setattr(p, k, v)
    h, info = R.design_filter(f, d, FS, nfft, p, d["ref"])
    return h, info, f, d, nfft, p


def kept(info, f, d, nfft, p):
    """Share of the unlimited excess-phase correction (30-300 Hz) that survived the guard."""
    phi0 = R.excess_phase(f, d, FS, nfft, p)
    sel = (f > 30) & (f < 300)
    return float(np.sum(np.abs(info["phi"][sel])) / np.sum(np.abs(phi0[sel])))


# ---------------------------------------------------------------- band machinery
def test_band_weights_partition_of_unity():
    f = np.linspace(0, FS / 2, 4000)
    W = G.band_weights(f)
    assert W.shape == (len(G.PRE_BANDS), len(f))
    assert np.allclose(W.sum(axis=0), 1.0) and W.min() >= 0


def test_band_limiter_keeps_innocent_bands():
    """Band 2's own correction makes band 2 pre-ring; band 1's correction makes band 0 pre-ring.
    The single-scale guard must cut everything to 0.5; per band, bands 3 and 4 keep 100 %."""
    bands = (100.0, 200.0, 400.0, 800.0, 1600.0)

    def margins(s):
        return {100.0: s[1] - 0.6, 200.0: -1.0, 400.0: s[2] - 0.5, 800.0: -1.0, 1600.0: -1.0}
    h, s, m0, m1 = G.limit_preringing_bands(lambda v: v.copy(), margins, active=range(5), bands=bands)
    assert max(m0.values()) > 0 and max(m1.values()) <= 0
    assert s[2] <= 0.5 and s[1] <= 0.6
    assert s[3] == 1.0 and s[4] == 1.0 and s[0] == 1.0
    # single scale for comparison
    _, sc, _, _, _ = G.limit_preringing(lambda x: np.full(5, x),
                                        lambda v: (max(margins(v).values()), None), 0.0)
    assert sc == 0.5 and np.all(s >= sc)


def test_band_limiter_follows_nearest_active():
    """Inactive bands copy the nearest active band's scale, and their pre-ringing is charged to it."""
    bands = (100.0, 200.0, 400.0)

    def margins(s):
        return {100.0: -1.0, 200.0: -1.0, 400.0: s[2] - 0.45}     # band 400 has no correction of its own
    _, s, _, m1 = G.limit_preringing_bands(lambda v: v.copy(), margins, active=[0, 1], bands=bands)
    assert max(m1.values()) <= 0 and s[2] == s[1] and s[1] <= 0.45 and s[0] == 1.0


# ---------------------------------------------------------------- design_filter integration
def test_per_band_never_keeps_less_than_single_scale():
    for lim in (-40.0, -45.0):
        _, ig, f, d, nfft, p = design(guard_pre=True, guard_pre_db=lim)
        kg = kept(ig, f, d, nfft, p)
        _, ib, *_ = design(guard_pre=True, guard_pre_db=lim, guard_pre_bands=True)
        kb = kept(ib, f, d, nfft, p)
        assert kb >= kg - 1e-9, (lim, kg, kb)
        assert set(ib["guard"]["pre_scales"]) <= set(G.PRE_BANDS)
    assert kb > kg + 0.05            # at -45 dB the single scale halves everything; per band keeps clearly more


def test_floor_band_does_not_wipe_out_phase_correction():
    """The synthetic room pre-rings at 31.5 Hz even with a minimum-phase filter (about -34 dB).  A -40 dB limit
    must not remove the excess-phase correction because of a floor it cannot change."""
    _, info, f, d, nfft, p = design(guard_pre=True, guard_pre_db=-40.0)
    g = info["guard"]
    assert g["pre_floor"] > -40.0
    assert kept(info, f, d, nfft, p) > 0.5


def test_filter_self_check():
    """With only the filter-self check on, the filter's own masked pre-ringing ends at or below its limit
    (or at the minimum-phase floor + 1 dB)."""
    lim = -45.0
    h, info, f, d, nfft, p = design(guard_pre_self=True, guard_pre_self_db=lim)
    g = info["guard"]
    assert g["pre_kind"] == "self"
    assert g["pre_before"] > lim                       # the unlimited filter breaks this limit
    lag = int(p.delay_ms * 1e-3 * FS)
    after, _ = G.masked_preringing(h, lag, FS)
    assert after <= max(lim, g["pre_floor"] + 1.0) + 0.5
    assert g["pre_scale"] < 1.0


def test_both_checks_reported():
    _, info, *_ = design(guard_pre=True, guard_pre_db=-30.0, guard_pre_self=True, guard_pre_self_db=-20.0)
    g = info["guard"]
    assert g["pre_kind"] == "acoustic" and "pre_self_before" in g and "pre_self_after" in g


def test_guards_off_leave_filter_unchanged():
    h0, i0, *_ = design()
    h1, i1, *_ = design(guard_pre_self=False, guard_pre_bands=True)   # bands alone does nothing
    assert np.array_equal(h0, h1) and not i1["guard"].get("pre_scale")


# ---------------------------------------------------------------- ICCC
def test_iccc():
    a = R.synth_ir(FS, 101)
    same = T.iccc(a, a, FS)
    assert all(abs(v - 100) < 1e-6 for v in same.values())
    late_shift = T.iccc(a, np.r_[np.zeros(300), a], FS)     # arrival-time difference does not count
    assert all(abs(v - 100) < 1e-6 for v in late_shift.values())
    inv = T.iccc(a, -a, FS)
    assert inv["10"] < 50
    other = T.iccc(a, R.synth_ir(FS, 202), FS)              # same direct sound, different room
    assert other["10"] > other["80"] > other["late"]
    assert set(same) == {"10", "20", "80", "late"}


def test_iccc_rows_in_table():
    before = {"iccc_10": 70.0, "iccc_20": 60.0, "iccc_80": 40.0, "iccc_late": 5.0}
    after = {"iccc_10": 82.0, "iccc_20": 66.0, "iccc_80": 45.0, "iccc_late": 6.0}
    rows = FO.metrics_table(before, after)
    assert len(rows) == 4 and "ICCC 0–10 ms" in rows[0] and "82" in rows[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
