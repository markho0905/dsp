"""分頻段校正 (DRC 平面感改善): per-band correction strength for magnitude, phase and modal EQ.

Added default-off on 2026-12-10; on 2026-12-11 the owner asked that every filter design and the auto optimisation
work this way, so it defaults to on.  Switched off (band_strength False) every path must equal the original."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr as R  # noqa: E402
import roomcorr_analysis as A  # noqa: E402

FS = 48000
ON = dict(band_strength=True, bs_f1=200.0, bs_f2=500.0, bs_low=100.0, bs_mid=50.0, bs_high=0.0)
OFF = dict(band_strength=False)


@pytest.fixture(scope="module")
def an():
    import mimo_selftest as S
    return A.Analysis(S.build_session(FS, 3), {}, FS)


def design(an, **kw):
    return an.design(A.params_from_settings(dict(A.slot_settings("std"), **kw)))


def test_default_on_for_every_mode():
    for sid, _ in A.SLOTS:
        st = A.slot_settings(sid)
        assert st["band_strength"] is True and all(st[k] == v for k, v in ON.items())
    old = {"band_strength": False}                               # a mode saved before the change
    assert A.slot_settings("std", old)["band_strength"] is False
    p = A.params_from_settings({k: v for k, v in A.slot_settings("std").items() if k != "band_strength"})
    assert p.band_strength is True                               # a settings dict without the key: on


def test_enable_once():
    st = {sid: A.slot_settings(sid, {"band_strength": False}) for sid, _ in A.SLOTS}
    assert A.enable_band_strength_once(st, False) and all(v["band_strength"] for v in st.values())
    st["std"]["band_strength"] = False                           # the user switched it off afterwards
    assert not A.enable_band_strength_once(st, True) and st["std"]["band_strength"] is False


def test_curve_shape():
    p = A.params_from_settings(dict(A.slot_settings("std"), fmax=5000.0, **ON))
    f = np.array([20.0, 100.0, 200.0, 316.2, 500.0, 1581.0, 5000.0, 10000.0])
    s = R.band_strength_curve(f, p)
    assert np.allclose(s[:3], 1.0) and abs(s[4] - 0.5) < 1e-9 and np.allclose(s[6:], 0.0)
    assert np.all(np.diff(s) <= 1e-12)                          # never rises with frequency
    assert R.band_strength_curve(f, A.params_from_settings(dict(A.slot_settings("std"), **OFF))) is None


def test_full_strength_equals_off(an):
    off = design(an, **OFF)
    full = design(an, **dict(ON, bs_low=100.0, bs_mid=100.0, bs_high=100.0))
    for c in "LR":
        assert np.array_equal(off.h[c], full.h[c])
    mb, mf = design(an, modal=True, **OFF), design(an, modal=True, **dict(ON, bs_mid=100.0, bs_high=100.0))
    for c in "LR":
        assert np.array_equal(mb.h[c], mf.h[c])


def test_low_band_kept_high_band_reduced(an):
    off, on = design(an, **OFF), design(an, **ON)
    assert np.array_equal(on.h["L"], design(an).h["L"])          # the default is on
    f = an.f
    lo = (f >= 30) & (f <= 150)
    hi = (f >= 1500) & (f <= 4000)
    for c in "LR":
        c0, c1 = off.info[c]["corr"], on.info[c]["corr"]
        assert np.allclose(c0[lo], c1[lo])                      # 100% below 200 Hz: same correction
        assert np.max(np.abs(c1[hi])) <= 0.35 * np.max(np.abs(c0[hi])) + 1e-9
        assert np.max(np.abs(c0[hi])) > 0.3                     # there was something to reduce
        p0, p1 = off.info[c]["phi"], on.info[c]["phi"]
        ph = (f >= 260) & (f <= 380)
        assert np.max(np.abs(p1[ph])) < np.max(np.abs(p0[ph])) * 0.95   # phase correction follows the strength


def test_modal_depth_scaled(an):
    full = design(an, modal=True, **OFF)
    half = design(an, modal=True, **dict(ON, bs_low=50.0))
    if not full.modal_used:
        pytest.skip("synthetic room has no modal sections")
    for c, mu in full.modal_used.items():
        h = {round(f0, 3): (t60, tn) for f0, t60, tn in mu["modes"]}
        for f0, t60, tk in half.modal_used.get(c, {"modes": []})["modes"]:
            t60_, tn = h[round(f0, 3)]
            assert tn < tk < t60_ and abs(np.log(tk / t60_) - 0.5 * np.log(tn / t60_)) < 1e-6


def test_mimo_follows_strength(an):
    off = design(an, mimo=True, **OFF)
    if not off.mimo_used:
        pytest.skip("synthetic room has no MIMO pairs")
    full = design(an, mimo=True, **dict(ON, bs_mid=100.0, bs_high=100.0))
    for c in "LR":
        assert np.array_equal(off.h[c], full.h[c])
    for k in off.hx:
        assert np.array_equal(off.hx[k], full.hx[k])
    half = design(an, mimo=True, **dict(ON, bs_low=50.0, bs_mid=50.0))
    for k in off.hx:                                             # the support path is scaled down with the strength
        # (compared before the output scale: the headroom scale itself depends on the support path, |Ft| + |Fx|)
        assert np.sum((half.hx[k] / half.scale) ** 2) < np.sum((off.hx[k] / off.scale) ** 2)


def test_warm_preset_and_report(an):
    pts = A.target_points_from(dict(A.slot_settings("std"), preset="暖色下傾", points=None))
    assert pts == [(20, 4), (40, 3), (80, 2), (200, 1), (500, 0), (1000, 0), (5000, -2), (10000, -3), (20000, -4)]
    on = design(an, **ON)
    assert any(x.startswith("分頻段校正：") for x in an.design_text(on))
    assert not any(x.startswith("分頻段校正：") for x in an.design_text(design(an, **OFF)))


def test_fir_tool_model_targets(an):
    import roomcorr_firopt as FO
    off = design(an, **OFF)
    assert A.band_model_args(an, off) == {}
    on = design(an, **ON)
    kw = A.band_model_args(an, on)
    m = FO.Model(an, on.h, on.tgt_rel, FS, **kw)
    m0 = FO.Model(an, on.h, on.tgt_rel, FS)
    fg = m.fg
    hi = (fg >= 6000) & (fg <= 15000)
    lo = (fg >= 30) & (fg <= 150)
    for c in "LR":
        assert np.allclose(m.tgt_for(c)[lo], m0.tgt[lo], atol=1e-9)      # 100% band: the target curve itself
        # high band (0%): the intended response is the measurement, so the model is already "on target" there
        assert np.mean(np.abs(m.base[c][hi] - m.tgt_for(c)[hi])) < np.mean(np.abs(m0.base[c][hi] - m0.tgt[hi]))
    assert np.allclose(m.wband[lo], 1.0) and np.all(m.wband[hi] <= 1e-9)
    chain, _ = FO.optimise(m, [], FO.Options())
    for b in chain:                                               # no EQ in the band kept as the speaker sounds
        if b.get("type") == "peq":
            assert float(b["fc"]) < 5000.0


def test_auto_keeps_band_settings_and_scores_per_band(an):
    s = dict(A.slot_settings("std"), **ON)
    cand, lines, ds = A.auto_settings(an, s, 0.5)
    for k, v in ON.items():
        assert cand[k] == v
    assert getattr(ds.params, "band_strength", False)
    assert any(x.startswith("分頻段校正：每組候選") for x in lines)
    cand0, lines0, _ = A.auto_settings(an, dict(A.slot_settings("std"), **OFF), 0.5)
    assert not any(x.startswith("分頻段校正") for x in lines0)


def test_lr_level_difference_corrected_in_every_band():
    """The strength scales the shape of the correction, not the channel's broadband level: a speaker that is 2 dB
    louder must come out matched in the treble too (before the fix it stayed up to ~2 dB louder above 500 Hz)."""
    import mimo_selftest as S
    meas = S.build_session(FS, 3)
    loud = {c: dict(meas[c]) for c in "LR"}
    for q in loud["R"]:
        loud["R"][q] = np.asarray(loud["R"][q]) * 10 ** (2 / 20)
    a0, a1 = A.Analysis(meas, {}, FS), A.Analysis(loud, {}, FS)
    f = a0.f
    for preset in ("平坦", "暖色下傾"):
        d0, d1 = design(a0, preset=preset, **ON), design(a1, preset=preset, **ON)
        for lo, hi in ((300, 500), (1000, 2000), (3000, 4500)):
            sel = (f >= lo) & (f <= hi)
            rl0 = d0.per["R"]["after"][sel] - d0.per["L"]["after"][sel]
            rl1 = d1.per["R"]["after"][sel] - d1.per["L"]["after"][sel]
            assert abs(float(np.mean(rl1 - rl0))) < 0.1, (preset, lo, hi, float(np.mean(rl1 - rl0)))

