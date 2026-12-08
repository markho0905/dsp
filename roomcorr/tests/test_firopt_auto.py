"""One-click optimiser additions: crossfade mixed phase, overall score, automatic boundary search.
All three are options that default off; with them off the optimiser and the FIR renderer must be unchanged."""
import os
import sys

import numpy as np
import pytest
from scipy.fft import rfftfreq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_dsp as D  # noqa: E402
import roomcorr_firopt as FO  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def model():
    import mimo_selftest as S
    import roomcorr_analysis as A
    meas = S.build_session(FS, 3)
    an = A.Analysis(meas, {}, FS)
    ds = an.design(A.params_from_settings(A.slot_settings("std")))
    return FO.Model(an, ds.h, ds.tgt_rel, FS)


def _peq(fc, g=-6.0, q=1.0, **kw):
    return dict(type="peq", shape="peaking", fc=fc, q=q, gain=g, **kw)


def test_xfade_weight_is_complementary_and_smooth():
    f = np.geomspace(20, 20000, 2000)
    w = D.xfade_weight(f, 400, 1.0)
    assert w[0] == 1.0 and w[-1] == 0.0 and np.all(np.diff(w) <= 1e-12)
    assert abs(D.xfade_weight([400.0], 400, 1.0)[0] - 0.5) < 1e-12
    assert D.xfade_weight([400 / 2 ** 0.5], 400, 1.0)[0] == 1.0 and D.xfade_weight([400 * 2 ** 0.5], 400, 1.0)[0] == 0.0


def test_mixed_block_magnitude_exact_and_phase_split():
    n = 1 << 16
    f = rfftfreq(n, 1 / FS)
    i_lo, i_hi = np.argmin(abs(f - 40)), np.argmin(abs(f - 8000))
    for fc in (60, 390, 410, 4000):
        nat = D.block_response(_peq(fc, phase="natural"), f, FS, n)
        mix = D.block_response(_peq(fc, phase="mixed", fb=400, xw=1.0), f, FS, n)
        assert np.max(np.abs(20 * np.log10(np.abs(mix) / np.abs(nat)))) < 1e-9
        fg = np.geomspace(20, 20000, 300)                      # log grid (the optimiser's model) too
        mg = D.block_response(_peq(fc, phase="mixed", fb=400), fg, FS, 0)
        ng = D.block_response(_peq(fc, phase="natural"), fg, FS, 0)
        assert np.max(np.abs(20 * np.log10(np.abs(mg) / np.abs(ng)))) < 1e-9
    # a high-frequency PEQ becomes (almost) zero phase, a low one keeps most of its natural phase
    hi = D.block_response(_peq(4000, phase="mixed", fb=400), f, FS, n)
    assert abs(np.angle(hi[i_hi])) < np.radians(0.5)
    lo_n = D.block_response(_peq(60, phase="natural"), f, FS, n)
    lo_m = D.block_response(_peq(60, phase="mixed", fb=400), f, FS, n)
    assert abs(np.angle(lo_m[i_lo]) - np.angle(lo_n[i_lo])) < np.radians(1.0)
    # no hard switch: 390 Hz and 410 Hz now behave alike
    a = D.block_response(_peq(390, phase="mixed", fb=400), f, FS, n)
    b = D.block_response(_peq(410, phase="mixed", fb=400), f, FS, n)
    assert abs(np.angle(a[i_hi]) - np.angle(b[i_hi])) < np.radians(0.5)


def test_mixed_chain_renders_with_latency():
    h, lat = D.chain_fir([_peq(100, phase="mixed", fb=400), _peq(3000, phase="mixed", fb=400)], FS, 16384)
    assert lat == 8192 and np.all(np.isfinite(h)) and len(h) == 16384


def test_score_parts_and_weights():
    m = dict(rms_lo_L=6, rms_mid_L=1, rms_hi_L=1, rms_lo_R=6, rms_mid_R=1, rms_hi_R=1, decay_med=250, decay_max=300,
             pre_ring=0.05, d50=40, gd_L=60, gd_R=50, coh=90)
    p = FO.score_parts(m, m)
    assert set(p) == set(FO.DEFAULT_WEIGHTS) and all(abs(v - 1) < 1e-12 for v in p.values())
    assert abs(FO.total_score(p) - 1) < 1e-12
    better = dict(m, rms_lo_L=3, rms_lo_R=3, decay_max=200)
    pb = FO.score_parts(m, better)
    assert pb["freq"] < 1 and pb["decay"] < 1 and FO.total_score(pb) < 1
    # no centre measurement: time / phase parts missing, weights renormalised over what exists
    nocenter = {k: v for k, v in m.items() if k.startswith("rms")}
    pn = FO.score_parts(nocenter, dict(nocenter, rms_lo_L=3))
    assert set(pn) == {"freq"} and abs(FO.total_score(pn) - pn["freq"]) < 1e-12
    # tiny residuals (already negligible) cannot swing a part
    assert abs(FO.score_parts(dict(m, pre_ring=0.001), dict(m, pre_ring=0.003))["impulse"] - 1) < 0.02


def test_defaults_unchanged(model):
    o = FO.Options()
    assert not o.auto_boundary and not o.xfade and o.weights == FO.DEFAULT_WEIGHTS
    ch, _ = FO.optimise(model, [], FO.Options(align=False))
    assert {b.get("phase") for b in ch if b["type"] == "peq"} <= {"natural", "linear"}
    assert all("fb" not in b for b in ch)


def test_xfade_option_marks_peqs(model):
    ch, _ = FO.optimise(model, [], FO.Options(align=False, xfade=True, xfade_oct=0.5, f_iir=315))
    peqs = [b for b in ch if b["type"] == "peq"]
    assert peqs and all(b["phase"] == "mixed" and b["fb"] == 315 and b["xw"] == 0.5 for b in peqs)
    assert "pre_ring" in model.metrics(ch, 8192)


def test_auto_boundary(model):
    o = FO.Options(auto_boundary=True, boundary_candidates=[250, 400, 630])
    msgs = []
    ch, notes, rank = FO.optimise_auto(model, [], o, msgs.append, taps=8192, top=2)
    assert {r["boundary"] for r in rank} == {250.0, 400.0, 630.0}
    assert rank[0]["chain"] is ch and rank[0]["boundary"] in (250.0, 400.0, 630.0)
    assert rank[0]["score"] <= rank[1]["score"]                 # the two fully evaluated ones are sorted
    assert all(set(r["parts"]) == set(FO.DEFAULT_WEIGHTS) for r in rank[:2])
    assert any(n.startswith("自動分界") for n in notes) and any("第 1 名" in n for n in notes)
    assert any("完整評估" in s for s in msgs)
