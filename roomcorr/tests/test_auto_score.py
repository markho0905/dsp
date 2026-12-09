"""自動最佳化 with the weighted overall score (added option, default off)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_analysis as A  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def an():
    import mimo_selftest as S
    return A.Analysis(S.build_session(FS, 3), {}, FS)


def test_defaults_off():
    s = A.slot_settings("std")
    assert s["auto_score"] is False
    assert A.score_weights(s) == dict(freq=30.0, decay=25.0, impulse=15.0, gd=15.0, coherence=15.0)


def test_score_mode_beats_original_pick(an):
    s0 = A.slot_settings("std")
    msgs = []
    cand_off, lines_off, ds_off = A.auto_settings(an, s0, 0.5)
    cand_on, lines_on, ds_on = A.auto_settings(an, dict(s0, auto_score=True), 0.5, msgs.append)
    assert not any("綜合評分" in x for x in lines_off)
    assert any(x.startswith("綜合評分（頻率響應 30%、低頻衰減 25%、Impulse 15%、Group Delay 15%、左右合成 15%）")
               for x in lines_on)
    assert msgs[-1] == "自動最佳化：試算 36/36…" and any("共試算 36 組" in x for x in lines_on)
    assert cand_on["phase_fmax"] in (0.0, 200.0, 400.0) and cand_on["decay"] in (True, False)
    # by the overall score the chosen design is at least as good as the original choice
    w = A.score_weights(s0)
    before = A._score_metrics(an, None, ds_off)
    s_on = A._score_total(A._score_parts(before, A._score_metrics(an, ds_on, ds_on)), w)
    s_off = A._score_total(A._score_parts(before, A._score_metrics(an, ds_off, ds_off)), w)
    assert s_on <= s_off + 1e-9


def test_weights_change_the_choice(an):
    s0 = dict(A.slot_settings("std"), auto_score=True)
    only_freq = dict(s0, auto_w_freq=100.0, auto_w_decay=0.0, auto_w_impulse=0.0, auto_w_gd=0.0, auto_w_coh=0.0)
    only_gd = dict(s0, auto_w_freq=0.0, auto_w_decay=0.0, auto_w_impulse=0.0, auto_w_gd=100.0, auto_w_coh=0.0)
    _, lf, dsf = A.auto_settings(an, only_freq, 0.0)
    _, lg, dsg = A.auto_settings(an, only_gd, 0.0)
    before = A._score_metrics(an, None, dsf)
    pf = A._score_parts(before, A._score_metrics(an, dsf, dsf))
    pg = A._score_parts(before, A._score_metrics(an, dsg, dsg))
    assert pf["freq"] <= pg["freq"] + 1e-9 and pg["gd"] <= pf["gd"] + 1e-9
    assert any("頻率響應 100%" in x for x in lf) and any("Group Delay 100%" in x for x in lg)


def test_all_zero_weights_fall_back_to_defaults(an):
    s0 = dict(A.slot_settings("std"), auto_score=True)
    zero = dict(s0, auto_w_freq=0.0, auto_w_decay=0.0, auto_w_impulse=0.0, auto_w_gd=0.0, auto_w_coh=0.0)
    assert A.score_weights(zero) == A.score_weights(s0)
    assert A.score_weights_zero(zero) and not A.score_weights_zero(s0)
    c0, l0, _ = A.auto_settings(an, zero, 0.0)
    cd, ld, _ = A.auto_settings(an, s0, 0.0)
    keys = [k for k in cd if not k.startswith("auto_w_")]
    assert {k: c0[k] for k in keys} == {k: cd[k] for k in keys}
    assert not any("綜合評分（）" in x for x in l0)
    assert any("五項比重都是 0" in x for x in l0) and not any("五項比重都是 0" in x for x in ld)
