"""左右聲道分別設定延遲 (split_delay, default off): each channel is designed with its own mixed-phase delay and the
shorter one is padded at the start - its own filter and the MIMO support path it feeds - so both channels end up with
the same total latency (the longer delay).  Off = the original design."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_analysis as A  # noqa: E402
import roomcorr_engine as E  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def an():
    import mimo_selftest as S
    return A.Analysis(S.build_session(FS, 3), {}, FS)


def design(an, **kw):
    return an.design(A.params_from_settings(dict(A.slot_settings("std"), **kw)))


def peak_ms(h):
    return int(np.argmax(np.abs(h))) / FS * 1000


def test_default_off():
    assert A.BASE_SETTINGS["split_delay"] is False
    assert not hasattr(A.params_from_settings(A.slot_settings("std")), "delay_by_ch")


def test_off_is_unchanged(an):
    a = design(an)
    b = design(an, split_delay=False, delay_ms_L=60.0, delay_ms_R=30.0)
    for c in "LR":
        assert np.array_equal(a.h[c], b.h[c])


def test_equal_delays_match_plain_design(an):
    a = design(an, delay_ms=40.0)
    b = design(an, split_delay=True, delay_ms_L=40.0, delay_ms_R=40.0)
    for c in "LR":
        assert np.allclose(a.h[c], b.h[c], atol=1e-12)


@pytest.mark.parametrize("mimo", [False, True])
def test_both_channels_same_total_latency(an, mimo):
    ds = design(an, split_delay=True, delay_ms_L=60.0, delay_ms_R=30.0, mimo=mimo, align=False)
    assert ds.params.delay_ms == 60.0 and ds.delay_pad == {"L": 0, "R": int(0.030 * FS)}
    for c in "LR":
        assert abs(peak_ms(ds.h[c]) - 60.0) < 3.0, (c, peak_ms(ds.h[c]))
    # the right channel is the 30 ms design shifted by 30 ms: same magnitude as a plain 30 ms design
    r30 = design(an, delay_ms=30.0, mimo=mimo, align=False)
    l60 = design(an, delay_ms=60.0, mimo=mimo, align=False)
    n = len(ds.h["R"])
    pad = int(0.030 * FS)
    assert np.allclose(ds.h["R"][pad:] / ds.scale, r30.h["R"][:n - pad] / r30.scale, atol=1e-9)
    assert np.allclose(ds.h["L"] / ds.scale, l60.h["L"] / l60.scale, atol=1e-9)
    if mimo and ds.hx:
        assert np.allclose(ds.hx["RL"][pad:] / ds.scale, r30.hx["RL"][:n - pad] / r30.scale, atol=1e-9)
        assert np.allclose(ds.hx["LR"] / ds.scale, l60.hx["LR"] / l60.scale, atol=1e-9)
    # the playback engine's bypass alignment sees one latency for both channels
    outs = [dict(name="L", channel=0, paths=[(0, ds.h["L"], 1.0)]), dict(name="R", channel=1, paths=[(1, ds.h["R"], 1.0)])]
    assert abs(E.filter_latency(outs) / FS * 1000 - 60.0) < 3.0


def test_report_mentions_it(an):
    ds = design(an, split_delay=True, delay_ms_L=60.0, delay_ms_R=30.0)
    assert any("左右分別延遲" in line and "右聲道前面補 30 ms" in line for line in an.design_text(ds))
