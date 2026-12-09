"""自動最佳化 follows the user's target curve (never resets it); 「確定」 only locks it in the UI / report."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_analysis as A  # noqa: E402

FS = 48000
SLIDER = dict(preset="自訂", points=None, bass=6.0, knee=150.0, tilt=-1.0)
TARGETS = (SLIDER, dict(preset="自訂", points=[[20, 6], [100, 6], [250, 0], [20000, -3]]),
           dict(preset="低頻增強", points=None), dict(preset="平坦", points=None))


@pytest.fixture(scope="module")
def an():
    import mimo_selftest as S
    return A.Analysis(S.build_session(FS, 3), {}, FS)


def test_auto_keeps_and_follows_target(an):
    for extra in TARGETS:
        s = dict(A.slot_settings("std"), **extra)
        cand, lines, ds = A.auto_settings(an, s, 0.5)
        assert A.target_points_from(cand) == A.target_points_from(s), extra
        for k in ("preset", "points", "bass", "knee", "tilt"):
            assert cand[k] == s[k], (extra, k)
        assert any(x.startswith("目標曲線：沿用") for x in lines)
        d2 = an.design(A.params_from_settings(cand))          # the chosen filter is designed for this target
        for c in "LR":
            assert np.array_equal(ds.h[c], d2.h[c])


def test_raised_target_gives_more_bass(an):
    flat = A.auto_settings(an, dict(A.slot_settings("std"), preset="平坦", points=None), 0.5)[2]
    up = A.auto_settings(an, dict(A.slot_settings("std"), **SLIDER), 0.5)[2]
    f = np.linspace(0, FS / 2, len(up.info["L"]["corr"]))
    sel = (f > 30) & (f < 80)
    for c in "LR":
        assert np.mean(up.info[c]["tgt"][sel]) > np.mean(flat.info[c]["tgt"][sel]) + 3
        assert np.mean(up.info[c]["corr"][sel]) > np.mean(flat.info[c]["corr"][sel]) + 1


def test_lock_changes_only_the_report(an):
    s = dict(A.slot_settings("std"), **SLIDER)
    c0, l0, d0 = A.auto_settings(an, s, 0.5)
    c1, l1, d1 = A.auto_settings(an, dict(s, target_locked=True), 0.5)
    assert {k: v for k, v in c1.items() if k != "target_locked"} == c0
    assert any("已確定" in x for x in l1) and not any("已確定" in x for x in l0)
    for c in "LR":
        assert np.array_equal(d0.h[c], d1.h[c])


def test_auto_keeps_correction_range(an):
    for fmin, fmax in ((20.0, 5000.0), (35.0, 12000.0), (25.0, 20000.0)):
        s = dict(A.slot_settings("std"), fmin=fmin, fmax=fmax)
        cand, lines, ds = A.auto_settings(an, s, 0.5)
        assert cand["fmin"] == fmin and cand["fmax"] == fmax
        assert any(x.startswith(f"校正範圍：沿用你的設定 {fmin:.0f} Hz") and "量測資料建議" in x for x in lines)
        d2 = an.design(A.params_from_settings(cand))           # candidates were computed with this range
        for c in "LR":
            assert np.array_equal(ds.h[c], d2.h[c])
