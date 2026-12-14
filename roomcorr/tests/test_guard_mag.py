"""guard_mag (相位修正不扭曲幅度): a mixed-phase filter whose excess-phase correction does not fit in the filter delay
is cut off at the start, which bends its magnitude away from the design (on the owner's 2026-12-14 REW data: a 13 dB
hole at 65 Hz).  guard_mag scales the phase correction down per band until the magnitude is back within
guard_mag_db of the minimum-phase version of the same filter.  On by default (owner request, 2026-12-14);
guard_mag=False is the original code path."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_analysis as A  # noqa: E402
import roomcorr_guard as G  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def an():
    import mimo_selftest as S
    return A.Analysis(S.build_session(FS, 3), {}, FS)


def design(an, **kw):
    return an.design(A.params_from_settings(dict(A.slot_settings("std"), **kw)))


def test_default_on():
    assert A.BASE_SETTINGS["guard_mag"] is True
    old = {k: v for k, v in A.slot_settings("std").items() if not k.startswith("guard_mag")}
    assert A.params_from_settings(old).guard_mag is True                    # settings saved before: on
    for sid, _ in A.SLOTS:
        assert A.slot_settings(sid)["guard_mag"] is True
    assert A.slot_settings("std", {"guard_mag": False})["guard_mag"] is False


def test_magnitude_stays_on_the_design(an):
    mp = design(an, phase="min")
    on, off = design(an, guard_mag=True), design(an, guard_mag=False)
    nfft = 1 << 17
    for c in "LR":
        e_on = G.magnitude_error(on.h[c], mp.h[c], an.f, nfft, 25, 400)[0][0]
        e_off = G.magnitude_error(off.h[c], mp.h[c], an.f, nfft, 25, 400)[0][0]
        assert e_on <= 1.5 or e_on < e_off, (c, e_on, e_off)


def test_off_skips_the_guard(an, monkeypatch):
    called = []
    orig = G.limit_magnitude_error
    monkeypatch.setattr(G, "limit_magnitude_error", lambda *a, **k: called.append(1) or orig(*a, **k))
    design(an, guard_mag=False)
    assert not called
