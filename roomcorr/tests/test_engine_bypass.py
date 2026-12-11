"""Offline tests for the real-time engine's bypass path (no audio device needed).

Run:  python -m pytest roomcorr/tests   or   python roomcorr/tests/test_engine_bypass.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roomcorr_engine import Engine, Profile, filter_latency  # noqa: E402

FS, B = 48000, 512


def make_filter(delay, n=8192, seed=0):
    """A filter with a clear peak at `delay` plus a small decaying tail (like a mixed-phase correction)."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(n) * 0.01 * np.exp(-np.arange(n) / 800)
    h[delay] = 0.8
    return h


def run(engine, x, events):
    """Feed x block by block; events = {block_index: profile_or_None} applied before that block."""
    out = []
    for k in range(len(x) // B):
        if k in events:
            engine.select(events[k])
        out.append(engine.process_block(x[k * B:(k + 1) * B]))
    return np.concatenate(out)


def new_engine(prof):
    e = Engine()
    e.configure(FS, B)
    e.level_match = False
    e.prepare(prof)
    return e


def test_latency_estimate():
    h = make_filter(1440)
    assert filter_latency([dict(channel=0, paths=[(0, h, 1.0)])]) == 1440
    p = Profile("t", make_filter(1440), make_filter(1450), FS)
    assert p.latency == 1440            # smallest main channel; L/R alignment stays in the filter


def test_bypass_is_time_aligned():
    """In bypass an impulse must come out exactly when the filter's main peak would."""
    d = 1440                                       # 30 ms modelling delay
    prof = Profile("t", make_filter(d), make_filter(d, seed=1), FS)
    e = new_engine(prof)
    e.select(prof)
    x = np.zeros((40 * B, 2))
    t0 = 20 * B + 100
    x[t0] = 1.0
    y = run(e, x, {10: None})                      # bypass long before the impulse, fade done
    assert e.bypass_delay() == d
    assert np.argmax(np.abs(y[:, 0])) == t0 + d
    assert np.allclose(y[t0 + d], 1.0)


def test_switch_back_after_bypass_is_exact():
    """The reference filter keeps running in bypass, so after switching back the output equals the full
    convolution of the input (no stale history, no restart transient)."""
    d = 1440
    hl, hr = make_filter(d), make_filter(d, seed=1)
    prof = Profile("t", hl, hr, FS)
    e = new_engine(prof)
    e.select(prof)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((80 * B, 2)) * 0.05
    y = run(e, x, {10: None, 30: prof})
    ref_l = np.convolve(x[:, 0], hl)[:len(x)]
    start = 30 * B + e.fade_len + B               # after the crossfade back to the filter
    assert np.allclose(y[start:, 0], ref_l[start:], atol=1e-9)


def test_crossfade_has_no_echo():
    """During the fade both paths carry the impulse at the same time, so there is a single arrival."""
    d = 1440
    prof = Profile("t", make_filter(d), make_filter(d, seed=1), FS)
    e = new_engine(prof)
    e.select(prof)
    x = np.zeros((40 * B, 2))
    t0 = 20 * B + 1000                             # impulse arrives a quarter into the fade
    x[t0] = 1.0
    y = run(e, x, {20: None})
    env = np.abs(y[:, 0])
    peaks = np.flatnonzero(env > 0.1)
    assert len(peaks) == 1 and peaks[0] == t0 + d


def test_idle_convolver_is_reset():
    """A profile that skipped blocks starts from a clean history rather than replaying old input."""
    d = 960
    n = 48000                                      # 1 s filter: old input would still be inside it
    a = Profile("a", make_filter(d, n), make_filter(d, n), FS)
    b = Profile("b", make_filter(d, n, seed=3), make_filter(d, n, seed=4), FS)
    e = new_engine(a)
    e.prepare(b)
    e.select(b)
    x = np.zeros((60 * B, 2))
    x[5 * B] = 1.0                                 # heard through b
    y = run(e, x, {8: a, 30: b})                   # b idle from 8 to 30 (> filter length), then back
    assert np.abs(y[30 * B + e.fade_len:, 0]).max() < 1e-12


def test_reloaded_profile_never_plays_a_freed_profiles_filter():
    """The app rebuilds Profile objects on every export / preview / audition.  A new Profile can get the id() of
    a freed one; it must still play its own filter, and freed profiles' convolvers must not pile up."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((B, 2)) * 0.1

    def mk(g):
        h = np.zeros(2048)
        h[0] = g
        return Profile("p", h, h.copy(), FS)

    e = Engine()
    e.configure(FS, B, 2)
    for it in range(20):
        profiles = {s: mk(0.1 * (i + 1) + 0.01 * (it + 1)) for i, s in enumerate("abc")}
        for s in "abc":
            e.select(profiles[s])
            for _ in range(int(np.ceil(e.fade_len / B)) + 2):
                y = e.process_block(x)
            g = profiles[s].outputs[0]["paths"][0][1][0]
            assert np.allclose(y[:, 0], x[:, 0] * g, atol=1e-9), (it, s)
        del profiles
    assert len(e._convs) <= 6


def test_unbypass_after_reload_is_seamless():
    """Profiles are rebuilt on export / reload.  Reloaded while bypassed, the new reference profile must still be kept
    running, so switching back crossfades from the delayed dry signal into a filter with a full history."""
    d = 1440
    p1 = Profile("t", make_filter(d), make_filter(d, seed=1), FS)
    p2 = Profile("t", make_filter(d), make_filter(d, seed=1), FS)       # same filter, new object (reload)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((80 * B, 2)) * 0.1
    e = new_engine(p1)
    ref = new_engine(p2)
    ref.select(p2)
    y_ref = run(ref, x, {})
    out = []
    for k in range(80):
        if k == 0:
            e.select(p1)
        elif k == 10:
            e.select(None, p1)                     # bypass
        elif k == 12:
            e.select(None, p2)                     # reload while bypassed
            assert e._conv_for(p2) is not None
            e.forget(p2)                           # the bypass reference is never dropped
            assert e._conv_for(p2) is not None
        elif k == 40:
            e.select(p2)                           # back to the correction
        out.append(e.process_block(x[k * B:(k + 1) * B]))
    y = np.concatenate(out)
    t0 = 40 * B
    n = int(np.ceil(e.fade_len / B)) * B + 4 * B
    dry = np.zeros_like(x)
    dry[d:] = x[:-d]
    w = np.clip(np.arange(n) / e.fade_len, 0, 1)[:, None]
    expect = dry[t0:t0 + n] * (1 - w) + y_ref[t0:t0 + n] * w
    assert np.allclose(y[t0:t0 + n], expect, atol=1e-9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
