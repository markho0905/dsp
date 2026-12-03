#!/usr/bin/env python3
"""modal_selftest.py - synthetic room: does modal EQ find the modes and shorten their decay?

Uses the shared-mode rectangular room of mimo_selftest (mode T60 0.75 s, mid-band ~0.35 s), measures L and R at the
three standard positions and compares, for every position: no correction, the normal correction, and the normal
correction + modal EQ (also with MIMO).  Prints the detected modes against the room's true axial/tangential modes.

    python3 modal_selftest.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimo_selftest as S                 # noqa: E402
import roomcorr_analysis as A             # noqa: E402


def true_modes(dims=(5.2, 4.1, 2.7), fmax=200.0):
    out = []
    for nx in range(6):
        for ny in range(6):
            for nz in range(3):
                f = (S.C0 / 2) * np.sqrt((nx / dims[0]) ** 2 + (ny / dims[1]) ** 2 + (nz / dims[2]) ** 2)
                if 0 < f <= fmax:
                    out.append((f, (nx, ny, nz)))
    return sorted(out)


def main():
    fs = 48000
    meas = S.build_session(fs, 3)
    an = A.Analysis(meas, {}, fs)
    tm = true_modes()
    print("detected modes (f, T60, in how many of the 6 IRs)   nearest true mode")
    for m in an.modes:
        f0, idx = min(tm, key=lambda x: abs(x[0] - m["f"]))
        print(f"  {m['f']:6.1f} Hz  {m['t60']:.2f} s  {m['n']}/6      {f0:6.1f} Hz {idx}")
    print(f"mid-band decay estimate: {an.mid_t60:.2f} s\n")
    base = A.slot_settings("std")
    rows = [("uncorrected", None)]
    # the synthetic room keeps modal behaviour up to 400 Hz, so its "mid-band" decay estimate is not meaningful:
    # use a fixed 0.3 s target here (the app's automatic target follows the real room's 250 Hz-1 kHz decay)
    for name, extra in (("normal correction", {}), ("+ modal EQ", dict(modal=True, modal_t60=0.3)),
                        ("+ modal EQ + MIMO decay", dict(modal=True, modal_t60=0.3, mimo=True, mimo_mode="decay"))):
        rows.append((name, an.design(A.params_from_settings(dict(base, **extra)))))
    print(f"{'design':20s} | {'L alone rms/spread/decay':>26s} | {'R alone':>22s} | {'L+R':>22s}")
    res = {}
    for name, ds in rows:
        m = S.metrics(an, ds, 25.0, 300.0)
        res[name] = m
        print(f"{name:20s} | " + " | ".join(f"{m[k]['rms']:4.1f} dB {m[k]['spread']:3.1f} dB {m[k]['decay']:4.0f} ms"
                                           for k in ("L", "R", "LR")))
        if ds is not None and ds.modal_used:
            for line in an.design_text(ds):
                if line.startswith("模態等化"):
                    print(" " * 23 + line)
    d0 = np.mean([res["normal correction"][k]["decay"] for k in "LR"])
    d1 = np.mean([res["+ modal EQ"][k]["decay"] for k in "LR"])
    print(f"\naverage -20 dB decay 30-250 Hz over all positions: {d0:.0f} -> {d1:.0f} ms ({(d1 / d0 - 1) * 100:+.0f} %)")
    assert an.modes, "no modes detected"
    assert d1 < d0, "modal EQ should shorten the low-frequency decay"
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
