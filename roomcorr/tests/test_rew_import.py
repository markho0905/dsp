"""REW import (added feature): API / file reading, name guessing, session writing, weighted multi-position average.
Without weights the analysis must be exactly the original one."""
import base64
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_analysis as A  # noqa: E402
import roomcorr_rew as RW  # noqa: E402
from roomcorr_measure import Session  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def room():
    import mimo_selftest as S
    return S.build_session(FS, 3)          # {"L": {pos: ir}, "R": {pos: ir}}, ir starts 10 ms before the first peak


def test_guess_names():
    assert RW.guess("R 1124bypass Nov 24") == ("R", 1)
    assert RW.guess("L 1124bypass Nov 24") == ("L", 1)
    assert RW.guess("L pos3") == ("L", 3)
    assert RW.guess("Right P2") == ("R", 2)
    assert RW.guess("左 位置4") == ("L", 4)
    assert RW.guess("L+R center") == ("LR", 1)
    assert RW.guess("Sub 2 pos5") == ("S2", 5)
    assert RW.guess("bypass sweep")[0] is None
    # repeated speakers without a named position: positions 1, 2, 3 in REW's order
    assert RW.assign(["L a", "R a", "L b", "R b", "L pos7"]) == [("L", 1), ("R", 1), ("L", 2), ("R", 2), ("L", 7)]


def _rew_txt(path, x, fs, t0):
    with open(path, "w") as fh:
        fh.write("* Impulse Response data saved by REW V5.40\n* IR is not normalised\n* Measurement: L pos2\n")
        fh.write(f"{float(np.abs(x).max())} // Peak value before normalisation\n{int(np.argmax(np.abs(x)))} // Peak index\n")
        fh.write(f"{len(x)} // Response length\n{1 / fs!r} // Sample interval (seconds)\n{t0!r} // Start time (seconds)\n")
        fh.write("* Data start\n")
        fh.writelines(f"{float(v)!r}\n" for v in x)


def test_read_files(tmp_path):
    x = np.random.default_rng(1).standard_normal(4000) * 0.01
    x[1200] = 0.5
    p = tmp_path / "L pos2.txt"
    _rew_txt(p, x, FS, -0.025)
    (e,) = RW.read_file(str(p))
    assert e["title"] == "L pos2" and abs(e["fs"] - FS) < 1e-6 and abs(e["t0"] + 0.025) < 1e-12
    assert np.allclose(e["ir"], x)
    w = tmp_path / "R.wav"
    wavfile.write(w, FS, np.stack([x, -x], 1).astype(np.float32))
    es = RW.read_file(str(w))
    assert [q["title"] for q in es] == ["R [聲道 1]", "R [聲道 2]"] and es[0]["t0"] is None
    fr = tmp_path / "fr.txt"
    fr.write_text("* Measurement data measured by REW\n* Freq(Hz) SPL(dB) Phase(degrees)\n20.0 70.1 10\n21.0 70.2 11\n")
    with pytest.raises(RW.RewError, match="頻率響應"):
        RW.read_file(str(fr))
    with pytest.raises(RW.RewError, match="mdat"):
        RW.read_file(str(tmp_path / "x.mdat"))


class _FakeRew(BaseHTTPRequestHandler):
    meas = {}

    def do_GET(self):  # noqa: N802
        if self.path == "/measurements":
            body = {k: dict(title=v["title"], sampleRate=FS, timingReference="Acoustic", splOffsetdB=v["spl"],
                            signalToNoisedB=40.0) for k, v in self.meas.items()}
        elif self.path.startswith("/measurements/") and "impulse-response" in self.path:
            v = self.meas[self.path.split("/")[2]]
            x = v["ir"] if "normalised=false" in self.path else v["ir"] / np.abs(v["ir"]).max()
            body = dict(unit="percent", startTime=v["t0"], sampleInterval=1 / FS, sampleRate=FS,
                        data=base64.b64encode(x.astype(">f4").tobytes()).decode())
        elif self.path.startswith("/measurements/") and self.path.endswith("/distortion"):
            body = dict(measurement="x", type="THD vs frequency with stimulus sine sweep",
                        columnHeaders=["Freq (Hz)", "Fundamental (dB)", "THD (%)", "H2 (%)"],
                        data=[[20.0, 70.0, 12.0, 4.0], [40.0, 75.0, 1.0, 0.5], [80.0, 80.0, 0.3, 0.1],
                              [1000.0, 80.0, 0.2, 0.1]])
        else:
            self.send_response(404)
            self.end_headers()
            return
        out = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def fake_rew(room):
    # REW's time axis: t = 0 at the timing reference; our IRs start 10 ms before the first arrival -> t0 = -0.010
    _FakeRew.meas = {}
    k = 1
    for pos in (1, 2, 3):
        for ch in "LR":
            _FakeRew.meas[str(k)] = dict(title=f"{ch} pos{pos}", ir=room[ch][pos] * (0.5 if ch == "R" else 1.0),
                                         t0=-0.010, spl=100.0 if ch == "L" else 106.0)
            k += 1
    srv = HTTPServer(("127.0.0.1", 0), _FakeRew)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_api_roundtrip(fake_rew, room):
    lst = RW.api_list(fake_rew)
    assert [m["title"] for m in lst] == ["L pos1", "R pos1", "L pos2", "R pos2", "L pos3", "R pos3"]
    ir, fs, t0 = RW.api_ir("2", fake_rew)
    assert fs == FS and t0 == -0.010
    assert np.allclose(ir, (room["R"][1] * 0.5).astype(np.float32))      # un-normalised: level kept
    with pytest.raises(RW.RewError, match="連不到 REW"):
        RW.api_list("http://127.0.0.1:9")


def _items_from_api(base, weight=None):
    lst = RW.api_list(base)
    ref = lst[0]["spl_offset"]
    items = []
    for m, (kind, pos) in zip(lst, RW.assign([m["title"] for m in lst])):
        ir, fs, t0 = RW.api_ir(m["id"], base)
        items.append(dict(kind=kind, pos=pos, ir=ir, fs=fs, t0=t0, gain_db=m["spl_offset"] - ref, title=m["title"],
                          weight=(weight or {}).get((kind, pos), 1.0)))
    return items


def test_session_matches_original_analysis(fake_rew, room, tmp_path):
    s = Session(str(tmp_path / "rew"))
    assert RW.to_session(s, _items_from_api(fake_rew), cal_applied=True) == FS
    meas, both, fs = s.load()
    assert sorted(meas["L"]) == [1, 2, 3] and sorted(meas["R"]) == [1, 2, 3] and fs == FS
    assert s.meta["source"] == "REW" and s.meta["cal_applied"] and "weights" not in s.meta
    # R came in at half amplitude but REW's SPL offset is +6 dB: the relative level is restored (float32 data)
    ratio = np.abs(meas["R"][1]).max() / np.abs(room["R"][1]).max()
    assert abs(20 * np.log10(ratio / (0.5 * 10 ** (6 / 20)))) < 0.01
    # timing between L and R at a position is kept: same arrival offset as the original IRs
    for p in (1, 2, 3):
        d_new = int(np.argmax(np.abs(meas["L"][p]))) - int(np.argmax(np.abs(meas["R"][p])))
        d_old = int(np.argmax(np.abs(room["L"][p]))) - int(np.argmax(np.abs(room["R"][p])))
        assert d_new == d_old
    # the imported session analyses like the original data (same curves within float32 rounding)
    an_new = A.Analysis(meas, both, fs)
    an_old = A.Analysis({c: {p: room[c][p] * (0.5 * 10 ** (6 / 20) if c == "R" else 1.0) for p in (1, 2, 3)}
                         for c in "LR"}, {}, FS)
    for c in "LR":
        sel = (an_new.f > 30) & (an_new.f < 16000)
        assert np.max(np.abs(an_new.data[c]["M"][sel] - an_old.data[c]["M"][sel])) < 0.05


def test_weights(room):
    meas = {c: dict(room[c]) for c in "LR"}
    base = A.Analysis(meas, {}, FS)
    same = A.Analysis(meas, {}, FS, weights={"L": {"1": 1, "2": 1, "3": 1}, "R": {"1": 1.0}})
    for c in "LR":
        assert np.array_equal(base.data[c]["M"], same.data[c]["M"]) and "wts" not in same.data[c]
    w = A.Analysis(meas, {}, FS, weights={"L": {"1": 4.0, "2": 1.0, "3": 0.0}})
    assert w.data["L"]["wts"] == [4.0, 1.0, 0.0] and "wts" not in w.data["R"]
    assert np.array_equal(w.data["R"]["M"], base.data["R"]["M"])
    # weighted power average: position 3 has no say, position 1 counts four times position 2
    f = base.f
    H = base.data["L"]["Hs"]
    import roomcorr as R
    exp = 10 * np.log10(R.oct_smooth((4 * np.abs(H[0]) ** 2 + np.abs(H[1]) ** 2) / 5, base.data["L"]["w"]) + R.TINY)
    assert np.allclose(w.data["L"]["M"], exp)
    assert np.max(np.abs(w.data["L"]["M"] - base.data["L"]["M"])[(f > 30) & (f < 300)]) > 0.5
    ds = w.design(A.params_from_settings(A.slot_settings("std")))
    assert np.all(np.isfinite(ds.h["L"]))


def test_weights_reach_the_designed_correction(room):
    """The magnitude correction is designed against the weighted average too, not only the displayed curve."""
    import roomcorr as R
    meas = {c: dict(room[c]) for c in "LR"}
    base = A.Analysis(meas, {}, FS)
    w = A.Analysis(meas, {}, FS, weights={"L": {"1": 4.0, "2": 1.0, "3": 0.0}})
    p = A.params_from_settings(A.slot_settings("std"))
    assert p.smooth_oct
    f, d = w.f, w.data["L"]
    H = d["Hs"]
    exp = 10 * np.log10(R.oct_smooth((4 * np.abs(H[0]) ** 2 + np.abs(H[1]) ** 2) / 5, float(p.smooth_oct)) + R.TINY)
    assert np.allclose(R.measured_db(f, d, p), exp)
    eq = R.measured_db(f, base.data["L"], p)
    assert np.max(np.abs(R.measured_db(f, d, p) - eq)[(f > 30) & (f < 300)]) > 0.5
    # without weights: unchanged
    assert np.array_equal(R.power_avg(base.data["L"]), np.mean(np.abs(base.data["L"]["Hs"]) ** 2, axis=0))
    c0 = base.design(p).info["L"]["corr"]
    c1 = w.design(p).info["L"]["corr"]
    sel = (f > 30) & (f < 300)
    dev = (c1 - c0)[sel]
    assert np.std(dev) > 0.2           # the weights now change the shape of the correction, not just its level


def test_fir_tool_model_uses_the_weighted_average(room):
    """The FIR tool / overall-score model predicts with the same weighted position average the design uses, so its
    one-click optimise does not add EQ that pulls the result back toward the equal average."""
    import roomcorr_firopt as FO
    meas = {c: dict(room[c]) for c in "LR"}
    w = A.Analysis(meas, {}, FS, weights={"L": {"1": 4.0, "2": 1.0, "3": 0.0}})
    ds = w.design(A.params_from_settings(dict(A.slot_settings("std"), band_strength=False)))
    m = FO.Model(w, ds.h, ds.tgt_rel, FS)
    f, H = w.f, w.data["L"]["Hs"]
    P = np.abs(H * np.fft.rfft(ds.h["L"], w.nfft)[None, :]) ** 2
    exp = 10 * np.log10(np.interp(m.fg, f, FO._box_smooth(f, (4 * P[0] + P[1]) / 5, 1 / 12)) + FO.TINY)
    assert np.ptp((m.base["L"] - exp)[(m.fg > 20) & (m.fg < 16000)]) < 1e-6   # same curve up to the common offset
    eq = 10 * np.log10(np.interp(m.fg, f, FO._box_smooth(f, P.mean(axis=0), 1 / 12)) + FO.TINY)
    assert np.ptp((m.base["L"] - eq)[(m.fg > 30) & (m.fg < 300)]) > 0.5      # not the equal average any more


def test_rejects_bad_selection(tmp_path, room):
    s = Session(str(tmp_path / "bad"))
    one = dict(ir=room["L"][1], fs=FS, t0=-0.01)
    with pytest.raises(RW.RewError, match="左喇叭和右喇叭"):
        RW.to_session(s, [dict(one, kind="L", pos=1)])
    with pytest.raises(RW.RewError, match="兩次"):
        RW.to_session(s, [dict(one, kind="L", pos=1), dict(one, kind="L", pos=1), dict(one, kind="R", pos=1)])
    with pytest.raises(RW.RewError, match="比重 0"):
        RW.to_session(s, [dict(one, kind="L", pos=1, weight=0)])


def test_weights_stored_and_resampled(tmp_path, room):
    from scipy.signal import resample_poly
    s = Session(str(tmp_path / "w"))
    items = [dict(kind="L", pos=1, ir=room["L"][1], fs=FS, t0=-0.01, weight=2.0),
             dict(kind="R", pos=1, ir=resample_poly(room["R"][1], 2, 1), fs=96000, t0=-0.01),
             dict(kind="L", pos=2, ir=room["L"][2], fs=FS, t0=-0.01, weight=0.5)]
    assert RW.to_session(s, items, cal_applied=False) == FS
    assert s.meta["weights"] == {"L": {"1": 2.0, "2": 0.5}, "R": {"1": 1.0}} and s.meta["cal_applied"] is False
    meas, _, fs = s.load()
    assert fs == FS and len(meas["R"][1]) == len(meas["L"][1])


def test_distortion_parse_and_combine(fake_rew):
    thd = RW.api_distortion("1", fake_rew)
    assert thd == [(20.0, 12.0), (40.0, 1.0), (80.0, 0.3), (1000.0, 0.2)]
    assert RW.api_distortion("1", "http://127.0.0.1:9") is None
    assert RW.parse_distortion({"columnHeaders": ["Freq"], "data": [[1, 2]]}) is None
    meta = {"distortion": {"L1": [(20, 10.0), (100, 1.0)], "L2": [(20, 2.0), (100, 1.0)], "R1": [(50, 4.0)]},
            "weights": {"L": {"1": 3.0, "2": 1.0}}}
    c = RW.combine_distortion(meta)
    assert dict(c["L"])[20.0] == pytest.approx((3 * 10 + 2) / 4) and dict(c["R"]) == {50.0: 4.0}
    assert RW.combine_distortion({}) == {}


def test_thd_boost_cap():
    import roomcorr_guard as G
    f = np.array([10.0, 20.0, 35.0, 40.0, 100.0, 5000.0])
    cap = G.thd_boost_cap(f, [(20, 6.0), (40, 1.5), (100, 0.5)], 6.0, 3.0)
    assert cap[0] == 0.0 and cap[1] == 0.0                 # >= limit (end value held below 20 Hz): no boost
    assert cap[3] == 6.0 and cap[4] == 6.0 and cap[5] == 6.0   # <= half the limit: full boost
    assert 0.0 < cap[2] < 6.0                              # in between: partial


def test_distortion_guard_design(room):
    meas = {c: dict(room[c]) for c in "LR"}
    st = A.slot_settings("std")
    off = A.params_from_settings(st)
    on = A.params_from_settings(dict(st, guard_thd=True, guard_thd_pct=3.0))
    assert off.guard_thd is False and on.guard_thd is True
    base = A.Analysis(meas, {}, FS)
    dist = {"L": [(20.0, 20.0), (60.0, 20.0), (90.0, 0.2), (20000.0, 0.2)], "R": [(20.0, 0.2), (20000.0, 0.2)]}
    an = A.Analysis(meas, {}, FS, distortion=dist)
    # guard off: distortion data changes nothing
    for c in "LR":
        assert np.array_equal(base.design(off).h[c], an.design(off).h[c])
    # guard on: no boost where L distorts (below ~60 Hz); R (low THD everywhere) unchanged
    d_on, d_off = an.design(on), an.design(off)
    # R's shape is unchanged; only the common headroom gain (shared by L and R) may move
    k = float(np.dot(d_on.h["R"], d_off.h["R"]) / np.dot(d_off.h["R"], d_off.h["R"]))
    assert np.allclose(d_on.h["R"], k * d_off.h["R"], rtol=0, atol=1e-9 * np.abs(d_off.h["R"]).max())
    g = d_on.info["L"]["guard"]
    assert g["thd_lo"] < 30 and 55 < g["thd_hi"] < 95 and g["thd_zero"] > 0.3
    from scipy.fft import rfft, rfftfreq
    n = 1 << 16
    fr = rfftfreq(n, 1 / FS)
    sel = (fr > 28) & (fr < 50)
    mag_on = 20 * np.log10(np.abs(rfft(d_on.h["L"], n))[sel])
    mag_off = 20 * np.log10(np.abs(rfft(d_off.h["L"], n))[sel])
    assert mag_on.max() <= mag_off.max() + 1e-6
    txt = an.design_text(d_on)
    assert "失真保護" in (txt if isinstance(txt, str) else "\n".join(txt))
    t_off = an.design_text(d_off)
    assert "失真保護" not in (t_off if isinstance(t_off, str) else "\n".join(t_off))


def test_distortion_guard_strict_after_smoothing(room):
    """Where THD is at/above the limit the boost cap is 0 — the final (smoothed) correction must respect it too."""
    import roomcorr_guard as G
    meas = {c: dict(room[c]) for c in "LR"}
    st = A.slot_settings("std")
    on = A.params_from_settings(dict(st, guard_thd=True, guard_thd_pct=3.0))
    dist = {"L": [(20.0, 20.0), (60.0, 20.0), (90.0, 0.2), (20000.0, 0.2)], "R": [(20.0, 0.2), (20000.0, 0.2)]}
    an = A.Analysis(meas, {}, FS, distortion=dist)
    d = an.design(on)
    corr = d.info["L"]["corr"]
    f = np.linspace(0, FS / 2, len(corr))
    cap = G.thd_boost_cap(f, dist["L"], on.max_boost, 3.0)
    assert np.all(corr <= cap + 1e-9)
