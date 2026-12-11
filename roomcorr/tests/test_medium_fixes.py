"""Fixes for the medium-severity review findings (2026-12-11)."""
import os
import sys

import numpy as np
from numpy.fft import rfftfreq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr as R  # noqa: E402
import roomcorr_dsp as D  # noqa: E402


# ---- 低音砲 EQ: smoothing on the optimiser's log grid, no step at the band edges
def _room(f):
    """Power response with a deep narrow dip at 31 Hz and a peak at 120 Hz."""
    db = -14 * np.exp(-0.5 * (np.log2(f / 31.0) / 0.03) ** 2) + 8 * np.exp(-0.5 * (np.log2(f / 120.0) / 0.05) ** 2)
    return 10 ** (db / 10)


def test_bass_eq_smooths_by_octave_on_the_log_grid():
    fs, nfft = 48000, 1 << 17
    fl = rfftfreq(nfft, 1 / fs)
    dense = (fl >= 15) & (fl <= 260)
    ref = 10 * np.log10(D.oct_smooth_grid(fl[dense], _room(fl[dense]), 1 / 6))
    f = np.unique(np.geomspace(20, 200, 260) // fl[1]) * fl[1]       # the BassData grid
    got = 10 * np.log10(D.oct_smooth_grid(f, _room(f), 1 / 6))
    assert np.max(np.abs(got - np.interp(f, fl[dense], ref))) < 0.5
    old = 10 * np.log10(R.oct_smooth(_room(f), 1 / 6))              # index-based smoothing of the old code
    assert np.max(np.abs(old - np.interp(f, fl[dense], ref))) > 2.0
    x = _room(np.maximum(fl[:4000], 1.0))                           # on the rfft grid it matches R.oct_smooth
    lin = 10 * np.log10(D.oct_smooth_grid(fl[:4000], x, 1 / 6))
    assert np.max(np.abs(lin[200:] - 10 * np.log10(R.oct_smooth(x, 1 / 6))[200:])) < 0.2


def test_bass_eq_fades_out_instead_of_stepping_at_the_band_edges():
    fs, nfft = 48000, 1 << 17
    fl = rfftfreq(nfft, 1 / fs)
    f = np.geomspace(20, 200, 260)
    e = np.full_like(f, 6.0)
    full = D.bass_eq_full(e, f, fl)
    inside = (fl >= f[0]) & (fl <= f[-1])
    assert np.allclose(full[inside], 6.0)
    assert np.max(np.abs(np.diff(full))) < 1.0                      # old: a 6 dB jump at 20 and 200 Hz
    assert abs(full[np.argmin(np.abs(fl - 300))]) < 1e-9 and abs(full[np.argmin(np.abs(fl - 13))]) < 1e-9


# ---- 輸出裝置: changing the rate while audio runs reopens the stream
def _dialog(win, rate, block=512, out="DAC"):
    from types import SimpleNamespace as NS
    val = lambda v: NS(currentText=lambda: v, currentData=lambda: v)  # noqa: E731
    return NS(win=win, cb_in=val("BlackHole"), cb_out=val(out), cb_rate=val(rate), cb_block=val(block),
              match=NS(isChecked=lambda: True), trim=NS(value=lambda: 0), cb_engine=val("builtin"),
              cam_bin=NS(text=lambda: ""))


def _win(running):
    from types import SimpleNamespace as NS
    w = NS(acfg=dict(**{"in": "BlackHole", "out": "DAC", "rate": 48000, "block": 512, "match": True, "trim": 0}),
           engine=NS(running=running), starts=[])
    w.set_engine_kind = lambda: None
    w.save_cfg = lambda: None
    w.update_device_card = lambda: None
    w.start_audio = lambda: w.starts.append(dict(w.acfg))
    return w


def test_audio_settings_change_restarts_a_running_stream():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from roomcorr_app import AudioDialog
    w = _win(running=True)
    AudioDialog.apply(_dialog(w, 96000))
    assert len(w.starts) == 1 and w.starts[0]["rate"] == 96000
    AudioDialog.apply(_dialog(w, 96000))                            # nothing changed: no restart
    assert len(w.starts) == 1
    AudioDialog.apply(_dialog(w, 96000, out="Other DAC"))
    assert len(w.starts) == 2
    w2 = _win(running=False)                                       # stopped: settings only, nothing is started
    AudioDialog.apply(_dialog(w2, 96000))
    assert w2.starts == [] and w2.acfg["rate"] == 96000
    w3 = _win(running=True)                                        # 開始／停止 button: it stops or starts itself
    AudioDialog.apply(_dialog(w3, 96000), restart=False)
    assert w3.starts == []


# ---- FIR 工具「套用到設定檔」: the chain is designed at the filter files' own rate
def test_fir_tool_apply_uses_the_profile_files_rate(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace as NS
    from scipy.io import wavfile
    import roomcorr_tabs as T
    fs_file, fs_play = 44100, 48000
    imp = np.zeros(4096, np.float32)
    imp[0] = 1.0
    for c in "LR":
        wavfile.write(str(tmp_path / f"{c}.wav"), fs_file, imp)
    monkeypatch.setattr(T.QMessageBox, "question", staticmethod(lambda *a, **k: T.QMessageBox.Yes))
    monkeypatch.setattr(T.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    win = NS(slot_folder=lambda: str(tmp_path), reload_profiles_and_apply=lambda: None, audio_rate=lambda: fs_play)
    tab = NS(win=win, chain=[dict(type="peq", shape="peaking", fc=1000.0, q=4.0, gain=9.0)],
             taps=lambda: 8192, stop_audition=lambda: None, refresh=lambda: None, build_model=lambda: None,
             update_plot=lambda: None)
    tab.fs = lambda: T.FirToolTab.fs(tab)
    tab.chain_firs = lambda fs=None: T.FirToolTab.chain_firs(tab, fs)
    T.FirToolTab.apply_to_profile(tab)
    fs, y = wavfile.read(str(tmp_path / "L.wav"))
    assert fs == fs_file
    f = rfftfreq(1 << 16, 1 / fs)
    db = 20 * np.log10(np.abs(np.fft.rfft(y, 1 << 16)) + 1e-12)
    band = (f > 500) & (f < 2000)
    assert abs(f[band][np.argmax(db[band])] - 1000.0) < 10      # old: the peak landed at 1000 * 44100 / 48000 = 919 Hz


# ---- 量測: a session keeps one sample rate
def test_measuring_at_another_rate_into_a_session_is_stopped(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace as NS
    import roomcorr_app as AP
    from roomcorr_measure import Session
    s = Session(str(tmp_path / "s"))
    assert s.recorded_rate() is None
    ir = np.zeros(96000)
    ir[2000] = 1.0
    s.save("L", 1, ir, 48000, 30.0)
    assert s.recorded_rate() == 48000
    shown, paused = [], []
    monkeypatch.setattr(AP.QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append(a[1]) or AP.QMessageBox.Cancel))
    win = NS(measuring=False, mworker=None, ensure_session=lambda: s, tasks=lambda: [("L", 1), ("R", 1)],
             mcfg={"rate": 96000}, _pause_engine=lambda: paused.append(1))
    AP.MainWindow.start_measure(win)
    assert shown == ["取樣率不同"] and not paused
    shown.clear()
    win.mcfg["rate"] = 48000                                       # same rate: goes on to the usual prompt
    AP.MainWindow.start_measure(win)
    assert shown == ["開始測量"]


# ---- 模態 EQ: a strongly growing (noise) pole must not wipe the real modes' amplitudes
def test_modal_amplitudes_survive_a_growing_pole():
    import roomcorr_modal as MO
    fs, N = 1000, 700
    t = np.arange(N) / fs
    modes = [(42, 0.6, 1.0), (57, 0.4, 0.7), (88, 0.5, 0.5)]
    y = sum(a * np.exp(-6.91 / T * t) * np.cos(2 * np.pi * f * t) for f, T, a in modes)
    zs = np.exp(-6.91 / np.array([m[1] for m in modes]) / fs + 2j * np.pi * np.array([m[0] for m in modes]) / fs)
    for g in (1.0, 1.01, 1.08):                                    # 1.08 ** 700 = 2e23: the old fit returned 0 for all
        z = np.concatenate([zs, zs.conj(), [g * np.exp(2j * np.pi * 120 / fs), g * np.exp(-2j * np.pi * 120 / fs)]])
        amp = 2 * np.abs(MO._amplitudes(z, y)[:3])
        assert np.allclose(amp, [1.0, 0.7, 0.5], atol=0.01)


# ---- one RoomCorr at a time
def test_second_copy_does_not_get_the_lock(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from roomcorr_app import single_instance_lock
    p = str(tmp_path / "roomcorr.lock")
    first = single_instance_lock(p, wait_ms=100)
    assert first is not None
    assert single_instance_lock(p, wait_ms=100) is None
    first.unlock()                                                  # the first copy quit: the next one starts
    again = single_instance_lock(p, wait_ms=100)
    assert again is not None
    again.unlock()


# ---- MIMO headroom: the scale keeps every speaker under the headroom for any stereo content, not only mono
def test_mimo_headroom_covers_any_stereo_content():
    import mimo_selftest as MS
    import roomcorr_analysis as A
    fs = 48000
    an = A.Analysis(MS.build_session(fs, 3), {}, fs)
    s = dict(A.slot_settings("std"))
    s["mimo"] = True
    ds = an.design(A.params_from_settings(s))
    assert ds.mimo_used and ds.Fx
    band = (an.f >= 20) & (an.f <= 20000)
    lim = 10 ** (-ds.params.headroom / 20)
    for ch, oth in (("L", "R"), ("R", "L")):
        worst = (np.abs(ds.Ft[ch][band]) + np.abs(ds.Fx[oth + ch][band])) * ds.scale   # L and R content at its worst phase
        assert worst.max() <= lim * (1 + 1e-9)


# ---- 自動最佳化: asks before it replaces a filter that is already saved
def _auto_win(tmp_path, saved, answer, monkeypatch):
    from types import SimpleNamespace as NS
    import roomcorr_app as AP
    sf = tmp_path / "標準"
    if saved:
        sf.mkdir(parents=True)
        (sf / "L.wav").write_bytes(b"")
    asked, exported = [], []
    monkeypatch.setattr(AP.QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[1]) or answer))
    monkeypatch.setattr(AP.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    sig = NS(emit=lambda *a: None)
    w = NS(oworker=1, cur={"taps": 1}, slot_folder=lambda: str(sf), slot_name=lambda: "標準", save_cfg=lambda: None,
           design_timer=NS(stop=lambda: None), settingsChanged=sig, designChanged=sig, status=lambda m: None,
           export_current=lambda **k: exported.append(k), set_enabled=lambda v: None, goto=lambda p: None)
    AP.MainWindow._auto_done(w, ({"taps": 2}, ["結果"], "ds"))
    return w, asked, exported


def test_auto_optimize_asks_before_replacing_a_saved_filter(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import roomcorr_app as AP
    w, asked, exported = _auto_win(tmp_path, True, AP.QMessageBox.No, monkeypatch)
    assert asked == ["自動最佳化完成"] and exported == [] and w.cur == {"taps": 1}     # declined: nothing changes
    w, asked, exported = _auto_win(tmp_path / "b", True, AP.QMessageBox.Yes, monkeypatch)
    assert asked and len(exported) == 1 and w.cur == {"taps": 2}


def test_auto_optimize_saves_without_asking_when_nothing_is_saved_yet(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import roomcorr_app as AP
    w, asked, exported = _auto_win(tmp_path, False, AP.QMessageBox.No, monkeypatch)
    assert asked == [] and len(exported) == 1 and w.cur == {"taps": 2}
