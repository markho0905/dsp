"""Run by test_status_notes.py in a subprocess (isolated HOME): the 「尚未套用」 note and the playback watchdog."""
import os
import sys
import tempfile
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_home = tempfile.mkdtemp(prefix="roomcorr-home-")
os.environ["HOME"] = _home
os.environ["XDG_CONFIG_HOME"] = os.path.join(_home, ".config")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import mimo_selftest as S  # noqa: E402
from roomcorr_measure import Session  # noqa: E402
from roomcorr_paths import SESS_DIR  # noqa: E402


def wait_for(app, cond, timeout=180.0, what=""):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.time() - t0 > timeout:
            raise TimeoutError(what)


def main():
    fs = 48000
    sess = Session(os.path.join(SESS_DIR, "synthetic"))
    for i, c in enumerate("LR"):
        full = S.room_ir(fs, ((1.3, 1.0, 1.0), (3.9, 1.0, 1.0))[i], (2.6, 3.0, 1.15), seed=10 + i)
        sess.save(c, 1, np.concatenate([np.zeros(int(0.1 * fs)), full, np.zeros(int(0.3 * fs))]), fs, 60.0)
    try:
        import sounddevice  # noqa: F401
    except Exception:  # noqa: BLE001
        sd = types.ModuleType("sounddevice")
        sd.query_devices = lambda *x, **k: []
        sd.query_hostapis = lambda *x, **k: []
        sd.default = types.SimpleNamespace(device=(None, None), samplerate=fs)
        sd._terminate = sd._initialize = lambda: None
        sd.stop = lambda: None
        sys.modules["sounddevice"] = sd
    from PySide6.QtWidgets import QApplication
    import roomcorr_app as RA
    RA.MainWindow.start_audio = lambda self, *x, **k: None
    RA.MainWindow.save_cfg = lambda self: None
    app = QApplication.instance() or QApplication(sys.argv)
    w = RA.MainWindow()
    w.show()
    w.session = sess
    w.run_analysis()
    done = lambda: w.analysis is not None and w.design_result is not None and w.dworker is None \
        and not w.design_timer.isActive()  # noqa: E731
    wait_for(app, done, what="design")

    # ---- 「尚未套用」
    assert w.design_pending() == "none" and not w.top_pending.isHidden(), w.design_pending()
    w.export_current(quiet=True)
    app.processEvents()
    assert w.design_pending() is None and w.top_pending.isHidden(), "exported design must clear the note"
    w.update_setting("bass", 6.0, clear_points=True, preset="自訂")
    wait_for(app, lambda: done() and w.design_pending() == "diff", what="diff after target change")
    assert not w.top_pending.isHidden() and "尚未套用" in w.top_pending.text()
    w.set_preview(True)
    assert w.design_pending() == "preview" and "試聽" in w.top_pending.text()
    w.set_preview(False)
    assert w.design_pending() == "diff"
    w.update_setting("bass", 0.0, clear_points=True, preset="自訂")
    wait_for(app, done, what="redesign")
    w.export_current(quiet=True)
    app.processEvents()
    assert w.design_pending() is None, w.design_pending()
    assert w.top_pending.isHidden()

    # ---- watchdog, built-in engine
    w.check_audio()
    assert w.top_audio.isHidden(), "no engine running: no warning"
    eng = w.engine
    eng.stream = types.SimpleNamespace(active=True, stop=lambda: None, close=lambda: None)
    for k in range(4):                              # callbacks keep coming: fine
        eng.cb_count = k
        w.check_audio()
    assert w.top_audio.isHidden()
    for _ in range(3):                              # callbacks stop: stalled device
        w.check_audio()
    assert not w.top_audio.isHidden() and "中斷" in w.top_audio.text()
    eng.cb_count += 1
    w.check_audio()
    assert w.top_audio.isHidden(), "recovers when audio flows again"
    eng.stream.active = False                       # stream died
    w.check_audio()
    assert not w.top_audio.isHidden()
    eng.stream = None                               # intentional stop
    w.check_audio()
    assert w.top_audio.isHidden()

    # ---- watchdog, CamillaDSP-style engine (process exited by itself)
    fake = types.SimpleNamespace(proc=types.SimpleNamespace(poll=lambda: 1), running=False, stop=lambda: None,
                                 level_match=False, bypass_gain_db=lambda: 0.0)
    w.engine = fake
    w.check_audio()
    assert not w.top_audio.isHidden()
    fake.proc = None
    w.check_audio()
    assert w.top_audio.isHidden()
    w.engine = eng
    print("OK status notes")

    # ---- MIMO on/off in 進階設定 (same setting as the filter page's banner)
    import copy
    seen = []
    orig_um = w.update_many
    w.update_many = lambda d: (seen.append(dict(d)), orig_um(d))
    before = copy.deepcopy(w.cur)
    dlg = RA.AdvancedDialog(w)
    dlg.accept()                                    # untouched: settings stay exactly as they were
    diff = {k: (before.get(k), w.cur.get(k)) for k in set(before) | set(w.cur) if before.get(k) != w.cur.get(k)}
    assert not diff, diff
    assert w.cur["env_width"] == 1 / 6                # 2-decimal box must not store 0.17 when untouched
    dlg = RA.AdvancedDialog(w)
    dlg.envw.setValue(0.25)                         # a real change is still saved
    dlg.accept()
    assert w.cur["env_width"] == 0.25
    w.cur["env_width"] = 1 / 6
    assert seen[-1]["mimo"] is False
    fp = w.pages["filter"]
    dlg = RA.AdvancedDialog(w)
    assert not dlg.mimo_on.isChecked() and dlg.mimo_warn.isHidden()
    dlg.mimo_on.setChecked(True)
    dlg.accept()
    assert w.cur["mimo"] is True and fp.mimo.sw.isChecked()
    dlg = RA.AdvancedDialog(w)
    assert dlg.mimo_on.isChecked()
    dlg.mimo_sup.setValue(0)
    assert not dlg.mimo_warn.isHidden(), "strength 0 with MIMO on must warn"
    dlg.mimo_sup.setValue(100)
    dlg.mimo_on.setChecked(False)
    dlg.accept()
    assert w.cur["mimo"] is False and not fp.mimo.sw.isChecked()
    fp.mimo.sw.click()                              # the filter page's switch still works and the dialog follows it
    assert w.cur["mimo"] is True and RA.AdvancedDialog(w).mimo_on.isChecked()
    print("OK mimo switch")

    # ---- 目標曲線「確定」 (UI lock) and MSO following the whole target curve
    import roomcorr as R
    tp = w.pages["target"]
    assert not w.cur.get("target_locked") and not tp.curve.locked and tp.b_lock.text() == "確定目標曲線"
    tp.b_lock.click()
    assert w.cur["target_locked"] is True and tp.curve.locked and "已確定" in tp.b_lock.text()
    assert all(not r.isEnabled() for r in tp.radios.values())
    tp.b_lock.click()
    assert w.cur["target_locked"] is False and not tp.curve.locked and all(r.isEnabled() for r in tp.radios.values())
    bp = w.pages["bass"]
    from scipy.fft import rfftfreq
    ff = rfftfreq(1 << 12, 1 / 48000)
    for extra in (dict(preset="低頻增強", points=None), dict(preset="自訂", points=[[20, 6], [100, 6], [300, 0]]),
                  dict(preset="自訂", points=None, bass=4.0, knee=120.0)):
        w.cur.update(extra)
        assert np.allclose(bp.target_lift(ff), R.target_db(ff, RA.A.params_from_settings(w.cur)))
        assert np.mean(bp.target_lift(ff)[(ff > 25) & (ff < 60)]) > 2, extra
    print("OK target lock")


if __name__ == "__main__":
    main()
