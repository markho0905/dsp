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


if __name__ == "__main__":
    main()
