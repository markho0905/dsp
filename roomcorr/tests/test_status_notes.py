"""「尚未套用」 note + playback watchdog + MIMO switch in 進階設定 through the real MainWindow (off-screen, isolated HOME)."""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_status_notes():
    pytest.importorskip("PySide6")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, os.path.join(HERE, "status_notes_check.py")], capture_output=True,
                       text=True, timeout=600, env=env)
    assert r.returncode == 0 and "OK status notes" in r.stdout and "OK mimo switch" in r.stdout and "OK target lock" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
