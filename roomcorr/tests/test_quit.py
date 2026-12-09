"""結束程式時若還有計算在跑，不能中止（Aborted）；設定要寫入。"""
import os
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.parametrize("mode", ["long", "short", "none"])
def test_quit_while_computing(tmp_path, mode):
    pytest.importorskip("PySide6")
    out = str(tmp_path / "ini.txt")
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, "quit_check.py"), mode, out], capture_output=True,
                       text=True, timeout=120, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    took = time.time() - t0
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert "Destroyed while thread" not in r.stderr and "Aborted" not in r.stderr
    ini = open(open(out).read()).read()
    assert "saved" in ini                                  # settings reached the disk
    if mode == "long":
        assert took < 7.0, took                            # does not wait for the 8 s computation to finish
