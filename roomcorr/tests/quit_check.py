"""Run by test_quit.py: quitting while a Worker is still computing must not abort the process."""
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from PySide6.QtCore import QSettings, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from scipy import optimize  # noqa: E402

from roomcorr_tabs import Worker, exit_after_quit  # noqa: E402

mode, out = sys.argv[1], sys.argv[2]
app = QApplication([])
cfg = QSettings(os.path.join(tempfile.mkdtemp(), "t.ini"), QSettings.IniFormat)


def busy(prog):
    t0 = time.time()
    while time.time() - t0 < (8.0 if mode == "long" else 0.3):
        optimize.minimize(lambda x: float(np.sum((x - 1) ** 2)), np.zeros(40), method="Nelder-Mead",
                          options=dict(maxiter=1500))
    return 1


if mode != "none":
    Worker(busy).start()


def quit_():
    cfg.setValue("k", "saved")
    with open(out, "w") as fh:
        fh.write(cfg.fileName())
    app.quit()


QTimer.singleShot(500, quit_)
rc = app.exec()
t0 = time.time()
print("exec returned", flush=True)
exit_after_quit(rc, sync=cfg.sync)
