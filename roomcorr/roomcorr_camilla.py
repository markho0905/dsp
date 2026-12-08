"""roomcorr_camilla.py - optional playback through CamillaDSP instead of the built-in Python convolver.

RoomCorr keeps doing measurement, analysis, design and export; CamillaDSP (a compiled convolution engine) does the
real-time part.  CamillaEngine has the same interface the app uses on roomcorr_engine.Engine:
configure / prepare / forget / select / start / stop / running / gain_db / ch_gain_db / level_match / bypass_gain_db.

How it works: every change (slot, bypass, preview, trims) writes the FIR paths of the selected profile as WAV files
plus one config file, then tells the running camilladsp to reload it (SIGHUP; no extra Python packages needed).
The config is written as JSON, which every YAML parser reads.

Routing (works for stereo, MIMO support paths and subwoofer outputs alike):
  input 2 ch -> mixer "expand" (one channel per FIR path, path gain) -> Conv per path -> mixer "collect"
  (sum the paths of each output) -> trims (master on every output, L / R balance on outputs 1 / 2)
Bypass: inputs straight to outputs 1 / 2, level-matched and delayed like the built-in engine."""
import hashlib
import json
import os
import re
import shutil
import signal as _signal
import subprocess
import threading

import numpy as np
from scipy.io import wavfile

from roomcorr_engine import Engine
from roomcorr_paths import APP_DIR

WORK_DIR = os.path.join(APP_DIR, "camilladsp")
CONFIG = os.path.join(WORK_DIR, "roomcorr.yml")
LOG = os.path.join(WORK_DIR, "camilladsp.log")
PIDFILE = os.path.join(WORK_DIR, "camilladsp.pid")
SEARCH = ("~/camilladsp/camilladsp", "~/camilladsp/bin/camilladsp", "~/Desktop/camilladsp/camilladsp",
          "~/Desktop/camilladsp", "~/Downloads/camilladsp", "~/.local/bin/camilladsp", "~/homebrew/bin/camilladsp",
          "/usr/local/bin/camilladsp", "/opt/homebrew/bin/camilladsp")
# compiled executables: Mach-O (thin / fat, either byte order) and ELF.  Scripts (#!...) are never run.
_MAGIC = (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce",
          b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\x7fELF")


def is_program(p):
    """True for a compiled executable file.  A launcher script (e.g. a .command that starts camilladsp itself)
    is rejected: running it with --version would start its own audio processes instead of answering."""
    if not p or not os.path.isfile(p) or not os.access(p, os.X_OK):
        return False
    try:
        with open(p, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return False
    return head in _MAGIC


def find_binary(hint=""):
    """Path of a camilladsp executable: the configured one, then PATH, then common download places."""
    for p in [hint] + [shutil.which("camilladsp") or ""] + [os.path.expanduser(s) for s in SEARCH]:
        if is_program(p):
            return p
    return None


def binary_version(path):
    """(major, minor, text) of `camilladsp --version`, e.g. (3, 0, 'CamillaDSP 3.0.1')."""
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
        txt = (out.stdout + out.stderr).strip()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"無法執行 CamillaDSP（{path}）：{e}") from e
    m = re.search(r"(\d+)\.(\d+)", txt)
    if not m:
        raise RuntimeError(f"看不懂 CamillaDSP 的版本：{txt[:80]}")
    return int(m.group(1)), int(m.group(2)), txt.splitlines()[0] if txt else ""


def _db(g):
    return float(20 * np.log10(max(abs(g), 1e-9)))


def build_config(prof, fs, block, n_out, in_dev, out_dev, wav_for, gain_db=0.0, ch_gain_db=(0.0, 0.0),
                 bypass_gain=1.0, bypass_delay=0, version=(3, 0), backend="CoreAudio"):
    """CamillaDSP config dict.  prof=None -> bypass.  wav_for(h) -> absolute path of a WAV holding FIR h."""
    major = version[0]
    dev = dict(samplerate=int(fs), chunksize=int(block), enable_rate_adjust=True,
               capture=dict(type=backend, channels=2, device=in_dev),
               playback=dict(type=backend, channels=int(n_out), device=out_dev))
    if backend == "File":                                   # used by the self-test only
        dev["capture"] = dict(type="RawFile", channels=2, filename=in_dev, format="FLOAT64LE" if major < 4 else "F64_LE")
        dev["playback"] = dict(type="File", channels=int(n_out), filename=out_dev,
                               format="FLOAT64LE" if major < 4 else "F64_LE")
        dev.pop("enable_rate_adjust")
    elif major >= 3:                                        # BlackHole and the DAC run on different clocks
        dev["resampler"] = dict(type="AsyncSinc", profile="Balanced")
        dev["capture_samplerate"] = int(fs)
    else:
        dev.update(enable_resampling=True, resampler_type="BalancedAsync", capture_samplerate=int(fs))

    def step(ch, names):
        return dict(type="Filter", channels=[ch], names=names) if major >= 3 else \
            dict(type="Filter", channel=ch, names=names)

    def src(ch, g=1.0):
        return dict(channel=int(ch), gain=_db(g), inverted=bool(g < 0))
    filters, mixers, pipe = {}, {}, []
    if prof is None:
        mixers["route"] = dict(channels={"in": 2, "out": int(n_out)},
                               mapping=[dict(dest=c, sources=[src(c, bypass_gain)]) for c in (0, 1)])
        pipe.append(dict(type="Mixer", name="route"))
        if bypass_delay > 0:
            unit_key = "delay_unit" if major >= 5 else "unit"          # v5: every time value names its unit
            filters["bypass_delay"] = dict(type="Delay", parameters={"delay": int(bypass_delay), unit_key: "samples"})
            pipe += [step(c, ["bypass_delay"]) for c in (0, 1)]
    else:
        paths = [(o["channel"], i, h, g) for o in prof.outputs for i, h, g in o["paths"]]
        mixers["expand"] = dict(channels={"in": 2, "out": len(paths)},
                                mapping=[dict(dest=k, sources=[src(i, g)]) for k, (_, i, _, g) in enumerate(paths)])
        outs = sorted({c for c, *_ in paths})
        mixers["collect"] = dict(channels={"in": len(paths), "out": int(n_out)},
                                 mapping=[dict(dest=c, sources=[src(k) for k, p in enumerate(paths) if p[0] == c])
                                          for c in outs])
        pipe.append(dict(type="Mixer", name="expand"))
        for k, (_, _, h, _) in enumerate(paths):
            filters[f"fir{k}"] = dict(type="Conv", parameters=dict(type="Wav", filename=wav_for(h)))
            pipe.append(step(k, [f"fir{k}"]))
        pipe.append(dict(type="Mixer", name="collect"))
    if gain_db:
        filters["master"] = dict(type="Gain", parameters=dict(gain=float(gain_db), inverted=False))
        pipe += [step(c, ["master"]) for c in range(int(n_out))]
    for c, g in enumerate(ch_gain_db[:2]):
        if g:
            filters[f"trim{c}"] = dict(type="Gain", parameters=dict(gain=float(g), inverted=False))
            pipe.append(step(c, [f"trim{c}"]))
    cfg = dict(devices=dev, mixers=mixers, pipeline=pipe)
    if filters:
        cfg["filters"] = filters
    return cfg


def stale_processes(config=None):
    """PIDs of camilladsp processes still running on RoomCorr's config file, e.g. left behind when a previous
    RoomCorr was killed without stopping its engine.  Such a copy keeps playing to the DAC with old settings
    (trims / slot changes seem to do nothing, or you hear an echo), so start() ends them first."""
    config = config or CONFIG
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return []
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit() and int(pid) != os.getpid() and "camilladsp" in cmd and cmd.rstrip().endswith(config):
            pids.append(int(pid))
    return pids


def kill_stale(config=None, wait=3.0):
    """End leftover camilladsp copies (see stale_processes).  Returns the PIDs that were asked to stop."""
    import time
    pids = stale_processes(config)
    for p in pids:
        try:
            os.kill(p, _signal.SIGTERM)
        except OSError:
            pass
    t0 = time.time()
    while pids and time.time() - t0 < wait and any(p in stale_processes(config) for p in pids):
        time.sleep(0.1)
    for p in stale_processes(config):
        if p in pids:
            try:
                os.kill(p, _signal.SIGKILL)
            except OSError:
                pass
    return pids


class CamillaEngine(Engine):
    """Drop-in replacement for Engine that runs CamillaDSP as a separate process."""

    kind = "camilladsp"

    def __init__(self, binary=""):
        self._ready = False
        super().__init__()
        self.binary = binary
        self.proc = None
        self.in_name = self.out_name = ""
        self.version = None
        self._gain, self._chg = 0.0, [0.0, 0.0]
        self._timer = None
        self._lock = threading.Lock()
        self._files_now, self._files_prev = set(), set()
        self.last_error = ""
        self._ready = True

    # trims trigger a (debounced) reload while running
    @property
    def gain_db(self):
        return self._gain

    @gain_db.setter
    def gain_db(self, v):
        self._gain = float(v)
        self._changed()

    @property
    def ch_gain_db(self):
        return list(self._chg)

    @ch_gain_db.setter
    def ch_gain_db(self, v):
        self._chg = [float(x) for x in list(v)[:2]]
        self._changed()

    def configure(self, fs, block, n_out=2):
        self.fs, self.B, self.n_out = fs, block, max(2, n_out)

    def prepare(self, prof):
        pass

    def forget(self, prof):
        pass

    def select(self, prof, ref=None):
        if prof is not None:
            self._ref = prof
        elif ref is not None:
            self._ref = ref
        self._want = self._cur = prof
        self._changed()

    def bypass_delay(self):
        return int(max(getattr(self._ref, "latency", 0), 0)) if self._ref is not None else 0

    # ---- files
    def _wav_for(self, h):
        h = np.asarray(h, np.float32)
        name = hashlib.sha1(h.tobytes()).hexdigest()[:16] + ".wav"
        path = os.path.join(WORK_DIR, name)
        if not os.path.exists(path):
            wavfile.write(path, int(self.fs), h)
        self._files_now.add(path)
        return path

    def write_config(self):
        os.makedirs(WORK_DIR, exist_ok=True)
        if self.version is None:
            b = find_binary(self.binary)
            self.version = binary_version(b)[:2] if b else (3, 0)
        self._files_prev, self._files_now = self._files_now, set()
        cfg = build_config(self._cur, self.fs, self.B, self.n_out, self.in_name, self.out_name, self._wav_for,
                           self._gain, self._chg, self.bypass_gain(), self.bypass_delay(), self.version)
        tmp = CONFIG + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(cfg, fh, indent=1, ensure_ascii=False)
        os.replace(tmp, CONFIG)
        keep = self._files_now | self._files_prev          # the running engine may still read the previous ones
        for f in os.listdir(WORK_DIR):
            p = os.path.join(WORK_DIR, f)
            if f.endswith(".wav") and p not in keep:
                try:
                    os.remove(p)
                except OSError:
                    pass
        return cfg

    # ---- process
    def _changed(self):
        if not getattr(self, "_ready", False) or not self.running:
            return
        with self._lock:                                   # debounce slider drags
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(0.15, self._reload)
            self._timer.daemon = True
            self._timer.start()

    def _reload(self):
        try:
            self.write_config()
            if self.running:
                os.kill(self.proc.pid, _signal.SIGHUP)
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)

    def start(self, in_dev, out_dev):
        import sounddevice as sd
        self.stop()
        b = find_binary(self.binary)
        if not b:
            raise RuntimeError("找不到 CamillaDSP 程式。請到 https://github.com/HEnquist/camilladsp/releases 下載 macOS 版，"
                               "解壓縮後在「輸出裝置」設定裡指定 camilladsp 的位置。")
        self.binary = b
        self.stale_killed = kill_stale()                   # a leftover copy would keep playing with old settings
        self.version = binary_version(b)[:2]
        self.in_name = in_dev if isinstance(in_dev, str) else sd.query_devices(in_dev)["name"]
        self.out_name = out_dev if isinstance(out_dev, str) else sd.query_devices(out_dev)["name"]
        self.write_config()
        try:
            chk = subprocess.run([b, "--check", CONFIG], capture_output=True, text=True, timeout=30)
        except PermissionError as e:
            raise RuntimeError("macOS 不允許執行 camilladsp：到「系統設定 → 隱私權與安全性」按「仍要打開」，"
                               "或在終端機執行  xattr -d com.apple.quarantine " + b) from e
        if chk.returncode < 0:                             # killed by macOS Gatekeeper (unsigned download)
            raise RuntimeError("macOS 擋下了 camilladsp：到「系統設定 → 隱私權與安全性」按「仍要打開」，"
                               "或在終端機執行  xattr -d com.apple.quarantine " + b)
        if chk.returncode != 0:
            raise RuntimeError("CamillaDSP 不接受產生的設定檔：\n" + (chk.stdout + chk.stderr).strip()[-600:])
        log = open(LOG, "w")
        self.proc = subprocess.Popen([b, "-l", "warn", CONFIG], stdout=log, stderr=subprocess.STDOUT)
        try:
            with open(PIDFILE, "w") as fh:
                fh.write(str(self.proc.pid))
        except OSError:
            pass
        try:
            self.proc.wait(timeout=1.5)                    # exits at once on a device error
        except subprocess.TimeoutExpired:
            return
        log.close()
        raise RuntimeError("CamillaDSP 啟動失敗：\n" + open(LOG).read()[-600:])

    def stop(self):
        if self._timer is not None:
            self._timer.cancel()
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                try:
                    self.proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            self.proc = None
            try:
                os.remove(PIDFILE)
            except OSError:
                pass

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None
