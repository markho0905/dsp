"""CamillaDSP playback: config structure, and (when a camilladsp binary is available, e.g. CAMILLADSP=/path)
an end-to-end check that CamillaDSP's output equals the built-in engine's convolution of the same profile."""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roomcorr_camilla as C  # noqa: E402
from roomcorr_engine import Profile  # noqa: E402

FS = 48000


def _profile(subs=False):
    rng = np.random.default_rng(1)
    hL = rng.standard_normal(2048) * np.exp(-np.arange(2048) / 300)
    hR = rng.standard_normal(2048) * np.exp(-np.arange(2048) / 300)
    hx = rng.standard_normal(1024) * np.exp(-np.arange(1024) / 100) * 0.3
    outs = [dict(name="L", channel=0, paths=[(0, hL, 1.0), (1, hx, -0.5)]),
            dict(name="R", channel=1, paths=[(1, hR, 0.8)])]
    if subs:
        outs.append(dict(name="S1", channel=2, paths=[(0, hx, 0.5), (1, hx, 0.5)]))
    return Profile("t", None, None, FS, outputs=outs)


def test_config_routing_and_versions():
    p = _profile(subs=True)
    files = []
    for ver in ((2, 0), (3, 0), (5, 0)):
        cfg = C.build_config(p, FS, 1024, 3, "BlackHole 2ch", "DAC", lambda h: files.append(h) or f"/x{len(files)}.wav",
                             gain_db=-2.0, ch_gain_db=(-3.0, 0.0), version=ver)
        assert cfg["mixers"]["expand"]["channels"] == {"in": 2, "out": 5}
        assert cfg["mixers"]["collect"]["channels"] == {"in": 5, "out": 3}
        # output L sums its two paths; the -0.5 path is inverted at -6 dB
        m = cfg["mixers"]["expand"]["mapping"][1]["sources"][0]
        assert m["channel"] == 1 and m["inverted"] and abs(m["gain"] + 6.0206) < 1e-3
        steps = [s for s in cfg["pipeline"] if s["type"] == "Filter"]
        key = "channels" if ver[0] >= 3 else "channel"
        assert all(key in s for s in steps)
        assert "master" in cfg["filters"] and "trim0" in cfg["filters"] and "trim1" not in cfg["filters"]
    by = C.build_config(None, FS, 1024, 2, "a", "b", None, bypass_gain=0.5, bypass_delay=1440, version=(5, 0))
    assert by["filters"]["bypass_delay"]["parameters"] == {"delay": 1440, "delay_unit": "samples"}
    by3 = C.build_config(None, FS, 1024, 2, "a", "b", None, bypass_delay=1440, version=(3, 0))
    assert by3["filters"]["bypass_delay"]["parameters"]["unit"] == "samples"


def _binary():
    return C.find_binary(os.environ.get("CAMILLADSP", ""))


@pytest.mark.skipif(_binary() is None, reason="no camilladsp binary")
def test_end_to_end_matches_builtin_convolution():
    import json
    b = _binary()
    ver = C.binary_version(b)[:2]
    p = _profile(subs=True)
    rng = np.random.default_rng(2)
    n = FS // 2
    x = rng.standard_normal((n, 2)) * 0.05
    with tempfile.TemporaryDirectory() as d:
        k = [0]

        def wav_for(h):
            from scipy.io import wavfile
            k[0] += 1
            path = os.path.join(d, f"f{k[0]}.wav")
            wavfile.write(path, FS, np.asarray(h, np.float32))
            return path
        inp, out = os.path.join(d, "in.raw"), os.path.join(d, "out.raw")
        np.concatenate([x, np.zeros((FS // 4, 2))]).astype("<f8").tofile(inp)
        cfg = C.build_config(p, FS, 1024, 3, inp, out, wav_for, gain_db=-2.0, ch_gain_db=(-3.0, 1.5),
                             version=ver, backend="File")
        cp = os.path.join(d, "c.yml")
        json.dump(cfg, open(cp, "w"))
        chk = subprocess.run([b, "--check", cp], capture_output=True, text=True)
        assert chk.returncode == 0, chk.stdout + chk.stderr
        r = subprocess.run([b, cp], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        y = np.fromfile(out, "<f8").reshape(-1, 3)
    g = 10 ** (-2.0 / 20)
    trims = [10 ** (-3.0 / 20), 10 ** (1.5 / 20), 1.0]
    for o in p.outputs:
        c = o["channel"]
        ref = sum(fftconvolve(x[:, i], np.asarray(h, np.float32).astype(float) * gn)[:n] for i, h, gn in o["paths"])
        ref = ref * g * trims[c]
        err = 20 * np.log10(np.linalg.norm(y[:n, c] - ref) / np.linalg.norm(ref))
        assert err < -100, (c, err)


@pytest.mark.skipif(_binary() is None, reason="no camilladsp binary")
def test_end_to_end_bypass_delay_and_level():
    import json
    b = _binary()
    ver = C.binary_version(b)[:2]
    rng = np.random.default_rng(3)
    n = FS // 4
    x = rng.standard_normal((n, 2)) * 0.05
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in.raw"), os.path.join(d, "out.raw")
        np.concatenate([x, np.zeros((FS // 4, 2))]).astype("<f8").tofile(inp)
        cfg = C.build_config(None, FS, 1024, 2, inp, out, None, bypass_gain=0.5, bypass_delay=1440,
                             ch_gain_db=(0.0, -6.0), version=ver, backend="File")
        cp = os.path.join(d, "c.yml")
        json.dump(cfg, open(cp, "w"))
        r = subprocess.run([b, cp], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        y = np.fromfile(out, "<f8").reshape(-1, 2)
    for c, t in ((0, 1.0), (1, 10 ** (-6 / 20))):
        ref = 0.5 * t * x[:, c]
        assert np.allclose(y[1440:1440 + n, c], ref, atol=1e-9)
        assert np.allclose(y[:1440, c], 0.0)


def test_search_includes_local_bin():
    import importlib
    assert "~/.local/bin/camilladsp" in importlib.reload(C).SEARCH


def test_launcher_script_is_never_used(tmp_path, monkeypatch):
    """A .command / shell script next to camilladsp must not be mistaken for the program (running it with
    --version would start its own audio chain).  A real executable found elsewhere is used instead."""
    script = tmp_path / "啟動controller模式.command"
    script.write_text("#!/bin/bash\nsleep 100\n")
    script.chmod(0o755)
    assert not C.is_program(str(script))
    assert not C.is_program(str(tmp_path))
    real = tmp_path / "bin" / "camilladsp"
    real.parent.mkdir()
    real.write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 64)   # Mach-O 64-bit header
    real.chmod(0o755)
    monkeypatch.setattr(C, "SEARCH", (str(real),))
    monkeypatch.setattr(C.shutil, "which", lambda _n: None)
    assert C.is_program(str(real))
    assert C.find_binary(str(script)) == str(real)


def test_leftover_camilladsp_is_stopped(tmp_path):
    """A camilladsp left running on RoomCorr's config (its RoomCorr was killed) is found and ended by start()."""
    import subprocess as sp
    import time
    cfg = str(tmp_path / "roomcorr.yml")
    p = sp.Popen([sys.executable, "-c", "import time; time.sleep(60)", "camilladsp", cfg])
    try:
        time.sleep(0.3)
        assert p.pid in C.stale_processes(cfg)
        assert C.stale_processes(str(tmp_path / "other.yml")) == []
        assert p.pid in C.kill_stale(cfg)
        assert p.wait(timeout=5) is not None and C.stale_processes(cfg) == []
    finally:
        if p.poll() is None:
            p.kill()
