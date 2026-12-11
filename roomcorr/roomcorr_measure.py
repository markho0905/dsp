"""roomcorr_measure.py - measurement session storage and sweep playback."""
import glob
import json
import os
import time

import numpy as np

import roomcorr as R

POSITIONS = [(1, "中央（聆聽位置）"), (2, "左側 30 cm"), (3, "右側 30 cm")]
KINDS = [("L", "左喇叭"), ("R", "右喇叭"), ("LR", "雙聲道")]


def kinds_for(n_subs):
    return KINDS + [(f"S{i}", f"低音砲 {i}") for i in range(1, n_subs + 1)]


def positions_for(n):
    return POSITIONS + [(i, f"位置 {i}（聆聽區內自訂）") for i in range(4, n + 1)]


def tasks_for(n_subs, n_pos, n_main=3):
    """(kind, pos) in measuring order.  Mains: L, R and L+R at positions 1-3, plus L and R at the extra positions
    4..n_main (more positions make the multi-position / MIMO / modal designs more robust); subs at 1..n_pos."""
    out = []
    n_all = max(3, n_main, n_pos if n_subs else 0)
    for pos, _ in positions_for(n_all):
        if pos <= 3:
            out += [(k, pos) for k, _ in KINDS]
        elif pos <= n_main:
            out += [("L", pos), ("R", pos)]
        out += [(f"S{i}", pos) for i in range(1, n_subs + 1) if pos <= n_pos]
    return out


LAST_SWEEP = {}          # added: what the robust averaging did on the last run_sweep (for the status line)


def run_sweep(fs, mic_dev, mic_ch, out_dev, out_chs, dur, level_db, repeats=1,
              f1=15.0, f2=20000.0, tail=1.5, robust=False):
    """Play a log sweep on out_chs (1-based) and record the mic.
    Returns (full_ir, mic_peak_dBFS, snr_dB).  full_ir keeps absolute timing (constant device latency)."""
    import sounddevice as sd
    f2 = min(f2, 0.45 * fs)
    sweep = R.log_sweep(fs, dur, f1, f2) * 10 ** (level_db / 20)
    play = np.concatenate([np.zeros(int(0.3 * fs)), sweep, np.zeros(int(tail * fs))]).astype(np.float32)
    data = np.tile(play[:, None], (1, len(out_chs)))
    fulls, peaks = [], []
    for _ in range(repeats):
        rec = sd.playrec(data, samplerate=fs, input_mapping=[mic_ch], output_mapping=list(out_chs),
                         device=(mic_dev, out_dev), blocking=True)
        mic = rec[:, 0].astype(float)
        peaks.append(np.abs(mic).max())
        fulls.append(R.deconvolve(mic, sweep))
    if robust and len(fulls) > 1:            # added: sub-sample alignment + outlier rejection
        full, info = robust_average(fulls, fs)
        LAST_SWEEP.clear()
        LAST_SWEEP.update(info)
        p0 = int(np.argmax(np.abs(full[:len(full) // 2])))
        seg = full[p0 + int(1.1 * fs): p0 + int(1.45 * fs)]
        snr = 20 * np.log10(abs(full[p0]) / (seg.std() + 1e-15)) if len(seg) > 100 else float("nan")
        return full, 20 * np.log10(max(peaks) + 1e-12), float(snr)
    p0 = int(np.argmax(np.abs(fulls[0][:len(fulls[0]) // 2])))
    acc = fulls[0].copy()
    for x in fulls[1:]:                      # align repeats on their main peak before averaging
        p = int(np.argmax(np.abs(x[:len(x) // 2])))
        acc += np.roll(x, p0 - p)
    full = acc / len(fulls)
    seg = full[p0 + int(1.1 * fs): p0 + int(1.45 * fs)]
    snr = 20 * np.log10(abs(full[p0]) / (seg.std() + 1e-15)) if len(seg) > 100 else float("nan")
    return full, 20 * np.log10(max(peaks) + 1e-12), float(snr)


def _frac_peak(x, p):
    if p <= 0 or p >= len(x) - 1:
        return 0.0
    a, b, c = abs(x[p - 1]), abs(x[p]), abs(x[p + 1])
    den = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den else 0.0


def robust_average(fulls, fs, f_lo=30.0, f_hi=10000.0):
    """Average repeated sweeps (deconvolved full IRs) after aligning each to the first with sub-sample precision
    (32x up-sampled cross-correlation of the direct sound + frequency-domain fractional shift), rejecting repeats whose 1/3-octave magnitude differs from
    the others (noise burst, someone moving): >= 3 repeats -> drop those more than 2.5x the median deviation
    (and > 1 dB); 2 repeats that differ by more than 1.5 dB -> keep the one with the lower noise tail.
    Returns (full_ir, info{n, used, rejected, dev_db, shift})."""
    from scipy.fft import irfft, rfft, rfftfreq
    n = len(fulls[0])
    nf = 1 << int(np.ceil(np.log2(n)))
    f = rfftfreq(nf, 1 / fs)
    half = n // 2
    p0 = int(np.argmax(np.abs(fulls[0][:half])))
    a0, a1 = int(0.002 * fs), int(0.010 * fs)
    ref = R.crop(fulls[0], p0 - a0, a0 + a1)
    up, m = 32, 1 << int(np.ceil(np.log2(4 * (a0 + a1))))
    al, shifts = [], []
    for x in fulls:
        p = int(np.argmax(np.abs(x[:half])))
        seg = R.crop(x, p - a0, a0 + a1)
        # fractional lag: 32x up-sampled cross-correlation of the direct-sound segments
        cc = irfft(rfft(ref, m) * np.conj(rfft(seg, m)), m * up)
        k = int(np.argmax(cc))
        lag = (k if k < m * up // 2 else k - m * up) / up
        d = (p0 - p) + lag
        shifts.append(d)
        al.append(irfft(rfft(x, nf) * np.exp(-2j * np.pi * f * d / fs), nf)[:n])
    # 1/3-octave magnitude of each aligned repeat, 0.5 s after the peak
    seg = [y[max(p0 - int(0.005 * fs), 0): p0 + int(0.5 * fs)] for y in al]
    m = len(seg[0])
    mf = 1 << int(np.ceil(np.log2(m)))
    ff = rfftfreq(mf, 1 / fs)
    band = (ff >= f_lo) & (ff <= f_hi)
    mags = np.array([10 * np.log10(R.oct_smooth(np.abs(rfft(sg, mf)) ** 2, 1 / 3) + 1e-20)[band] for sg in seg])
    med = np.median(mags, axis=0)
    dev = np.sqrt(np.mean((mags - med) ** 2, axis=1))
    keep = list(range(len(al)))
    if len(al) >= 3:
        lim = max(1.0, 2.5 * float(np.median(dev)))
        keep = [i for i in keep if dev[i] <= lim] or keep
    elif float(np.sqrt(np.mean((mags[0] - mags[1]) ** 2))) > 1.5:
        # the response is the same in both, noise only adds energy: keep the one with less energy after the peak
        en = [float(np.sum(sg[int(0.005 * fs):] ** 2)) for sg in seg]
        keep = [int(np.argmin(en))]
    full = np.mean([al[i] for i in keep], axis=0)
    return full, dict(n=len(al), used=len(keep), rejected=[i + 1 for i in range(len(al)) if i not in keep],
                      dev_db=[float(v) for v in dev], shift=[float(v) for v in shifts])


def level_check(fs, mic_dev, mic_ch, out_dev, out_chs, level_db):
    """Short sweep; returns mic peak in dBFS."""
    import sounddevice as sd
    sweep = R.log_sweep(fs, 2.0, 40, 12000) * 10 ** (level_db / 20)
    play = np.concatenate([np.zeros(int(0.2 * fs)), sweep, np.zeros(int(0.3 * fs))]).astype(np.float32)
    data = np.tile(play[:, None], (1, len(out_chs)))
    rec = sd.playrec(data, samplerate=fs, input_mapping=[mic_ch], output_mapping=list(out_chs),
                     device=(mic_dev, out_dev), blocking=True)
    return 20 * np.log10(np.abs(rec).max() + 1e-12)


class Session:
    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, "meas"), exist_ok=True)
        os.makedirs(os.path.join(root, "both"), exist_ok=True)
        self.meta_path = os.path.join(root, "session.json")
        if os.path.exists(self.meta_path):
            try:
                self.meta = json.load(open(self.meta_path))
            except Exception:  # noqa: BLE001
                self.meta = {}
            self.meta.setdefault("anchors", {})
            self.meta.setdefault("snr", {})
            self.meta.setdefault("fs", None)
            self.meta.setdefault("created", time.strftime("%Y-%m-%d %H:%M"))
        else:
            self.meta = {"anchors": {}, "snr": {}, "fs": None, "created": time.strftime("%Y-%m-%d %H:%M")}
            self._save_meta()

    def _save_meta(self):
        json.dump(self.meta, open(self.meta_path, "w"), indent=1)

    @property
    def name(self):
        return os.path.basename(self.root)

    def path(self, kind, pos):
        return os.path.join(self.root, "both" if kind == "LR" else "meas", f"{kind}_{pos:02d}.npz")

    def has(self, kind, pos):
        return os.path.exists(self.path(kind, pos))

    def snr(self, kind, pos):
        return self.meta["snr"].get(f"{kind}{pos}")

    def save(self, kind, pos, full, fs, snr, ir_len=1.0):
        key = str(pos)
        if key not in self.meta["anchors"]:     # first measurement at this position sets the common time origin
            pk = int(np.argmax(np.abs(full[:len(full) // 2])))
            self.meta["anchors"][key] = pk - int(0.010 * fs)
        ir = R.crop(full, self.meta["anchors"][key], int(ir_len * fs))
        np.savez(self.path(kind, pos), ir=ir, fs=fs, ref=False)
        self.meta["snr"][f"{kind}{pos}"] = snr
        self.meta["fs"] = int(fs)
        self._save_meta()

    def recorded_rate(self):
        """Sample rate of the measurements already in this session (None when it has none).  Every file of a session
        must share one rate: the time anchors are kept in samples and load() returns a single fs."""
        files = sorted(glob.glob(os.path.join(self.root, "meas", "*_*.npz"))
                       + glob.glob(os.path.join(self.root, "both", "LR_*.npz")))
        if not files:
            return None
        if self.meta.get("fs"):
            return int(self.meta["fs"])
        return int(np.load(files[0])["fs"])

    def delete(self, kind, pos):
        if self.has(kind, pos):
            os.remove(self.path(kind, pos))
        if not any(os.path.exists(os.path.join(self.root, d, f"{k}_{pos:02d}.npz"))
                   for d in ("meas", "both") for k in ("L", "R", "LR", "S1", "S2", "S3", "S4")):
            self.meta["anchors"].pop(str(pos), None)
            self._save_meta()

    def load(self):
        meas = {"L": {}, "R": {}}
        both = {}
        fs = self.meta.get("fs")
        for p in sorted(glob.glob(os.path.join(self.root, "meas", "*_*.npz"))):
            kind, pos = os.path.basename(p)[:-4].rsplit("_", 1)
            z = np.load(p)
            meas.setdefault(kind, {})[int(pos)] = z["ir"].astype(float)
            fs = int(z["fs"])
        for p in sorted(glob.glob(os.path.join(self.root, "both", "LR_*.npz"))):
            z = np.load(p)
            both[int(os.path.basename(p)[:-4].split("_")[1])] = z["ir"].astype(float)
        return meas, both, fs


def safe_name(text, fallback=""):
    """A user-typed name made safe as a file / folder name (keeps Chinese, spaces, - and _)."""
    t = (text or "").strip()
    for ch in '/\\:*?"<>|\n\r\t':
        t = t.replace(ch, "_")
    t = t.lstrip(". ").rstrip(". ")[:80]
    return t or fallback


def unique_dir(parent, name):
    """parent/name, or parent/name-2, -3 ... if it already exists."""
    path, i = os.path.join(parent, name), 2
    while os.path.exists(path):
        path, i = os.path.join(parent, f"{name}-{i}"), i + 1
    return path


def list_sessions(sess_dir):
    if not os.path.isdir(sess_dir):
        return []
    return sorted([d for d in os.listdir(sess_dir) if os.path.isdir(os.path.join(sess_dir, d))], reverse=True)
