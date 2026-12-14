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


# ---------------------------------------------------------------- added: acoustic timing reference + clock-drift fix
# A USB measurement microphone (e.g. miniDSP UMIK-1) and the DAC run on separate clocks: the latency between them is not
# the same from one sweep to the next, and the two sample rates differ by tens of ppm.  With the option on, run_sweep
# plays a short chirp ("timing marker") from one fixed speaker before and after the sweep.  The two markers in the
# recording give the latency (-> every measurement shares one time origin, so L, R and L+R line up) and the clock ratio
# (-> the recording is re-sampled onto the DAC's clock before deconvolution).  Option off = original code path.

LAST_TIMING = {}         # added: what the timing reference measured on the last run_sweep (latency, drift, confidence)
TIMING_OFFSET_S = 0.1    # direct sound of the timing-reference speaker lands about here in the full IR
MARKER_GAP_S = 0.7       # silence between marker A and the sweep (room decay of the marker)


def timing_marker(fs, dur=0.2, f1=5000.0, f2=20000.0):
    """Short log chirp used as the acoustic timing marker (5-20 kHz like REW's acoustic timing reference: only the
    tweeter of the reference speaker plays it, so room modes and the woofer's group delay do not move it)."""
    return R.log_sweep(fs, dur, f1, min(f2, 0.45 * fs), fade=0.005)


def timed_layout(fs, sweep, marker, tail):
    """Sample positions of marker A, the sweep and marker B in the played buffer."""
    a0 = int(0.3 * fs)
    s0 = a0 + len(marker) + int(MARKER_GAP_S * fs)
    b0 = s0 + len(sweep) + int(tail * fs)
    end = b0 + len(marker) + int(1.0 * fs)          # room for up to ~0.9 s of output latency
    return a0, s0, b0, end


def _find_marker(mic, marker, lo, hi, first_db=6.0):
    """Arrival of the marker in mic[lo:hi] (fractional sample of the marker's start) and the matched-filter
    peak-to-median ratio in dB.  The arrival is the FIRST envelope peak within first_db of the largest one, not the
    largest itself: a reflection can be as strong as the direct sound at 5-20 kHz, and taking the largest peak would
    then jump between the two from one marker / one sweep to the next."""
    from scipy.signal import fftconvolve, find_peaks, hilbert
    lo, hi = max(int(lo), 0), min(int(hi), len(mic))
    if hi - lo < len(marker) + 16:
        return None, 0.0
    c = fftconvolve(mic[lo:hi], marker[::-1], mode="full")
    env = np.abs(hilbert(c))
    big = float(env.max())
    pk, _ = find_peaks(env, height=big * 10 ** (-first_db / 20))
    k = int(pk[0]) if len(pk) else int(np.argmax(env))
    frac = 0.0
    if 0 < k < len(env) - 1:
        a, b, d = env[k - 1], env[k], env[k + 1]
        den = a - 2 * b + d
        frac = float(np.clip(0.5 * (a - d) / den, -0.5, 0.5)) if den else 0.0
    conf = 20 * np.log10(big / (np.median(env) + 1e-30))
    return lo + k + frac - (len(marker) - 1), float(conf)


def _segment_lag(x, a, b, n, up=32):
    """Fractional lag of x[b:b+n] relative to x[a:a+n] (up-sampled cross-correlation).  Used for the clock ratio: both
    segments are the same marker over the same acoustic path, so reflections cannot make them disagree."""
    from scipy.fft import irfft, rfft
    m = 1 << int(np.ceil(np.log2(2 * n)))
    sa, sb = R.crop(x, int(a), n), R.crop(x, int(b), n)
    cc = irfft(np.conj(rfft(sa, m)) * rfft(sb, m), m * up)
    k = int(np.argmax(cc))
    return (int(b) - int(a)) + (k if k < m * up // 2 else k - m * up) / up


def _warp(x, t, half=32):
    """x evaluated at fractional sample positions t (windowed-sinc interpolation; outside x -> 0)."""
    out = np.zeros(len(t))
    k = np.arange(-half + 1, half + 1)
    win = lambda u: 0.5 + 0.5 * np.cos(np.pi * u / half)     # noqa: E731
    for i0 in range(0, len(t), 65536):
        tt = t[i0:i0 + 65536]
        base = np.floor(tt).astype(np.int64)
        idx = base[:, None] + k[None, :]
        u = tt[:, None] - idx
        w = np.sinc(u) * win(np.clip(u, -half, half))
        ok = (idx >= 0) & (idx < len(x))
        out[i0:i0 + 65536] = np.sum(np.where(ok, x[np.clip(idx, 0, len(x) - 1)], 0.0) * w, axis=1)
    return out


def timed_align(mic, fs, layout, marker, max_ppm=1000.0):
    """Find markers A and B in the recording; return (mic re-sampled onto the played timeline, with the latency and
    propagation delay of the reference speaker removed, info).  Only the part run_sweep_timed deconvolves
    (TIMING_OFFSET_S before the sweep .. marker B) is re-sampled; the rest of y is zero.  If the markers are not found reliably the
    recording is returned unchanged with info['ok'] = False."""
    a0, s0, b0, _ = layout
    # the log sweep is far below 5 kHz for its first seconds, so the window can safely reach into it
    ta, ca = _find_marker(mic, marker, 0, a0 + len(marker) + int(1.5 * fs))
    info = dict(ok=False, latency_ms=None, drift_ppm=None, conf_db=None)
    if ta is None:
        return mic, info
    exp_b = ta + (b0 - a0)
    tb, cb = _find_marker(mic, marker, exp_b - int(0.05 * fs), exp_b + len(marker) + int(0.05 * fs))
    if tb is None:
        return mic, info
    # clock ratio from the recorded marker A vs marker B themselves (marker + 50 ms of its room response)
    n_seg = len(marker) + int(0.05 * fs)
    st = int(np.floor(ta)) - int(0.005 * fs)
    r = _segment_lag(mic, st, st + int(round(tb - ta)), n_seg) / (b0 - a0)
    info.update(latency_ms=float((ta - a0) * 1e3 / fs), drift_ppm=float((r - 1) * 1e6), conf_db=float(min(ca, cb)))
    if abs(r - 1) * 1e6 > max_ppm or min(ca, cb) < 20:
        return mic, info
    y = np.zeros(len(mic))
    lo_n, hi_n = max(s0 - int((TIMING_OFFSET_S + 0.05) * fs), 0), min(b0, len(mic))
    n = np.arange(lo_n, hi_n, dtype=float)
    y[lo_n:hi_n] = _warp(mic, ta + (n - a0) * r)   # y[n] = what the mic heard when the DAC played sample n
    info["ok"] = True
    return y, info


def band_arrival_spread(full, fs, bands=(500, 1000, 2000, 4000, 8000)):
    """Spread (ms) of the direct-sound arrival over octave bands.  A log sweep maps time to frequency, so samples lost
    or inserted part-way through the recording move every band above that point: the bands then disagree.
    Reference: REW (acoustic timing reference, same room / UMIK-1) 0.19 ms; RoomCorr 2026-11-08: 0.9-12.8 ms."""
    from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt
    x = np.asarray(full, float)[:len(full) // 2]
    t = []
    for fc in bands:
        if fc * 1.414 >= 0.45 * fs:
            continue
        y = sosfiltfilt(butter(4, [fc / 1.414, fc * 1.414], "bp", fs=fs, output="sos"), x)
        e = np.abs(hilbert(y))
        pk, _ = find_peaks(e, height=e.max() * 10 ** (-6 / 20))
        t.append((pk[0] if len(pk) else int(np.argmax(e))) / fs * 1e3)
    return float(np.ptp(t)) if len(t) > 1 else 0.0


def ir_quality(full, fs):
    """Is there a clear direct sound?  2-8 kHz energy envelope: direct-sound peak vs the mean of 1-30 ms after it, and
    vs the 2-20 ms before it.  Reference (same room, UMIK-1, REW with acoustic timing reference): 24 dB / 80 dB; the
    smeared RoomCorr measurements of 2026-11-08: 13-16 dB / 10-47 dB."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    x = np.asarray(full, float)[:len(full) // 2]
    y = sosfiltfilt(butter(4, [2000, min(8000, 0.45 * fs)], "bp", fs=fs, output="sos"), x)
    e = np.abs(hilbert(y)) ** 2
    p = int(np.argmax(e))
    post = e[p + int(0.001 * fs): p + int(0.030 * fs)]
    pre = e[max(p - int(0.020 * fs), 0): max(p - int(0.002 * fs), 0)]
    d_early = 10 * np.log10(e[p] / (post.mean() + 1e-30)) if len(post) else float("nan")
    d_pre = 10 * np.log10(e[p] / (pre.mean() + 1e-30)) if len(pre) > int(0.005 * fs) else float("nan")
    spread = band_arrival_spread(full, fs)
    ok = d_early >= 18 and not (d_pre == d_pre and d_pre < 30) and spread <= 0.5
    return dict(direct_early_db=float(d_early), direct_pre_db=float(d_pre), band_spread_ms=spread, ok=bool(ok))


def lr_consistency(l_ir, r_ir, lr_ir, fs, f_lo=150.0, f_hi=1000.0, length=0.3):
    """How well the L+R measurement equals the complex sum of the L and R measurements (same position, same time
    origin): normalised correlation of the spectra in f_lo..f_hi, 1 = identical.  Low values mean the three
    measurements do not share a time base."""
    from scipy.fft import rfft, rfftfreq
    n = int(length * fs)
    seg = [np.asarray(x, float)[:n] for x in (l_ir, r_ir, lr_ir)]
    nf = 1 << int(np.ceil(np.log2(n)))
    f = rfftfreq(nf, 1 / fs)
    m = (f >= f_lo) & (f <= f_hi)
    L, Rr, LR = (rfft(x, nf)[m] for x in seg)
    s = L + Rr
    return float(abs(np.vdot(s, LR)) / (np.linalg.norm(s) * np.linalg.norm(LR) + 1e-30))


SPLIT_STATUS = {}


def split_playrec(data, samplerate, input_mapping, output_mapping, device, blocking=True, pre=0.3, sd=None):
    """Like sounddevice.playrec, but with a separate input stream (mic) and output stream (DAC) instead of one
    full-duplex stream over two devices, the way REW records.  PortAudio has to bridge two clocks inside a duplex
    stream and can drop or insert samples doing so; separate streams never do, and the start offset between them is
    taken out by the timing markers.  The input starts `pre` s before the output; the recording is that much longer."""
    import threading
    if sd is None:
        import sounddevice as sd
    fs = int(samplerate)
    mic_dev, out_dev = device
    n_out, n_in, ich = max(output_mapping), max(input_mapping), input_mapping[0] - 1
    out = np.zeros((len(data), n_out), np.float32)
    for j, ch in enumerate(output_mapping):
        out[:, ch - 1] = data[:, j]
    total = len(data) + int(pre * fs)
    rec = np.zeros(total, np.float32)
    st = dict(i=0, o=0, xrun=False)
    done = threading.Event()

    def icb(indata, frames, t, status):
        if status:
            st["xrun"] = True
        k = min(frames, total - st["i"])
        rec[st["i"]:st["i"] + k] = indata[:k, ich]
        st["i"] += k
        if st["i"] >= total:
            done.set()

    def ocb(outdata, frames, t, status):
        if status:
            st["xrun"] = True
        k = min(frames, len(out) - st["o"])
        outdata[:k] = out[st["o"]:st["o"] + k]
        outdata[k:] = 0
        st["o"] += k

    with sd.InputStream(device=mic_dev, channels=n_in, samplerate=fs, dtype="float32", callback=icb):
        done.wait(pre)          # never set this early; just lets the input run first
        with sd.OutputStream(device=out_dev, channels=n_out, samplerate=fs, dtype="float32", callback=ocb):
            if not done.wait(total / fs + 10):
                raise RuntimeError("錄音逾時：麥克風輸入串流沒有資料。")
    SPLIT_STATUS.clear()
    SPLIT_STATUS.update(xrun=st["xrun"])
    return rec[:, None]


def run_sweep_timed(fs, mic_dev, mic_ch, out_dev, out_chs, ref_ch, dur, level_db, repeats=1,
                    f1=15.0, f2=20000.0, tail=1.5, robust=False, playrec=None, split=False):
    """run_sweep with an acoustic timing reference on output channel ref_ch (1-based, played before and after the
    sweep).  Same return value as run_sweep; LAST_TIMING holds latency / drift / marker confidence of each repeat."""
    status = None
    if playrec is None:
        import sounddevice as sd
        playrec, status = sd.playrec, sd.get_status
        if split:                                   # separate input / output streams (falls back below on error)
            import types
            duplex = sd.playrec

            def playrec(*a, **k):                   # noqa: F811
                try:
                    r = split_playrec(*a, **k)
                    LAST_TIMING["split"] = True
                    return r
                except Exception as e:  # noqa: BLE001
                    LAST_TIMING["split"] = f"failed: {e}"
                    SPLIT_STATUS.clear()
                    return duplex(*a, **k)
            status = lambda: (types.SimpleNamespace(input_overflow=SPLIT_STATUS["xrun"], input_underflow=False,  # noqa: E731
                                                    output_underflow=False, output_overflow=False)
                              if SPLIT_STATUS else sd.get_status())
    LAST_TIMING.clear()
    f2 = min(f2, 0.45 * fs)
    sweep = R.log_sweep(fs, dur, f1, f2) * 10 ** (level_db / 20)
    marker = timing_marker(fs) * 10 ** (level_db / 20)
    lay = timed_layout(fs, sweep, marker, tail)
    a0, s0, b0, end = lay
    chans = list(out_chs) + ([ref_ch] if ref_ch not in out_chs else [])
    data = np.zeros((end, len(chans)), np.float32)
    for j, ch in enumerate(chans):
        if ch in out_chs:
            data[s0:s0 + len(sweep), j] = sweep
        if ch == ref_ch:
            data[a0:a0 + len(marker), j] = marker
            data[b0:b0 + len(marker), j] = marker
    fulls, peaks, infos = [], [], []
    off = int(round(TIMING_OFFSET_S * fs))
    for _ in range(repeats):
        rec = playrec(data, samplerate=fs, input_mapping=[mic_ch], output_mapping=chans,
                      device=(mic_dev, out_dev), blocking=True)
        mic = np.asarray(rec)[:, 0].astype(float)
        peaks.append(np.abs(mic).max())
        y, info = timed_align(mic, fs, lay, marker)
        info["xrun"] = False
        if status is not None:              # PortAudio over-/underflow during playrec = samples lost or inserted
            try:
                st = status()
                info["xrun"] = bool(st.input_overflow or st.input_underflow or st.output_underflow or st.output_overflow)
            except Exception:  # noqa: BLE001
                pass
        infos.append(info)
        if info["ok"]:
            # the reference speaker's sweep starts at y[s0]; start TIMING_OFFSET_S earlier so it lands there in the IR
            seg = y[s0 - off:b0 - off]
        else:
            seg = mic[s0:b0]
        fulls.append(R.deconvolve(seg, sweep))
    LAST_TIMING.update(repeats=infos, ok=all(i["ok"] for i in infos))
    if len(fulls) > 1:              # drop repeats whose time axis broke (dropouts) when at least one is clean
        spread = [band_arrival_spread(x, fs) for x in fulls]
        for i, v in zip(infos, spread):
            i["band_spread_ms"] = v
        keep = [x for x, v in zip(fulls, spread) if v <= 0.5]
        if keep and len(keep) < len(fulls):
            LAST_TIMING["dropped"] = [k + 1 for k, v in enumerate(spread) if v > 0.5]
            fulls = keep
    if robust and len(fulls) > 1:
        full, rinfo = robust_average(fulls, fs)
        LAST_SWEEP.clear()
        LAST_SWEEP.update(rinfo)
    else:
        full = np.mean(fulls, axis=0) if LAST_TIMING["ok"] else fulls[0]
        if not LAST_TIMING["ok"] and len(fulls) > 1:     # fall back to the original peak alignment
            p0 = int(np.argmax(np.abs(fulls[0][:len(fulls[0]) // 2])))
            acc = fulls[0].copy()
            for x in fulls[1:]:
                acc += np.roll(x, p0 - int(np.argmax(np.abs(x[:len(x) // 2]))))
            full = acc / len(fulls)
    p0 = int(np.argmax(np.abs(full[:len(full) // 2])))
    sg = full[p0 + int(1.1 * fs): p0 + int(1.45 * fs)]
    snr = 20 * np.log10(abs(full[p0]) / (sg.std() + 1e-15)) if len(sg) > 100 else float("nan")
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
