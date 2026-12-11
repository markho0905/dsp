"""roomcorr_modal.py - low-frequency modal equalisation (Makivirta / Karjalainen style).

A room mode is a lightly damped pole pair that every loudspeaker in the room shares; only how strongly each speaker
excites it changes with position.  Ordinary (magnitude) EQ only lowers the level of the peak.  Modal EQ puts a zero
pair exactly on the measured pole pair and a new, better damped pole pair at the same frequency, so the mode decays
in the target time instead of the room's.

    M(z) = (1 - 2 a  cos(wT) z^-1 + a^2  z^-2) / (1 - 2 a' cos(wT) z^-1 + a'^2 z^-2),   a = exp(-sigma T)

sigma = 6.91 / T60 (measured), sigma' = 6.91 / T60_target.  M is minimum phase, its gain is 0 dB far from the mode
and sigma / sigma' at the mode frequency.

Modes are found from the measured impulse responses themselves (no room dimensions needed): the free decay after
the direct sound (30-730 ms) of every L / R measurement is decimated to 1 kHz and fitted with damped sinusoids
(matrix-pencil method, several model orders).  Poles that appear consistently across measurements are room modes.
"""
import numpy as np
from scipy import signal

FS_LF = 1000


def _lf_decay(ir, fs, t_start=0.030, t_len=0.70):
    """Low-passed, decimated free decay of an IR (starting t_start after its peak)."""
    ir = np.asarray(ir, float)
    pk = int(np.argmax(np.abs(ir)))
    q = max(int(round(fs / FS_LF)), 1)
    a = pk + int(t_start * fs)
    b = min(a + int(t_len * fs), len(ir))
    if b - a < int(0.3 * fs):
        return None
    x = ir[max(pk - int(0.05 * fs), 0):b]
    y = signal.resample_poly(x, 1, q)
    y = signal.sosfiltfilt(signal.butter(6, [15, 300], "bp", fs=fs / q, output="sos"), y)
    off = (a - max(pk - int(0.05 * fs), 0)) // q
    return y[off:]


def _amplitudes(z, y, max_growth=1e6):
    """Least-squares amplitudes of the poles z for the samples y.  A pole that grows by more than max_growth over the
    segment (|z| ** N; only a noise term, never a mode) would make every other column negligible in the solve and
    zero all the real modes' amplitudes, so such poles are left out of the fit (amplitude 0; _pencil drops them)."""
    N = len(y)
    grow = N * np.log(np.abs(z) + 1e-300) > np.log(max_growth)
    amp = np.zeros(len(z), complex)
    zz = z[~grow]
    Zm = np.vander(zz, N, increasing=True).T
    amp[~grow] = np.linalg.lstsq(Zm, y.astype(complex), rcond=None)[0]
    return amp


def _pencil(y, fs, order):
    """Matrix-pencil damped-sinusoid fit.  Returns (f Hz, sigma 1/s, amplitude) for positive-frequency poles."""
    N = len(y)
    L = N // 3
    Y = np.lib.stride_tricks.sliding_window_view(y, L + 1)
    _, _, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh[:order].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    amp = _amplitudes(z, y)
    f = np.angle(z) * fs / (2 * np.pi)
    sig = -np.log(np.abs(z) + 1e-300) * fs
    keep = (f > 0) & (sig > 0)
    return f[keep], sig[keep], 2 * np.abs(amp[keep])


def poles_of(ir, fs, fmin=18.0, fmax=250.0, orders=(50, 60, 70, 80), t_ref=0.15):
    """Stable modal poles of one IR: [(f, T60, rel_level_dB)], each found in >= 3 of the model orders.

    rel_level is the pole's amplitude t_ref seconds into the free decay, relative to the strongest pole at that
    time, i.e. how much it contributes to the audible ringing (a heavily damped but loud pole does not count)."""
    y = _lf_decay(ir, fs)
    if y is None:
        return []
    fits = [_pencil(y, FS_LF, o) for o in orders]
    f0, s0, a0 = fits[len(fits) // 2]
    sel = (f0 >= fmin) & (f0 <= fmax)
    if not sel.any():
        return []
    late = a0 * np.exp(-s0 * t_ref)
    lmax = late[sel].max()
    out = []
    for f, s, l in zip(f0[sel], s0[sel], late[sel]):
        hits = sum(np.any(np.abs(ff - f) < 1.0) for ff, _, _ in fits)
        T60 = 6.91 / s
        if hits >= 3 and 0.08 < T60 < 4.0:
            out.append((float(f), float(T60), float(20 * np.log10(l / lmax + 1e-12))))
    return out


def detect_modes(irs, fs, fmin=18.0, fmax=200.0, min_share=0.5, min_level=-26.0, tol=1.2, min_count=2):
    """Room modes common to a set of IRs (dict name -> IR, e.g. 'L1', 'R2' ...).

    Returns a list of dicts: f (Hz), t60 (s, median), n (how many IRs show it), level {name: dB of its late
    ringing rel. that IR's strongest low-frequency pole} and est {name: (f, t60)} - the per-IR estimate, which is
    what a speaker's own modal EQ should use.  A mode must appear in at least min_share of the IRs.  The cluster
    tolerance is small on purpose: two modes a few Hz apart must stay two modes."""
    found = []
    for name, ir in irs.items():
        for f, T60, lvl in poles_of(ir, fs, fmin, fmax + 20):
            if lvl >= min_level:
                found.append((f, T60, lvl, name))
    if not found:
        return []
    found.sort()
    clusters = [[found[0]]]
    for item in found[1:]:
        c = clusters[-1]
        if item[0] - c[-1][0] < tol and item[3] not in {x[3] for x in c}:
            c.append(item)
        else:
            clusters.append([item])
    need = max(min_count, int(np.ceil(min_share * len(irs))))
    modes = []
    for c in clusters:
        names = {x[3] for x in c}
        if len(names) < need:
            continue
        f = float(np.median([x[0] for x in c]))
        if not (fmin <= f <= fmax):
            continue
        lvl, est = {}, {}
        for x in c:
            if x[2] > lvl.get(x[3], -99.0):
                lvl[x[3]] = x[2]
                est[x[3]] = (x[0], x[1])
        modes.append(dict(f=f, t60=float(np.median([x[1] for x in c])), n=len(names), level=lvl, est=est))
    return modes


def band_decay_ms(ir, fs, fc, width=1 / 6, drop=20.0):
    """Time (ms) for a 1/6-octave band around fc to fall `drop` dB (Schroeder), from the band's envelope peak."""
    sos = signal.butter(2, [fc * 2 ** (-width / 2), fc * 2 ** (width / 2)], "bp", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, np.asarray(ir, float))
    p = int(np.argmax(np.abs(signal.hilbert(y))))
    e = y[p:p + int(1.5 * fs)] ** 2
    edc = np.cumsum(e[::-1])[::-1]
    db = 10 * np.log10(edc / (edc[0] + 1e-30) + 1e-30)
    k = np.where(db < -drop)[0]
    return k[0] / fs * 1000 if len(k) else 1500.0


def mid_decay(irs, fs):
    """Median T20-style decay time (s) of the 250 Hz - 1 kHz octaves: the room's 'normal' decay that the modes
    should come down to.  nan if it cannot be estimated."""
    import roomcorr_tf as T
    vals = []
    for ir in irs.values():
        for fc in (250.0, 500.0, 1000.0):
            v = T.schroeder_rt(ir, fs, fc)
            if np.isfinite(v):
                vals.append(v)
    return float(np.median(vals)) if vals else float("nan")


def section(f0, t60, t60_target, fs):
    """Second-order modal EQ section (b, a), normalised to 0 dB at DC."""
    w = 2 * np.pi * f0 / fs
    a1 = np.exp(-6.91 / t60 / fs)
    a2 = np.exp(-6.91 / t60_target / fs)
    b = np.array([1.0, -2 * a1 * np.cos(w), a1 * a1])
    a = np.array([1.0, -2 * a2 * np.cos(w), a2 * a2])
    return b / (np.sum(b) / np.sum(a)), a


def response(sections, f, fs):
    """Complex frequency response of a cascade of sections on the frequency grid f."""
    H = np.ones(len(f), complex)
    z = np.exp(-2j * np.pi * np.asarray(f) / fs)
    for b, a in sections:
        H *= (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
    return H


def plan(modes, fs, channel, t60_target, irs=None, min_ratio=1.3, min_level=-12.0, max_cut_db=12.0, max_modes=8,
         min_gain=0.10):
    """Choose the modes to equalise for one speaker and build its sections.

    A mode is a candidate for a channel when it rings clearly longer than the target (t60 >= min_ratio * target)
    and that speaker excites it well (level >= min_level dB at one of its positions); otherwise the zero pair would
    mostly carve a dip into the other modes.  The section uses the channel's own pole estimate (the zero pair must
    land on the pole of *this* transfer function).  The target is raised for very long modes so the cut at the mode
    frequency (sigma / sigma') never exceeds max_cut_db.

    irs (dict name -> IR of this channel's measurements): every section is verified on them - it is kept only if
    the 1/6-octave decay at its frequency gets at least min_gain shorter (median over the positions).  A pole
    estimate that misses the real mode would only remove early energy and make the decay look longer.
    Returns (sections, used) with used a list of (f, t60, t60_new)."""
    cand = []
    for m in modes:
        own = {k: v for k, v in m["est"].items() if k.startswith(channel)}
        lv = [v for k, v in m["level"].items() if k.startswith(channel)]
        if not own or not lv or max(lv) < min_level:
            continue
        f = float(np.median([v[0] for v in own.values()]))
        t60 = float(np.median([v[1] for v in own.values()]))
        if t60 < min_ratio * t60_target:
            continue
        cand.append((t60 * 10 ** (max(lv) / 20), f, t60))
    cand.sort(key=lambda x: -x[0])
    secs, used = [], []
    for _, f, t60 in cand[:max_modes]:
        tn = max(t60_target, t60 * 10 ** (-max_cut_db / 20))
        sec = section(f, t60, tn, fs)
        if irs:
            gains = []
            for ir in irs.values():
                before = band_decay_ms(ir, fs, f)
                after = band_decay_ms(signal.lfilter(sec[0], sec[1], ir), fs, f)
                gains.append(1 - after / max(before, 1e-6))
            if float(np.median(gains)) < min_gain:
                continue
        secs.append(sec)
        used.append((f, t60, tn))
    used.sort()
    return secs, used
