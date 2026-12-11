"""roomcorr_phase.py - excess-phase tools added from the "all-pass phase matching" notes.

Everything here is optional and only used when the matching setting is switched on:
  * excess_phase_curves : L / R excess phase with a long rectangular window, first peak moved to t = 0
  * allpass sections    : 2nd-order (f0, Q) and 1st-order (f0) digital all-pass, normal or time-reversed
  * match_lr            : fit all-pass sections that bring the L and R excess phase together (high Q allowed,
                          normal or time-reversed, opposing pairs), every section checked for audible pre-echo
  * crossover_fit       : find the all-pass that models a speaker's crossover phase and undo it (time-reversed)
  * vba_search          : virtual bass array - a delayed, inverted, low-passed copy that cancels the first
                          strong low-frequency reflection, delay and gain searched on the measurements
"""
import numpy as np
from scipy import optimize, signal
from scipy.fft import irfft, rfft, rfftfreq

import roomcorr as R
import roomcorr_guard as G

TINY = 1e-12


# ------------------------------------------------------------------ all-pass sections
def ap_coeffs(sec, fs):
    """sec = dict(f=, q=, order=1|2, rev=bool).  Returns (b, a) of the causal all-pass."""
    f0 = float(np.clip(sec["f"], 1.0, 0.49 * fs))
    if int(sec.get("order", 2)) == 1:
        t = np.tan(np.pi * f0 / fs)
        c = (t - 1) / (t + 1)
        return np.array([c, 1.0]), np.array([1.0, c])
    w0 = 2 * np.pi * f0 / fs
    al = np.sin(w0) / (2 * max(float(sec.get("q", 0.707)), 0.05))
    a0 = 1 + al
    a = np.array([1.0, -2 * np.cos(w0) / a0, (1 - al) / a0])
    return a[::-1].copy(), a


def ap_response(secs, f, fs):
    """Complex response of a cascade of sections; time-reversed ones contribute the conjugate (opposite phase,
    the same magnitude 1) - realised later as an anti-causal FIR part before the main peak."""
    H = np.ones(len(f), complex)
    z = np.exp(-2j * np.pi * np.asarray(f) / fs)
    for s in secs:
        b, a = ap_coeffs(s, fs)
        h = np.polyval(b[::-1], z) / np.polyval(a[::-1], z)
        H *= np.conj(h) if s.get("rev") else h
    return H


def ap_phase_deg(secs, f, fs):
    return np.degrees(np.unwrap(np.angle(ap_response(secs, f, fs)))) if secs else np.zeros(len(f))


def ring_ms(sec):
    """Time for a section's impulse response to decay by ~60 dB (ms)."""
    q = 0.5 if int(sec.get("order", 2)) == 1 else float(sec.get("q", 0.707))
    return 1000.0 * 6.9 * max(q, 0.5) / (np.pi * max(float(sec["f"]), 1.0))


def ap_fir(secs, fs, nfft, peak):
    """FIR of the cascade with its main arrival at sample `peak` (room before it for time-reversed sections)."""
    f = rfftfreq(nfft, 1 / fs)
    return irfft(ap_response(secs, f, fs) * np.exp(-2j * np.pi * f * peak / fs), nfft)


def apply_sections(h, secs, fs, nfft, taps):
    """Convolve a filter with the sections (causal ones after its peak, reversed ones before it)."""
    if not secs:
        return h
    f = rfftfreq(nfft, 1 / fs)
    y = irfft(rfft(h, nfft) * ap_response(secs, f, fs), nfft)[:taps]
    k = max(taps // 20, 1)
    y[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    return y


def pre_echo_db(secs, fs, peak_ms=60.0):
    """Masked (audible) pre-ringing of the sections' FIR, dB; -300 when there is none (only causal sections)."""
    rev = [s for s in secs if s.get("rev")]
    if not rev:
        return -300.0
    peak = int(peak_ms * 1e-3 * fs)
    n = 1 << int(np.ceil(np.log2(peak + int(0.4 * fs))))
    h = ap_fir(rev, fs, n, peak)[:peak + int(0.3 * fs)]
    return G.masked_preringing(h, peak, fs)[0]


# ------------------------------------------------------------------ excess phase with a long window
GRID = np.geomspace(20.0, 20000.0, 600)


def _long_spectrum(ir, fs, nfft, win_ms):
    """Spectrum of a rectangular window of win_ms after the first peak, the peak moved to t = 0
    (sub-sample: the linear phase of the fractional peak position is removed too)."""
    ir = np.asarray(ir, float)
    p = int(np.argmax(np.abs(ir)))
    frac = frac_peak(ir, p)
    pre = int(0.002 * fs)
    n = int(win_ms * 1e-3 * fs)
    seg = R.crop(ir, p - pre, pre + n)
    k = max(int(0.002 * fs), 1)                       # 2 ms half-cosine at the end only (still "rectangular")
    seg[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    f = rfftfreq(nfft, 1 / fs)
    return f, rfft(seg, nfft) * np.exp(2j * np.pi * f * (pre + frac) / fs)


def frac_peak(x, p):
    """Fractional offset (-0.5..0.5) of the true peak around integer peak p (parabolic on |x|)."""
    if p <= 0 or p >= len(x) - 1:
        return 0.0
    a, b, c = abs(x[p - 1]), abs(x[p]), abs(x[p + 1])
    den = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den else 0.0


def excess_of(f, H, nfft, smooth=1 / 12):
    """Excess phase (rad, unwrapped) of a spectrum: measured phase minus minimum phase of its magnitude."""
    mag = np.sqrt(R.oct_smooth(np.abs(H) ** 2, smooth))
    mag = np.maximum(mag, 1e-5 * mag.max())
    E = R.oct_smooth(H * np.exp(-1j * R.minphase_phase(np.log(mag), nfft)), smooth)
    return np.unwrap(np.angle(E))


def channel_excess(irs, fs, win_ms, cal=None, nfft=1 << 17, h=None, consistency=False):
    """Excess phase (deg on GRID) of one speaker: circular mean over positions of each position's excess phase.
    h: optional filter convolved with every IR first (the corrected response).  cal(f, nfft) -> complex divisor.
    consistency=True also returns |mean of unit phasors| (1 = every position agrees, 0 = random)."""
    from scipy.signal import fftconvolve
    acc = np.zeros(len(GRID), complex)
    for ir in irs:
        x = np.asarray(ir, float)
        if h is not None:
            x = fftconvolve(x, np.asarray(h, float))
        f, H = _long_spectrum(x, fs, nfft, win_ms)
        if cal is not None:
            H = H / cal(f, nfft)
        acc += np.exp(1j * np.interp(GRID, f, excess_of(f, H, nfft)))
    if consistency:
        return np.degrees(np.unwrap(np.angle(acc))), np.abs(acc) / max(len(irs), 1)
    return np.degrees(np.unwrap(np.angle(acc)))


def excess_phase_curves(an, hs=None, win_ms=None, thresh=30.0):
    """{ 'f': grid, 'L': deg, 'R': deg, 'avg': deg, 'dev': R - L (deg, wrapped), 'flag': [(f_lo, f_hi, worst)] }
    over every position of each speaker (circular mean).  hs = {'L': h, 'R': h} for the corrected response.
    Window: L 500 ms, R 1000 ms by default (the notes' setting); win_ms=(l, r) overrides it.
    Also 'consL', 'consR', 'cons': how well the measured positions agree on the phase (0..1)."""
    wl, wr = win_ms or (500.0, 1000.0)
    cal = (lambda f, n: cal_response(an, f, n, getattr(an, "cal_minphase", False))) if an.cal is not None else None
    out = {"f": GRID}
    for ch, w in (("L", wl), ("R", wr)):
        irs = [an.meas[ch][q] for q in sorted(an.meas[ch])]
        out[ch], out["cons" + ch] = channel_excess(irs, an.fs, w, cal, h=None if hs is None else hs[ch],
                                                   consistency=True)
    out["cons"] = out["consL"] * out["consR"]       # 1 = every position agrees on both speakers' phase
    _finish(out, thresh)
    return out


def _finish(out, thresh=30.0):
    d = (out["R"] - out["L"] + 180.0) % 360.0 - 180.0
    out["dev"] = d
    out["avg"] = np.degrees(np.unwrap(np.angle(np.exp(1j * np.radians(out["L"])) + np.exp(1j * np.radians(out["R"])))))
    out["flag"] = deviation_regions(out["f"], d, thresh)


def deviation_regions(f, dev, thresh=30.0, fmin=20.0, fmax=20000.0):
    """Frequency ranges where |dev| > thresh: [(f_lo, f_hi, worst_deg)]."""
    m = (np.abs(dev) > thresh) & (f >= fmin) & (f <= fmax)
    out, i = [], 0
    while i < len(f):
        if m[i]:
            j = i
            while j + 1 < len(f) and m[j + 1]:
                j += 1
            k = i + int(np.argmax(np.abs(dev[i:j + 1])))
            out.append((float(f[i]), float(f[j]), float(dev[k])))
            i = j + 1
        else:
            i += 1
    return out


def cal_response(an, f, nfft, minphase=False):
    """Mic calibration as a complex response: magnitude only (original) or its minimum-phase version."""
    if an.cal is None:
        return np.ones(len(f))
    db = R.curve_at(f, an.cal)
    mag = 10 ** (db / 20)
    if not minphase:
        return mag
    return mag * np.exp(1j * R.minphase_phase(np.log(np.maximum(mag, 1e-6)), nfft))


# ------------------------------------------------------------------ L/R all-pass matching
def _wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def match_lr(f, epL, epR, fs, f_lo=60.0, f_hi=2000.0, thresh=30.0, max_secs=4, q_max=10.0,
             allow_rev=True, max_ring_ms=25.0, pre_db=-30.0, weight=None, prog=None):
    """Greedy fit of all-pass sections (on L or R, normal or time-reversed) that minimise the weighted RMS of the
    wrapped L/R excess-phase difference in [f_lo, f_hi].  Each accepted section is checked for audible pre-echo;
    a time-reversed section that is over pre_db gets a lower Q (x0.8 steps) or is dropped.
    Returns dict(L=[secs], R=[secs], before=rms_deg, after=rms_deg, worst_before, worst_after, log=[str])."""
    f = np.asarray(f, float)
    sel = (f >= f_lo) & (f <= f_hi)
    fv = f[sel]
    w = np.ones(len(fv)) if weight is None else np.asarray(weight, float)[sel]
    w = w / (w.sum() + TINY)
    trust = w >= 0.3 * (w.max() if len(w) else 0.0)     # frequencies where the positions agree on the phase
    L0, R0 = np.asarray(epL, float)[sel], np.asarray(epR, float)[sel]
    secs = {"L": [], "R": []}
    log = []

    def resid(sL, sR):
        return _wrap((R0 + ap_phase_deg(sR, fv, fs)) - (L0 + ap_phase_deg(sL, fv, fs)))

    def cost(sL, sR):
        e = resid(sL, sR)
        return float(np.sqrt(np.sum(w * e ** 2)))

    c0 = cost([], [])
    worst0 = float(np.max(np.abs(resid([], [])[trust]))) if len(fv) else 0.0
    cur = c0
    for it in range(max_secs):
        e = resid(secs["L"], secs["R"])
        if not len(e) or np.max(np.abs(e[trust])) <= thresh:
            break
        # centre the search on the worst remaining (trusted) deviation
        k = int(np.argmax(np.abs(e) * trust))
        fc = fv[k]
        best = None
        for ch in "LR":
            for rev in ((False, True) if allow_rev else (False,)):
                for q0 in (0.7, 2.0, 5.0, min(9.0, q_max)):
                    def obj(x, ch=ch, rev=rev):
                        s = dict(f=float(np.exp(x[0])), q=float(np.exp(x[1])), order=2, rev=rev)
                        if not (f_lo * 0.7 <= s["f"] <= f_hi) or not (0.3 <= s["q"] <= q_max):
                            return 1e9
                        if rev and ring_ms(s) > max_ring_ms:
                            return 1e9
                        sL = secs["L"] + ([s] if ch == "L" else [])
                        sR = secs["R"] + ([s] if ch == "R" else [])
                        return cost(sL, sR)
                    r = optimize.minimize(obj, [np.log(fc), np.log(q0)], method="Nelder-Mead",
                                          options=dict(xatol=1e-3, fatol=1e-3, maxiter=200))
                    if best is None or r.fun < best[0]:
                        best = (r.fun, ch, dict(f=float(np.exp(r.x[0])), q=float(np.exp(r.x[1])), order=2, rev=rev))
        if best is None or best[0] > cur * 0.97:
            break
        c, ch, s = best
        if s["rev"]:                                  # audible pre-echo check, lower Q until it passes
            while pre_echo_db(secs[ch] + [s], fs) > pre_db and s["q"] > 0.35:
                s = dict(s, q=s["q"] * 0.8)
            pe = pre_echo_db(secs[ch] + [s], fs)
            if pe > pre_db:
                log.append(f"{s['f']:.0f} Hz 時間反轉全通前回音 {pe:.0f} dB 過高，放棄")
                break
            sL = secs["L"] + ([s] if ch == "L" else [])
            sR = secs["R"] + ([s] if ch == "R" else [])
            c = cost(sL, sR)
            if c > cur * 0.97:
                break
        secs[ch].append(s)
        log.append(f"{'左' if ch == 'L' else '右'} {s['f']:.0f} Hz Q {s['q']:.2f}{'（時間反轉）' if s['rev'] else ''}："
                   f"偏差 RMS {cur:.0f}° → {c:.0f}°")
        cur = c
        if prog:
            prog(f"全通配對 {it + 1}")
    worst1 = float(np.max(np.abs(resid(secs["L"], secs["R"])[trust]))) if len(fv) else 0.0
    return dict(L=secs["L"], R=secs["R"], before=c0, after=cur, worst_before=worst0, worst_after=worst1, log=log)


# ------------------------------------------------------------------ crossover phase
def _circ_cost(fv, e_deg, w, taus):
    """Circular spread (deg) of e - (const + 2 pi f tau), best tau of `taus` (s): a residual delay and a constant
    phase are not part of the crossover.  Robust to 360-degree unwrapping slips."""
    E = w * np.exp(1j * np.radians(e_deg))
    Rm = np.abs(np.exp(2j * np.pi * np.outer(taus, fv)) @ E).max() / (w.sum() + TINY)
    return float(np.degrees(np.sqrt(-2 * np.log(np.clip(Rm, 1e-6, 1.0)))))


def crossover_fit(f, ep_deg, fs, f_xo=0.0, weight=None):
    """Fit the speaker's excess phase around its crossover with one all-pass (1st or 2nd order).
    f_xo = 0 searches 300 Hz - 4 kHz.  Returns (section or None, spread_before_deg, spread_after_deg)."""
    f = np.asarray(f, float)
    lo, hi = (f_xo / 4, f_xo * 4) if f_xo > 0 else (100.0, 8000.0)
    sel = (f >= lo) & (f <= hi)
    fv, ep = f[sel], np.asarray(ep_deg, float)[sel]
    w = np.ones(len(fv)) if weight is None else np.asarray(weight, float)[sel]
    taus = np.linspace(-1.5e-3, 1.5e-3, 151)

    def c_of(s):
        return _circ_cost(fv, ep - ap_phase_deg([s], fv, fs), w, taus)
    rms0 = _circ_cost(fv, ep, w, taus)
    best = (rms0, None)
    centres = [f_xo] if f_xo > 0 else list(np.geomspace(300, 4000, 7))
    for fc in centres:
        for order in (1, 2):
            for q0 in ((0.5,) if order == 1 else (0.5, 0.8)):
                def obj(x, order=order):
                    s = dict(f=float(np.exp(x[0])), q=float(np.exp(x[1])), order=order)
                    if not (lo <= s["f"] <= hi) or not (0.3 <= s["q"] <= 3.0):
                        return 1e9
                    return c_of(s)
                r = optimize.minimize(obj, [np.log(fc), np.log(q0)], method="Nelder-Mead",
                                      options=dict(xatol=1e-3, fatol=1e-2, maxiter=120))
                if r.fun < best[0]:
                    best = (r.fun, dict(f=float(np.exp(r.x[0])), q=float(np.exp(r.x[1])), order=order))
    return best[1], rms0, best[0]


# ------------------------------------------------------------------ VBA (virtual bass array)
def vba_search(irs, fs, fc=120.0, t_range=(2.0, 40.0), g_range=(0.2, 1.0), late_ms=80.0, fmin=20.0, fmax=150.0):
    """irs: corrected low-frequency impulse responses (one per position).  The VBA adds -g * LP(fc) * x(t - T)
    to the speaker's signal.  Searches T (ms) and g for the lowest late energy (after late_ms) in fmin..fmax,
    without making the smoothed magnitude less flat.  Returns dict(T_ms, g, fc, late_before, late_after,
    flat_before, flat_after) or None when nothing helps by at least 1 dB."""
    dec = max(int(fs // 1500), 1)
    fsd = fs / dec
    sos = signal.butter(4, min(400.0, 0.4 * fsd), fs=fs, output="sos")
    xs = []
    for ir in irs:
        ir = np.asarray(ir, float)
        p = int(np.argmax(np.abs(signal.sosfiltfilt(sos, ir))))
        y = signal.sosfiltfilt(sos, ir)[max(p - int(0.01 * fs), 0):][::dec]
        xs.append(y[:int(0.9 * fsd)])
    n = 1 << int(np.ceil(np.log2(max(len(x) for x in xs) * 2)))
    f = rfftfreq(n, 1 / fsd)
    X = np.array([rfft(x, n) for x in xs])
    b, a = signal.butter(2, fc, fs=fsd)
    LP = signal.freqz(b, a, worN=f, fs=fsd)[1]
    band = (f >= fmin) & (f <= fmax)
    sob = signal.butter(2, [fmin, fmax], "bp", fs=fsd, output="sos")
    k_late = int((0.01 + late_ms * 1e-3) * fsd)

    def metrics(V):
        Y = X * V[None, :]
        y = irfft(Y, n)
        yb = signal.sosfilt(sob, y, axis=1)
        e = yb ** 2
        late = 10 * np.log10(e[:, k_late:].sum(axis=1) / (e.sum(axis=1) + TINY) + 1e-20).mean()
        m = 10 * np.log10(np.mean(np.abs(Y[:, band]) ** 2, axis=0) + TINY)
        return float(late), float(np.std(m))
    late0, flat0 = metrics(np.ones(len(f)))
    best = None
    for T in np.arange(t_range[0], t_range[1] + 1e-9, 0.5):
        D = LP * np.exp(-2j * np.pi * f * T * 1e-3)
        for g in np.arange(g_range[0], g_range[1] + 1e-9, 0.1):
            late, flat = metrics(1 - g * D)
            if flat > flat0 + 0.5:
                continue
            if best is None or late < best[0]:
                best = (late, flat, T, g)
    if best is None or best[0] > late0 - 1.0:
        return None
    return dict(T_ms=float(best[2]), g=float(best[3]), fc=float(fc), late_before=late0, late_after=best[0],
                flat_before=flat0, flat_after=best[1])


def vba_fir(v, fs, taps):
    """delta - g * LP(fc) * delta(t - T) as an FIR of `taps` samples."""
    x = np.zeros(taps)
    x[0] = 1.0
    T = v["T_ms"] * 1e-3 * fs
    n = 1 << int(np.ceil(np.log2(taps * 2)))
    f = rfftfreq(n, 1 / fs)
    b, a = signal.butter(2, v["fc"], fs=fs)
    LP = signal.freqz(b, a, worN=f, fs=fs)[1]
    return irfft(rfft(x, n) * (1 - v["g"] * LP * np.exp(-2j * np.pi * f * T / fs)), n)[:taps]


# ------------------------------------------------------------------ design stage (called from Analysis.design)
def filter_peak(h, p, fs):
    """Main-arrival sample of a designed filter: taps/2 (linear), delay_ms (mixed) or its absolute maximum (min)."""
    mode = getattr(p, "phase_mode", "mixed")
    if mode == "linear":
        return p.taps // 2
    if mode == "mixed" and getattr(p, "phase_fmax", 0) > 0:
        return int(p.delay_ms * 1e-3 * fs)
    return int(np.argmax(np.abs(h)))


def phase_stage(an, p, hs, hx, nfft):
    """Optional steps after the magnitude / phase design, in this order:
       1. crossover phase linearisation  (p.xo_phase; p.xo_hz = 0 -> search)
       2. VBA low-frequency module        (p.vba; p.vba_fc)
       3. L/R all-pass matching           (p.ap_match; p.ap_q, p.ap_rev, p.ap_pre_db)
    Sections act on everything that drives a speaker (its own filter and the MIMO path into it).
    Returns (hs, hx, info) - info is None when nothing was switched on."""
    on = [k for k in ("xo_phase", "vba", "ap_match") if getattr(p, k, False)]
    if not on:
        return hs, hx, None
    fs, taps = an.fs, p.taps
    hs, hx = dict(hs), dict(hx)
    info = dict(xo={}, vba={}, ap=None, log=[])
    cal = (lambda f, n: cal_response(an, f, n, getattr(an, "cal_minphase", False))) if an.cal is not None else None
    pre_db = float(getattr(p, "ap_pre_db", -30.0))
    peak_ms = {c: filter_peak(hs[c], p, fs) / fs * 1000 for c in "LR"}
    bsg = R.band_strength_curve(GRID, p)    # 分頻段校正: each tool corrects strength x the measured deviation (None: off)

    def drive(ch, fn):
        hs[ch] = fn(hs[ch])
        for k in list(hx):
            if k[1] == ch:
                hx[k] = fn(hx[k])

    def irs(ch):
        return [an.meas[ch][q] for q in sorted(an.meas[ch])]

    if getattr(p, "xo_phase", False):
        for ch in "LR":
            ep, cons = channel_excess(irs(ch), fs, 40.0, cal, h=hs[ch], consistency=True)
            if bsg is not None:
                ep = ep * bsg
            sec, r0, r1 = crossover_fit(GRID, ep, fs, float(getattr(p, "xo_hz", 0.0)), weight=cons ** 2)
            if sec is None or r0 < 10.0 or r1 > 0.7 * r0:
                info["log"].append(f"{'左' if ch == 'L' else '右'}：沒有找到可修正的分頻相位（殘差 {r0:.0f}°）")
                continue
            sec = dict(sec, rev=True)
            if ring_ms(sec) > 0.8 * peak_ms[ch]:
                info["log"].append(f"{'左' if ch == 'L' else '右'}：分頻相位修正需要較長的濾波器延遲，略過")
                continue
            pe = pre_echo_db([sec], fs)
            if pe > pre_db:
                info["log"].append(f"{'左' if ch == 'L' else '右'}：分頻相位修正前回音 {pe:.0f} dB 過高，略過")
                continue
            drive(ch, lambda h, s=sec: apply_sections(h, [s], fs, nfft, taps))
            info["xo"][ch] = dict(sec=sec, before=r0, after=r1, pre=pe)
            info["log"].append(f"{'左' if ch == 'L' else '右'}：分頻相位 {sec['f']:.0f} Hz {sec['order']} 階"
                               f"{'' if sec['order'] == 1 else ' Q %.2f' % sec['q']}，殘差 {r0:.0f}° → {r1:.0f}°")

    if getattr(p, "vba", False):
        from scipy.signal import fftconvolve
        for ch in "LR":
            corr = [fftconvolve(np.asarray(x, float), hs[ch])[:len(x) + taps] for x in irs(ch)]
            v = vba_search(corr, fs, fc=float(getattr(p, "vba_fc", 120.0)), fmin=max(15.0, p.fmin * 0.8))
            if v is None:
                info["log"].append(f"{'左' if ch == 'L' else '右'}：VBA 沒有改善低頻餘音，未使用")
                continue
            if bsg is not None:
                k = float(R.band_strength_curve(np.array([float(v["fc"])]), p)[0])
                if k < 1.0:
                    v = dict(v, g=float(v["g"]) * k)
            g = vba_fir(v, fs, taps)
            drive(ch, lambda h, g=g: fftconvolve(h, g)[:taps])
            info["vba"][ch] = v
            info["log"].append(f"{'左' if ch == 'L' else '右'}：VBA 延遲 {v['T_ms']:.1f} ms、強度 {v['g']:.1f}，"
                               f"{v['late_before'] - v['late_after']:.1f} dB 低頻餘音減少")

    if getattr(p, "ap_match", False):
        ep, cons = {}, {}
        for c in "LR":
            w = 500.0 if (c == "L" or getattr(p, "ap_same_win", True)) else 1000.0    # default: both 500 ms
            ep[c], cons[c] = channel_excess(irs(c), fs, w, cal, h=hs[c], consistency=True)
            if bsg is not None:
                ep[c] = ep[c] * bsg
        ring = min(25.0, 0.8 * min(peak_ms.values()))
        allow_rev = bool(getattr(p, "ap_rev", True)) and ring >= 3.0
        r = match_lr(GRID, ep["L"], ep["R"], fs, f_lo=max(40.0, p.fmin), f_hi=float(getattr(p, "ap_fmax", 2000.0)),
                     q_max=float(getattr(p, "ap_q", 10.0)), allow_rev=allow_rev, max_ring_ms=ring, pre_db=pre_db,
                     weight=(cons["L"] * cons["R"]) ** 2)
        for ch in "LR":
            if r[ch]:
                drive(ch, lambda h, s=r[ch]: apply_sections(h, s, fs, nfft, taps))
        info["ap"] = r
        if not r["log"]:
            r["log"] = [f"左右 excess phase 偏差都在 30° 以內（加權 RMS {r['before']:.0f}°），不需要全通配對"
                        if r["worst_before"] <= 30.0 else
                        f"左右 excess phase 最大偏差 {r['worst_before']:.0f}°（加權 RMS {r['before']:.0f}°），"
                        "找不到能明顯改善的全通濾波器"]
        info["log"] += r["log"]
    return hs, hx, info
