"""roomcorr_guard.py - safety stages for the correction curve and the mixed-phase FIR.

Each stage only ever makes the correction gentler.  They run inside roomcorr.design_filter, in this order:

1. confidence  - where the measured positions disagree (large spread in dB between positions at a frequency),
                 the correction is pulled towards a broadly smoothed version and boosts are scaled down: a feature
                 that moves with a few cm of microphone position is not worth correcting.
2. bass guard  - below the speaker's own low-frequency limit (auto: where its averaged response falls 6 dB under
                 the mid band) the correction may only cut; above it the allowed boost ramps back in over half an
                 octave.  Boosting where the driver is already rolling off costs excursion and headroom.
3. soft limit  - boosts and cuts approach max_boost / max_cut smoothly (linear up to `knee` of the limit), instead
                 of hitting a hard wall.
4. boost slope - boosts may rise or fall at most `slope` dB per octave (cuts are left alone so room-mode peaks can
                 still be cut narrowly).  Removes narrow boosts that only fit one position.
5. pre-ringing - for the mixed-phase filter the excess-phase correction is scaled down until the *audible*
                 pre-ringing at the measured seats is below `max_pre_db`.  Audible means: per octave band, the
                 envelope level that arrives earlier than that band's temporal pre-masking window before the main
                 arrival, relative to the band's peak (masked_preringing), evaluated on filter x measured response
                 at every position (acoustic_preringing).  A plain "energy before the peak" ratio of the filter
                 alone is dominated by low frequencies, where tens of ms of pre-response are masked, and it counts
                 pre-response that only cancels the room's own late energy.
   per band    - optional (limit_preringing_bands): after the single common scale is found, each octave band
                 tries to take back its own share of the excess-phase correction, so a band that pre-rings no longer
                 costs the correction in the bands that are fine (never worse than the single scale).
   filter self - optional: the filter's own masked pre-ringing (masked_preringing on the FIR alone) must also stay
                 under a second, looser limit.  The acoustic check lets pre-response that cancels the room at the
                 measured seats pass, but an ear a few cm away does not get that cancellation.
"""
import numpy as np
from scipy import signal

TINY = 1e-12


def _oct_smooth(x, f, width):
    """Fractional-octave moving average on a linear-frequency grid (same as roomcorr.oct_smooth)."""
    n = len(x)
    k = np.arange(n)
    c = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.clip(np.floor(k * 2 ** (-width / 2)).astype(int), 0, n - 1)
    hi = np.clip(np.ceil(k * 2 ** (width / 2)).astype(int) + 1, lo + 1, n)
    return (c[hi] - c[lo]) / (hi - lo)


# ------------------------------------------------------------------ 1. confidence
def position_spread_db(Hs, f, width=1 / 6):
    """Standard deviation (dB) between positions of the smoothed responses, per frequency bin.  None for < 2."""
    if Hs is None or len(Hs) < 2:
        return None
    db = np.array([10 * np.log10(_oct_smooth(np.abs(H) ** 2, f, width) + TINY) for H in Hs])
    return db.std(axis=0)


def confidence_weight(spread, s_ok=3.0, s_bad=9.0, w_min=0.3):
    """1 where the positions agree within s_ok dB, falling to w_min at s_bad dB and beyond."""
    return np.clip((s_bad - spread) / (s_bad - s_ok), w_min, 1.0)


def apply_confidence(err, f, w):
    """Pull towards the 1/3-octave smoothed correction where confidence is low; scale boosts by the weight."""
    smooth = _oct_smooth(err, f, 1 / 3)
    out = w * err + (1 - w) * smooth
    return np.where(out > 0, out * w, out)


# ------------------------------------------------------------------ 2. bass guard
def bass_guard_freq(f, M, ref, fmin=15.0, fmax=80.0, drop_db=6.0):
    """Auto guard frequency: the speaker's low-frequency limit, i.e. the lowest frequency (scanning up from fmin)
    where its 1-octave smoothed averaged response M comes within drop_db of the mid-band level ref.  The broad
    smoothing keeps narrow room nulls from being mistaken for the speaker's roll-off.  0 if the speaker is already
    within drop_db at fmin (it plays that low), fmax if it never gets there below fmax."""
    Ms = 10 * np.log10(_oct_smooth(10 ** (np.asarray(M, float) / 10), f, 1.0) + TINY)
    idx = np.where((f >= fmin) & (f <= fmax))[0]
    if not len(idx):
        return 0.0
    ok = Ms[idx] - ref >= -drop_db
    if ok[0]:
        return 0.0
    hit = np.nonzero(ok)[0]
    return float(f[idx[hit[0]]]) if len(hit) else float(fmax)


def apply_bass_guard(err, f, f_guard, ramp_oct=0.5):
    """Cuts only below f_guard; the allowed boost ramps from 0 to 100 % over ramp_oct octaves above it."""
    if f_guard <= 0:
        return err
    allow = np.clip(np.log2(np.maximum(f, 1e-3) / f_guard) / ramp_oct, 0.0, 1.0)
    return np.where(err > 0, err * allow, err)


# ------------------------------------------------------------------ 3. soft limit
def soft_limit(err, max_boost, max_cut, knee=0.6):
    """Linear up to knee * limit, then a tanh shoulder that approaches the limit."""
    out = np.array(err, float)
    for sign, lim in ((1.0, max_boost), (-1.0, max_cut)):
        lim = np.broadcast_to(np.asarray(lim, float), out.shape)
        x = sign * out
        k = knee * lim
        over = (x > k) & (lim > 0)
        span = np.maximum((1 - knee) * lim, TINY)
        x = np.where(over, k + span * np.tanh((x - k) / span), x)
        x = np.where((lim <= 0) & (x > 0), 0.0, x)
        out = np.where(sign * out > 0, sign * x, out)
    return out


# ------------------------------------------------------------------ 4. boost slope
def limit_boost_slope(corr, f, slope_db_oct, fmin=10.0):
    """Limit the rise and fall of the boost part (corr > 0) to slope_db_oct dB per octave."""
    if not slope_db_oct or slope_db_oct <= 0:
        return corr
    bpos = np.maximum(corr, 0.0)
    nz = np.nonzero(bpos > 0)[0]
    if not len(nz):
        return corr
    start = max(int(np.searchsorted(f, fmin)), 1)
    end = min(int(nz[-1]) + 2, len(f))
    lf = np.log2(np.maximum(f, 1e-3))
    step = (slope_db_oct * np.diff(lf[start - 1:end])).tolist()
    b = bpos[start - 1:end].tolist()                   # python lists: much faster than numpy element access
    for i in range(1, len(b)):                         # rising edges
        v = b[i - 1] + step[i - 1]
        if b[i] > v:
            b[i] = v
    for i in range(len(b) - 2, -1, -1):                # falling edges
        v = b[i + 1] + step[i]
        if b[i] > v:
            b[i] = v
    bpos[start - 1:end] = b
    return np.minimum(corr, 0.0) + bpos


# ------------------------------------------------------------------ 5. pre-ringing
def preringing_db(h, peak, fs, guard_ms=1.0):
    """Energy before (peak - guard_ms) relative to the whole filter, in dB (-inf-ish if none)."""
    k = max(int(peak - guard_ms * 1e-3 * fs), 0)
    e_pre = float(np.sum(h[:k] ** 2))
    return 10 * np.log10(e_pre / (float(np.sum(h ** 2)) + TINY) + 1e-30)


PRE_BANDS = (31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)


def premask_ms(fc):
    """Pre-response that is treated as inaudible before the main arrival, per band centre frequency.

    20 ms at 100 Hz and below, 2 ms at 1 kHz and above, log-interpolated in between.  Basis: temporal pre-masking
    lasts roughly 1.5 ms (impulsive maskers) to 15-20 ms (noise, band-limited signals); group-delay deviations of
    more than 10 ms go unnoticed below ~200 Hz while 1-3 ms is audible from ~300 Hz up (Blauert & Laws; Liski,
    Makivirta & Valimaki)."""
    return float(np.interp(np.log10(fc), [2.0, 3.0], [20.0, 2.0]))


def masked_preringing(h, peak, fs, bands=PRE_BANDS):
    """Worst audible pre-ringing of an FIR whose main arrival is at sample `peak`.

    For each octave band: causal band-pass (so nothing before a sample can come from after it), Hilbert envelope,
    and the highest envelope level earlier than peak - premask_ms(fc), in dB relative to the band's peak envelope.
    Returns (worst_dB, {fc: dB})."""
    h = np.asarray(h, float)
    per = {}
    for fc in bands:
        if fc * 2 ** 0.5 >= fs / 2:
            continue
        sos = signal.butter(2, [fc / 2 ** 0.5, fc * 2 ** 0.5], "bp", fs=fs, output="sos")
        env = np.abs(signal.hilbert(signal.sosfilt(sos, h)))
        k = int(peak - premask_ms(fc) * 1e-3 * fs)
        top = float(env.max()) + TINY
        per[fc] = 20 * np.log10(float(env[:k].max()) / top + 1e-15) if k > 0 else -300.0
    return (max(per.values()) if per else -300.0), per


def limit_preringing(build, metric, max_pre_db, scales=(1.0, 0.8, 0.64, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)):
    """build(scale) -> FIR with the excess-phase correction multiplied by scale; metric(h) -> (worst_dB, band).
    Returns (h, scale, before, after, worst_band): the largest scale whose pre-ringing is at or below max_pre_db
    (scale 0 = minimum phase, always accepted).  worst_band is the band that set the limit (before scaling)."""
    h = build(1.0)
    before, worst = metric(h)
    if max_pre_db is None or before <= max_pre_db:
        return h, 1.0, before, before, worst
    after = before
    for s in scales[1:]:
        h = build(s)
        after, _ = metric(h)
        if after <= max_pre_db or s == 0.0:
            return h, s, before, after, worst
    return h, 0.0, before, after, worst


def acoustic_preringing_bands(h, Hs, lag, pre, fs, nfft, tail_s=0.4):
    """Per octave band, the worst masked pre-ringing over all measured positions of filter x room
    (see acoustic_preringing).  Returns {fc: dB}."""
    from scipy.fft import irfft, rfft
    Fh = rfft(np.asarray(h, float), nfft)
    n = lag + pre + int(tail_s * fs)
    worst = {}
    for H in Hs:
        _, per = masked_preringing(irfft(H * Fh, nfft)[:n], lag + pre, fs)
        for fc, v in per.items():
            worst[fc] = max(worst.get(fc, -300.0), v)
    return worst


def acoustic_preringing(h, Hs, lag, pre, fs, nfft, tail_s=0.4):
    """Masked pre-ringing of what the listener gets: every measured position's spectrum (aligned with `pre`
    samples before its direct sound) times the filter whose main arrival is at `lag`.  Pre-response of the filter
    that cancels the room's own late energy does not count; pre-response that survives at the seat does.
    Returns (worst_dB over positions and bands, band of the worst)."""
    per = acoustic_preringing_bands(h, Hs, lag, pre, fs, nfft, tail_s)
    if not per:
        return -300.0, None
    band = max(per, key=per.get)
    return per[band], band


# ------------------------------------------------------------------ 5b. per-band excess-phase scaling
SCALE_LADDER = (1.0, 0.8, 0.64, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)


def band_weights(f, bands=PRE_BANDS):
    """Partition of unity over log frequency: one triangular weight per band centre (the end bands hold flat
    below the first and above the last centre).  scale(f) = scales @ band_weights(f)."""
    lf = np.log2(np.maximum(np.asarray(f, float), 1e-3))
    c = np.log2(np.asarray(bands, float))
    W = np.empty((len(bands), len(lf)))
    for k in range(len(bands)):
        e = np.zeros(len(bands))
        e[k] = 1.0
        W[k] = np.interp(lf, c, e)
    return W


def limit_preringing_bands(build, margins, active, bands=PRE_BANDS, ladder=SCALE_LADDER, weight=None):
    """Per-band version of limit_preringing.

    build(scales) -> FIR, where scales[k] multiplies the excess-phase correction around bands[k];
    margins(h) -> {fc: dB above the limit} (<= 0 everywhere means acceptable);
    active: indices of the bands where the excess-phase correction acts (the others follow the nearest active
    band); weight[k]: how much correction band k carries (raised first).

    1. Common descent: all active bands step down `ladder` together until acceptable, exactly like
       limit_preringing, so the result is never worse than the single-scale guard.
    2. Per-band ascent: each band in turn tries to step back up one rung at a time and keeps the step while the
       filter stays acceptable.  Bands whose phase correction does not cause the pre-ringing get it back.
    All active bands at 0 is minimum phase and always accepted.  Returns (h, scales, margins_before, margins_after)."""
    nb = len(bands)
    active = sorted(set(int(i) for i in active))
    if not active:
        s = np.ones(nb)
        h = build(s)
        m = margins(h)
        return h, s, m, m
    nearest = [min(active, key=lambda a: abs(a - i)) for i in range(nb)]
    level = np.zeros(nb, int)
    top = len(ladder) - 1

    def scales(lv):
        return np.array([ladder[lv[nearest[i]]] for i in range(nb)])

    def ok(m):
        return all(v <= 0 for v in m.values())
    h = build(scales(level))
    m0 = m = margins(h)
    while not ok(m) and level[active[0]] < top:          # 1. common descent
        for i in active:
            level[i] += 1
        h = build(scales(level))
        m = margins(h)
    if not ok(m):                                         # even minimum phase fails: nothing to gain
        return h, scales(level), m0, m
    order = sorted(active, key=lambda i: -(weight[i] if weight is not None else 1.0))
    improved = True
    while improved:                                       # 2. per-band ascent
        improved = False
        for i in order:
            if level[i] == 0:
                continue
            trial = level.copy()
            trial[i] -= 1
            ht = build(scales(trial))
            mt = margins(ht)
            if ok(mt):
                level, h, m, improved = trial, ht, mt, True
    return h, scales(level), m0, m


# ---------------------------------------------------------------- magnitude fidelity of mixed-phase filters
def magnitude_error(h, ref, f, nfft, fmin, fmax, bands=PRE_BANDS, n=600):
    """How far the magnitude of FIR `h` is from that of FIR `ref`, on a log-spaced grid in fmin..fmax.
    Returns ((worst_dB, its_frequency), {band centre: worst dB among the grid points nearest to that centre}).

    Used with ref = the minimum-phase version of a mixed-phase filter: both realise the same designed magnitude,
    so any difference is caused by the excess-phase correction - its pre-response is longer than the filter
    delay and gets cut off at the start of the filter."""
    from scipy.fft import rfft
    f = np.asarray(f, float)
    lo, hi = np.searchsorted(f, max(float(fmin), f[1])), np.searchsorted(f, min(float(fmax), f[-1]), "right") - 1
    ix = np.unique(np.geomspace(max(lo, 1), max(hi, lo + 1), n).astype(int))
    a = 20 * np.log10(np.abs(rfft(np.asarray(h, float), nfft))[ix] + 1e-12)
    b = 20 * np.log10(np.abs(rfft(np.asarray(ref, float), nfft))[ix] + 1e-12)
    e = np.abs(a - b)
    k = int(np.argmax(e))
    near = np.argmin(np.abs(np.log2(f[ix])[:, None] - np.log2(np.asarray(bands, float))[None, :]), axis=1)
    per = {float(bands[j]): float(e[near == j].max()) for j in range(len(bands)) if np.any(near == j)}
    return (float(e[k]), float(f[ix][k])), per


def limit_magnitude_error(build, ref, f, nfft, fmin, fmax, max_db, active, weight=None):
    """Scale the excess-phase correction down, band by band (limit_preringing_bands), until the filter's magnitude
    is within max_db of `ref` (its minimum-phase version) everywhere in fmin..fmax.
    build(scales) -> FIR with band k's phase correction multiplied by scales[k].
    Returns (h, scales, (worst_before, its_frequency), (worst_after, its_frequency))."""
    seen = {}

    def margins(h):
        worst, per = magnitude_error(h, ref, f, nfft, fmin, fmax)
        seen["last"] = worst
        seen.setdefault("first", worst)
        return {fc: v - max_db for fc, v in per.items()}
    h, sv, _, _ = limit_preringing_bands(build, margins, active, weight=weight)
    return h, sv, seen["first"], magnitude_error(h, ref, f, nfft, fmin, fmax)[0]


# ------------------------------------------------------------------ added: distortion guard (REW THD data)
def thd_at(f, curve):
    """THD (%) of a [(freq, thd%), ...] curve on the frequencies f: log-frequency interpolation, end values held."""
    c = np.asarray(sorted((float(a), float(b)) for a, b in curve if a > 0 and b == b), float)
    if not len(c):
        return np.zeros_like(np.asarray(f, float))
    lf = np.log(np.maximum(np.asarray(f, float), 1e-3))
    return np.interp(lf, np.log(c[:, 0]), c[:, 1])


def thd_boost_cap(f, curve, max_boost, thr_pct):
    """Per-frequency boost limit from measured distortion: the full max_boost where THD <= thr/2, no boost where
    THD >= thr, linear in between (boosting a speaker where it already distorts makes the distortion louder)."""
    thd = thd_at(f, curve)
    thr = max(float(thr_pct), 1e-6)
    return float(max_boost) * np.clip((thr - thd) / (0.5 * thr), 0.0, 1.0)
