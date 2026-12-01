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


def acoustic_preringing(h, Hs, lag, pre, fs, nfft, tail_s=0.4):
    """Masked pre-ringing of what the listener gets: every measured position's spectrum (aligned with `pre`
    samples before its direct sound) times the filter whose main arrival is at `lag`.  Pre-response of the filter
    that cancels the room's own late energy does not count; pre-response that survives at the seat does.
    Returns (worst_dB over positions and bands, band of the worst)."""
    from scipy.fft import irfft, rfft
    Fh = rfft(np.asarray(h, float), nfft)
    n = lag + pre + int(tail_s * fs)
    worst, band = -300.0, None
    for H in Hs:
        v, per = masked_preringing(irfft(H * Fh, nfft)[:n], lag + pre, fs)
        if v > worst:
            worst, band = v, max(per, key=per.get)
    return worst, band
