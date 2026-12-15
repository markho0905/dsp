"""roomcorr_analysis.py - analyse a measurement session and (re)design filters for any target curve."""
from types import SimpleNamespace

import itertools

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq

import roomcorr as R
import roomcorr_modal as MO

TINY = 1e-12

DEFAULTS = dict(taps=16384, fmin=25, fmax=5000, max_boost=6.0, max_cut=15.0, phase_fmax=400,
                delay_ms=30.0, headroom=1.0, cycles=15, tmax=0.5, ref_band=(300, 3000),
                target_file=None, target_points=None, bass=0, bass_f=100, tilt=0, time_align=False)


def make_params(**kw):
    d = dict(DEFAULTS)
    d.update(kw)
    return SimpleNamespace(**d)


FLAT_PTS = [(20, 0), (100, 0), (1000, 0), (10000, 0), (20000, 0)]
PRESET_POINTS = {
    "平坦": FLAT_PTS,
    "低頻增強": [(20, 5), (50, 5), (100, 3), (200, 1), (500, 0), (1000, 0), (20000, 0)],
    "高頻柔和": [(20, 0), (1000, 0), (3000, -0.5), (6000, -1.5), (10000, -2.5), (20000, -4)],
    # added: warm down-tilt starting point (DRC 平面感改善: not a flat in-room target)
    "暖色下傾": [(20, 4), (40, 3), (80, 2), (200, 1), (500, 0), (1000, 0), (5000, -2), (10000, -3), (20000, -4)],
}
SLOTS = [("std", "標準"), ("night", "夜間"), ("movie", "電影")]
BASE_SETTINGS = dict(preset="平坦", bass=0.0, knee=100.0, tilt=0.0, fmax=5000.0, fmin=25.0, points=None,
                     phase="mixed", taps=16384, out_fs=48000, smooth=1 / 6, max_boost=6.0, max_cut=15.0,
                     mimo=False, decay=False, limit_boost=True, delay_ms=30.0, phase_fmax=400.0, dip=10.0,
                     pre_ms=30.0, align=False, headroom=1.0, keep_bass=False, mimo_fmax=150.0, mimo_support=1.0,
                     # magnitude fidelity of mixed-phase filters (on by default: without it a phase correction that
                     # does not fit in the filter delay bends the filter's magnitude by several dB)
                     guard_mag=True, guard_mag_db=1.0,
                     # 左右聲道分別設定延遲 (off by default): each channel designed with its own mixed-phase delay,
                     # the shorter one padded at the start so both channels have the same total latency
                     split_delay=False, delay_ms_L=60.0, delay_ms_R=30.0,
                     mimo_mode="space", modal=False, modal_t60=0.0, modal_fmax=200.0,
                     guard_pre=False, guard_pre_db=-30.0, guard_pre_bands=False, guard_pre_self=False,
                     guard_pre_self_db=-20.0, guard_bass=False, guard_bass_hz=0.0, guard_slope_on=False,
                     guard_slope=24.0, guard_soft=False, guard_confidence=False,
                     guard_thd=False, guard_thd_pct=3.0,
                     # ---- added: 自動最佳化 picks the candidate by the weighted overall score (default off)
                     auto_score=False, auto_w_freq=30.0, auto_w_decay=25.0, auto_w_impulse=15.0, auto_w_gd=15.0,
                     auto_w_coh=15.0,
                     # ---- DRC-inspired features (all default to "off" = original behaviour)
                     strength="原本", ep_window=False, ep_cycles=4.0, ep_tmax_ms=30.0,
                     fd_trunc=False, fd_pre_cycles=6.0, fd_post_cycles=15.0,
                     headroom_mode="原本", fix_resample=False,
                     # ---- all-pass phase notes (all default to "off")
                     xo_phase=False, xo_hz=0.0, vba=False, vba_fc=120.0,
                     ap_match=False, ap_q=10.0, ap_rev=True, ap_pre_db=-30.0, ap_fmax=2000.0,
                     ap_same_win=True,
                     # ---- Acourate-inspired magnitude design (all default to "off")
                     env_smooth=False, env_width=1 / 6, target_under=False, target_under_pct=20.0,
                     # ---- 分頻段校正 (DRC 平面感改善).  Added default-off on 2026-12-10; on 2026-12-11 the owner asked that
                     # every filter design and the auto optimisation work this way, so it now defaults to on
                     band_strength=True, bs_f1=200.0, bs_f2=500.0, bs_low=100.0, bs_mid=50.0, bs_high=0.0)

# 校正強度（DRC minimal/soft/normal/strong 的概念：時間視窗長度決定校正看到多少房間殘響）
#   mag = 幅度用的頻率相依視窗 (cycles, tmax s)；ep = 相位用的較短視窗 (cycles, tmax s)；post = 濾波器後振鈴截斷 (cycles)
STRENGTHS = {
    "輕": dict(mag=(10.0, 0.4), ep=(3.0, 0.02), post=10.0),
    "中": dict(mag=(15.0, 0.5), ep=(4.0, 0.03), post=15.0),
    "強": dict(mag=(20.0, 0.8), ep=(5.0, 0.045), post=20.0),
}

SLOT_DEFAULTS = {"std": {}, "night": dict(preset="自訂", bass=-3.0, knee=100.0, tilt=-1.0),
                 "movie": dict(preset="低頻增強")}


def slot_settings(slot, saved=None):
    d = dict(BASE_SETTINGS)
    d.update(SLOT_DEFAULTS.get(slot, {}))
    if saved:
        d.update(saved)
    return d


def enable_band_strength_once(settings, done):
    """One-time switch of every mode to 分頻段校正 (owner request 2026-12-11: all filter design and the auto optimisation
    work per band).  Saved settings from before carry band_strength False or no key; once `done` is set the user's
    own choice in 進階設定 is kept.  Returns True when it changed the settings (caller stores them and the flag)."""
    if done:
        return False
    for st in settings.values():
        st["band_strength"] = True
    return True


def target_points_from(s):
    """Target curve points for a settings dict (preset, sliders or hand-dragged points)."""
    if s.get("points"):
        return [tuple(p) for p in s["points"]]
    if s["preset"] in PRESET_POINTS:
        return list(PRESET_POINTS[s["preset"]])
    fg = np.geomspace(20, 20000, 14)
    y = s["bass"] / (1 + (fg / max(s["knee"], 1.0)) ** 2) + s["tilt"] * np.clip(np.log10(fg / 2000.0), 0, 1)
    return [(float(a), float(b)) for a, b in zip(fg, y)]


def params_from_settings(s):
    p = _params_from_settings(s)
    if s.get("split_delay", False):          # added: per-channel delay (左右聲道分別設定延遲)
        dl, dr = float(s.get("delay_ms_L", s["delay_ms"])), float(s.get("delay_ms_R", s["delay_ms"]))
        p.delay_by_ch = {"L": dl, "R": dr}
        p.delay_ms = max(dl, dr)             # total latency of both channels after padding
        p.pre_ms = float(s["pre_ms"]) if s["pre_ms"] < p.delay_ms else None
    return p


def _params_from_settings(s):
    mode = s["phase"]
    return make_params(taps=int(s["taps"]), fmin=float(s.get("fmin", 25.0)), fmax=float(s["fmax"]),
                       max_boost=float(s["max_boost"]) if s["limit_boost"] else 12.0, max_cut=float(s["max_cut"]),
                       phase_fmax=0.0 if mode == "min" else float(s["phase_fmax"]), phase_mode=mode,
                       delay_ms=float(s["delay_ms"]), headroom=float(s["headroom"]), dip_limit=float(s["dip"]),
                       pre_ms=float(s["pre_ms"]) if s["pre_ms"] < s["delay_ms"] else None,
                       time_align=bool(s["align"]), target_points=target_points_from(s),
                       smooth_oct=float(s["smooth"]), decay_control=bool(s["decay"]), mimo=bool(s["mimo"]),
                       keep_bass=bool(s.get("keep_bass", False)), mimo_fmax=float(s.get("mimo_fmax", 150.0)),
                       mimo_support=float(s.get("mimo_support", 1.0)),
                       mimo_phase=1.0 if s.get("mimo_mode", "space") == "decay" else 0.0,
                       modal=bool(s.get("modal", False)), modal_t60=float(s.get("modal_t60", 0.0)),
                       modal_fmax=float(s.get("modal_fmax", 200.0)),
                       guard_pre=bool(s.get("guard_pre", False)), guard_pre_db=float(s.get("guard_pre_db", -30.0)),
                       guard_pre_bands=bool(s.get("guard_pre_bands", False)),
                       guard_pre_self=bool(s.get("guard_pre_self", False)),
                       guard_pre_self_db=float(s.get("guard_pre_self_db", -20.0)),
                       guard_bass=bool(s.get("guard_bass", False)), guard_bass_hz=float(s.get("guard_bass_hz", 0.0)),
                       guard_slope_on=bool(s.get("guard_slope_on", False)), guard_slope=float(s.get("guard_slope", 24.0)),
                       guard_soft=bool(s.get("guard_soft", False)),
                       guard_confidence=bool(s.get("guard_confidence", False)), guard_mag=bool(s.get("guard_mag", True)), guard_mag_db=float(s.get("guard_mag_db", 1.0)),
                       guard_thd=bool(s.get("guard_thd", False)), guard_thd_pct=float(s.get("guard_thd_pct", 3.0)),
                       **_extra_params(s))


def _extra_params(s):
    """Parameters of the added features.  With every new setting at its default this returns 'off' values,
    so designs are identical to the original algorithm."""
    st = STRENGTHS.get(s.get("strength", "原本"))
    mag = st["mag"] if st else None
    ep = st["ep"] if st else None
    post = st["post"] if st else None
    pre = None
    if s.get("ep_window"):                               # explicit settings win over the strength preset
        ep = (float(s.get("ep_cycles", 4.0)), float(s.get("ep_tmax_ms", 30.0)) / 1000.0)
    if s.get("fd_trunc"):
        pre, post = float(s.get("fd_pre_cycles", 6.0)), float(s.get("fd_post_cycles", 15.0))
    return dict(mag_window=mag, ep_window=ep, fd_pre_cycles=pre, fd_post_cycles=post, headroom_mode=s.get("headroom_mode", "原本"),
                xo_phase=bool(s.get("xo_phase", False)), xo_hz=float(s.get("xo_hz", 0.0)),
                vba=bool(s.get("vba", False)), vba_fc=float(s.get("vba_fc", 120.0)),
                ap_match=bool(s.get("ap_match", False)), ap_q=float(s.get("ap_q", 10.0)),
                ap_rev=bool(s.get("ap_rev", True)), ap_pre_db=float(s.get("ap_pre_db", -30.0)),
                ap_fmax=float(s.get("ap_fmax", 2000.0)), ap_same_win=bool(s.get("ap_same_win", True)),
                env_smooth=bool(s.get("env_smooth", False)), env_width=float(s.get("env_width", 1 / 6)),
                target_under=bool(s.get("target_under", False)),
                target_under_pct=float(s.get("target_under_pct", 20.0)),
                band_strength=bool(s.get("band_strength", True)), bs_f1=float(s.get("bs_f1", 200.0)),
                bs_f2=float(s.get("bs_f2", 500.0)), bs_low=float(s.get("bs_low", 100.0)),
                bs_mid=float(s.get("bs_mid", 50.0)), bs_high=float(s.get("bs_high", 0.0)))


def rt60(ir, fs):
    """Schroeder backward integration, T20 extrapolated to 60 dB.  None if not measurable."""
    p = int(np.argmax(np.abs(ir)))
    e = ir[p:] ** 2
    n = len(e)
    if n < 2000:
        return None
    e = np.maximum(e - np.mean(e[int(0.85 * n):]), 1e-20)
    edc = np.cumsum(e[::-1])[::-1]
    db = 10 * np.log10(edc / edc[0] + 1e-20)
    i1, i2 = int(np.argmax(db <= -5)), int(np.argmax(db <= -25))
    if i2 <= i1 + 20 or db[i2] > -24:
        return None
    slope = np.polyfit(np.arange(i1, i2) / fs, db[i1:i2], 1)[0]
    return -60.0 / slope if slope < 0 else None


def rt60_band(ir, fs, fc):
    sos = signal.butter(4, [fc / 2 ** 0.5, fc * 2 ** 0.5], "bp", fs=fs, output="sos")
    return rt60(signal.sosfiltfilt(sos, ir), fs)


class Analysis:
    def __init__(self, meas, both, fs, mic_cal=None, nfft=1 << 18, progress=None, cal_minphase=False, weights=None,
                 distortion=None):
        """weights (added, optional): {"L": {pos: w}, "R": {pos: w}} for the multi-position average (e.g. REW
        imports with a weight per measurement); None or missing positions = equal weights, the original behaviour."""
        self.weights = weights or None
        # added: measured THD per speaker {"L": [(f, thd%), ...], "R": ...} (REW import); used only by the
        # distortion guard (guard_thd) of the filter design
        self.thd = {c: list(v) for c, v in (distortion or {}).items() if v}
        self.fs, self.nfft = fs, nfft
        self.f = rfftfreq(nfft, 1 / fs)
        self.base = make_params()
        self.cal = R.load_curve(mic_cal) if mic_cal else None
        # added: the calibration's minimum-phase version also corrects the mic's phase (default: magnitude only)
        self.cal_minphase = bool(cal_minphase and self.cal is not None)
        self._calph = None
        if self.cal_minphase:
            lm = np.log(np.maximum(10 ** (R.curve_at(self.f, self.cal) / 20), 1e-6))
            self._calph = np.exp(-1j * R.minphase_phase(lm, nfft))
        self.meas, self.both = meas, both
        self.data = {}
        for ch in ("L", "R"):
            if progress:
                progress(f"分析{'左' if ch == 'L' else '右'}喇叭…")
            pos = sorted(meas[ch])
            f, Hs = R.analyse([meas[ch][p] for p in pos], fs, nfft, self.base, self.cal)
            if self._calph is not None:
                Hs = Hs * self._calph[None, :]
            d = R.prep(f, Hs, self.base, self._wts(ch, pos))
            d["pos"] = pos
            self.data[ch] = d
        self.common = float(np.mean([self.data[c]["ref"] for c in "LR"]))
        if progress:
            progress("偵測房間模態…")
        self._detect_modes()
        self.w = R.smooth_width(self.f)
        self.ix = np.unique(np.geomspace(2, len(self.f) - 1, 1200).astype(int))
        self._win_cache = {}
        self._center()
        self.report = self._report()

    def _wts(self, ch, pos):
        """Weights for the positions of one channel, or None (equal: the original average)."""
        w = (self.weights or {}).get(ch)
        if not w:
            return None
        v = [float(w.get(p, w.get(str(p), 1.0))) for p in pos]
        if all(x == 1.0 for x in v) or sum(v) <= 0:
            return None
        return v

    def data_for(self, cycles, tmax):
        """Per-channel analysis data (like self.data) with another frequency-dependent window; cached."""
        key = (round(float(cycles), 4), round(float(tmax), 5))
        if key == (round(float(self.base.cycles), 4), round(float(self.base.tmax), 5)):
            return self.data
        if key not in self._win_cache:
            a = make_params(cycles=float(cycles), tmax=float(tmax))
            out = {}
            for ch in ("L", "R"):
                pos = sorted(self.meas[ch])
                f, Hs = R.analyse([self.meas[ch][q] for q in pos], self.fs, self.nfft, a, self.cal)
                if self._calph is not None:
                    Hs = Hs * self._calph[None, :]
                d = R.prep(f, Hs, self.base, self._wts(ch, pos))
                d["pos"] = pos
                out[ch] = d
            self._win_cache[key] = out
        return self._win_cache[key]

    def clip_risk(self, Ft, scale, Fx=None):
        """DRCDesigner-style DAC clip risk: ERB-smoothed filter gain (dB, after scaling) per channel,
        required pre-attenuation (its maximum above 0 dB), recommended one (95th percentile of the positive part
        + 1 dB, never more than required) and the absolute worst case for any signal (sum |h|)."""
        f = self.f
        band = (f >= 20) & (f <= 20000)
        out = dict(curve={}, required=0.0, recommended=0.0)
        req, rec = 0.0, 0.0
        for ch in "LR":
            oth = "R" if ch == "L" else "L"
            G2 = np.abs(Ft[ch]) ** 2
            if Fx and (oth + ch) in Fx:          # MIMO support path into this speaker: worst of own / own + cross
                G2 = np.maximum(G2, np.abs(Ft[ch] + Fx[oth + ch]) ** 2)
            g = 10 * np.log10(R.erb_smooth(f, G2 * scale ** 2) + TINY)
            out["curve"][ch] = g
            gb = g[band]
            mx = max(0.0, float(gb.max()))
            pos = np.sort(gb[gb > 0])
            p95 = float(pos[int(round(0.95 * (len(pos) - 1)))]) if len(pos) else 0.0
            req = max(req, mx)
            rec = max(rec, p95 + 1.0 if len(pos) else 0.0)
        out["required"] = req
        out["recommended"] = max(0.0, min(req, rec))
        return out

    # ---- complex spectra per position with preserved L/R timing
    def _center(self):
        self.pairs, self.center = {}, None
        fs, b = self.fs, self.base
        pre = int(0.005 * fs)
        Lw = pre + int((b.tmax + 0.05) * fs)
        for pos in sorted(set(self.meas["L"]) & set(self.meas["R"])):
            irL, irR = self.meas["L"][pos], self.meas["R"][pos]
            pkL, pkR = int(np.argmax(np.abs(irL))), int(np.argmax(np.abs(irR)))
            start = min(pkL, pkR) - pre

            def sp(ir, start=start):
                H = R.fdw_spectrum(R.crop(ir, start, Lw), pre, fs, self.nfft, b.cycles, b.tmax)
                if self.cal is not None:
                    H = H / (10 ** (R.curve_at(self.f, self.cal) / 20))
                    if self._calph is not None:
                        H = H * self._calph
                return H
            c = dict(pos=pos, dT=pkR - pkL, HL=sp(irL), HR=sp(irR), tau=pre / fs)
            if pos in self.both:
                c["HB"] = sp(self.both[pos])
            self.pairs[pos] = c
        if self.pairs:
            self.center = self.pairs.get(1) or self.pairs[min(self.pairs)]

    def sm(self, H):
        return 10 * np.log10(R.oct_smooth(np.abs(H) ** 2, self.w) + TINY)

    # ---- room modes (shared by every speaker; used by modal EQ and the report)
    def _detect_modes(self, fmax=200.0):
        irs = {f"{c}{p}": np.asarray(self.meas[c][p], float) for c in "LR" for p in sorted(self.meas[c])}
        try:
            self.modes = MO.detect_modes(irs, self.fs, fmax=fmax)        # shared by both speakers: the report
            self.mid_t60 = MO.mid_decay(irs, self.fs)
            # per speaker (seen at half of its own positions): what that speaker's modal EQ may use.  Every section
            # is verified against the measurements in plan(), so a looser detection here is safe.
            self.modes_ch = {c: MO.detect_modes({k: v for k, v in irs.items() if k.startswith(c)}, self.fs, fmax=fmax,
                                                min_count=1) for c in "LR"}
        except Exception as e:  # noqa: BLE001  (never let mode detection break the analysis)
            print("mode detection failed:", e)
            self.modes, self.mid_t60, self.modes_ch = [], float("nan"), {"L": [], "R": []}

    def modal_sections(self, p, ch):
        """Modal EQ sections for one speaker under parameters p: (sections, used, target_t60)."""
        tgt = float(getattr(p, "modal_t60", 0.0) or 0.0)
        if tgt <= 0:
            tgt = float(np.clip(self.mid_t60 if np.isfinite(self.mid_t60) else 0.3, 0.2, 0.5))
        fmax = float(getattr(p, "modal_fmax", 200.0))
        modes = [m for m in self.modes_ch.get(ch, []) if p.fmin * 0.8 <= m["f"] <= fmax]
        irs = {f"{ch}{q}": np.asarray(self.meas[ch][q], float) for q in sorted(self.meas[ch])}
        secs, used = MO.plan(modes, self.fs, ch, tgt, irs=irs)
        bs = R.band_strength_curve(np.array([u[0] for u in used], float), p) if used else None
        if bs is not None and np.any(bs < 1.0):   # added: 分頻段校正 also scales the modal (time-domain) correction
            secs, used2 = [], []
            for (f0, t60, tn), k in zip(used, bs):
                # decay target interpolated on a log scale: k=1 -> tn (unchanged), k=0 -> t60 (section dropped)
                tk = tn if k >= 1.0 else t60 * (tn / t60) ** float(k)
                if tk < t60 * 0.999:
                    secs.append(MO.section(f0, t60, tk, self.fs))
                    used2.append((f0, t60, tk))
            used = used2
        return secs, used, tgt

    # ---- static report (independent of target)
    def _report(self):
        f, fs = self.f, self.fs
        L, R_ = self.data["L"], self.data["R"]
        out = []
        out.append(f"取樣率 {fs} Hz；位置數：左 {len(L['pos'])}、右 {len(R_['pos'])}"
                   f"{'；有左右合併量測' if self.both else '；無左右合併量測'}")
        if min(len(L["pos"]), len(R_["pos"])) < 3:
            out.append("⚠ 位置少於 3 個，修正結果較不穩定。")
        sel = (f >= 200) & (f <= 2000)
        bal = float(np.mean(R_["M"][sel] - L["M"][sel]))
        out.append(f"左右平衡（200–2000 Hz）：右喇叭比左喇叭{'大聲' if bal > 0 else '小聲'} {abs(bal):.1f} dB"
                   + ("　→ 建議在擺位或放大器端調整" if abs(bal) > 1.0 else "（良好）"))
        if self.center:
            dT = self.center["dT"]
            ms = dT / fs * 1000
            cm = dT / fs * 343 * 100
            out.append(f"到達時間差（位置 {self.center['pos']}）：右比左{'晚' if dT > 0 else '早'} {abs(ms):.2f} ms"
                       f"（距離差約 {abs(cm):.0f} cm）" + ("；可勾選「左右時間對齊」補償" if abs(ms) > 0.1 else ""))
        lg = np.geomspace(25, 300, 300)
        for ch, d in (("左", L), ("右", R_)):
            dev = np.interp(lg, f, d["M"] - self.common)
            pk, _ = signal.find_peaks(dev, prominence=3)
            pk = [i for i in pk if dev[i] > 1.0]
            dp, _ = signal.find_peaks(-dev, prominence=3)
            dp = [i for i in dp if dev[i] < -1.0]
            pk = sorted(pk, key=lambda i: -dev[i])[:3]
            dp = sorted(dp, key=lambda i: dev[i])[:2]
            s = "、".join([f"峰 {lg[i]:.0f} Hz ({dev[i]:+.1f} dB)" for i in pk] +
                         [f"谷 {lg[i]:.0f} Hz ({dev[i]:+.1f} dB)" for i in dp])
            out.append(f"{ch}喇叭低頻（25–300 Hz，相對中頻）：{s or '無明顯峰谷'}")
        for ch, d in (("左", L), ("右", R_)):
            if len(d["pos"]) > 1:
                db = np.array([self.sm(H) for H in d["Hs"]])
                sp = db.std(axis=0)
                lo = sp[(f >= 25) & (f <= 300)].mean()
                hi = sp[(f >= 300) & (f <= 3000)].mean()
                out.append(f"{ch}喇叭位置間差異：25–300 Hz {lo:.1f} dB，300–3k Hz {hi:.1f} dB"
                           "（越大代表越難用單一濾波器修正）")
        if self.center:
            ir = self.meas["L"][self.center["pos"]]
            parts = []
            for lab, v in (("全頻", rt60(ir, fs)), ("125 Hz", rt60_band(ir, fs, 125)),
                           ("500 Hz", rt60_band(ir, fs, 500)), ("2 kHz", rt60_band(ir, fs, 2000))):
                parts.append(f"{lab} {v:.2f} s" if v else f"{lab} 無法估計")
            out.append("殘響時間 RT60（粗估）：" + "；".join(parts))
        if self.modes:
            out.append("房間模態（各量測共同的低頻共振，T60＝該頻率的餘音時間）："
                       + "、".join(f"{m['f']:.1f} Hz（{m['t60']:.2f} s）"
                                  for m in sorted(sorted(self.modes, key=lambda m: -m["t60"])[:10], key=lambda m: m["f"]))
                       + (f"；中頻 250 Hz–1 kHz 的正常餘音約 {self.mid_t60:.2f} s" if np.isfinite(self.mid_t60) else ""))
            if "HB" in self.center:
                c = self.center
                band = (f >= 30) & (f <= 5000)
                err = np.sqrt(np.mean((self.sm(c["HB"]) - self.sm(c["HL"] + c["HR"]))[band] ** 2))
                out.append(f"合併量測 vs 左右單獨相加：差 {err:.1f} dB（RMS）"
                           + ("，時序一致" if err < 2.5 else "，偏大：可能是裝置延遲不穩或環境噪音，建議重測"))
        return out

    # ---- filter design for the current target / parameters
    def _mimo(self, p, hs, info):
        """MIMO joint correction with support loudspeakers (Dirac ART style), below p.mimo_fmax (default 150 Hz).

        For each source channel (L programme, R programme) the primary speaker keeps its SISO room-correction
        filter and the *other* speaker gets a support filter.  Both are solved together, per frequency bin, by least
        squares over every position where L and R were measured:

            sum_m | H_m,p (F_p + w dP) + H_m,s (w S) - D_m |^2  + beta |dP|^2 + (beta + mu) |S|^2

        H_m,p / H_m,s: measured responses of the primary / support speaker at position m (same time origin),
        F_p: SISO filter, D_m: the target magnitude with the phase of the primary's own direct sound at that
        position (so stereo timing is kept and the support only cancels what the room adds), w: band weight that
        fades the whole MIMO contribution out above mimo_fmax.  mu grows as mimo_support shrinks (0..1).
        p.mimo_phase (from the mimo_mode setting): 0 = "space" - the target keeps the phase the SISO filter already
        produces, so the support only evens out the level between positions (safe, small headroom cost);
        1 = "decay" - the target has the primary's direct-sound phase, so the support also cancels the room's
        modal decay (Dirac ART behaviour; costs more headroom and may leave common dips deeper).
        Returns (filters per channel, cross filters {"LR": source L -> speaker R, "RL": ...}, used)."""
        prs = [self.pairs[k] for k in sorted(self.pairs)]
        if len(prs) < 2:
            return hs, {}, False
        fs, f, nfft = self.fs, self.f, self.nfft
        fm = float(np.clip(getattr(p, "mimo_fmax", 150.0), 40.0, min(float(p.fmax), 300.0)))
        k1 = int(np.searchsorted(f, fm * 2.0)) + 1
        fk = f[:k1]
        w = R.band_weight(fk, p.fmin, fm, 0.5, 0.75)
        bsk = R.band_strength_curve(fk, p)          # 分頻段校正: the MIMO contribution follows the per-band strength
        if bsk is not None:
            w = w * bsk
        lat0 = (p.taps // 2 / fs) if getattr(p, "phase_mode", "mixed") == "linear" else p.delay_ms * 1e-3
        dch = getattr(p, "delay_by_ch", None)
        strength = float(np.clip(getattr(p, "mimo_support", 1.0), 0.0, 1.0))
        H = {c: np.stack([q["H" + c][:k1] for q in prs]) for c in "LR"}              # M x K
        F = {c: rfft(hs[c], nfft) for c in "LR"}
        energy = np.mean(np.abs(H["L"]) ** 2 + np.abs(H["R"]) ** 2, axis=0) / 2 + TINY
        beta = float(getattr(p, "mimo_beta", 0.05)) * energy
        mu = beta * 20.0 * ((1.0 - strength) / max(strength, 0.05)) ** 2 if strength < 1.0 else 0.0
        if strength <= 0.0:
            mu = beta * 1e6
        band = (fk >= p.fmin) & (fk <= fm)
        mid = (f >= 300) & (f <= 3000)
        out_h, out_x = {}, {}
        for src in "LR":
            oth = "R" if src == "L" else "L"
            # per-channel delay: the primary and its support path are designed with the source channel's delay
            lat = dch[src] * 1e-3 if (dch and getattr(p, "phase_mode", "mixed") == "mixed") else lat0
            Fp = F[src][:k1]
            own = H[src] * Fp[None, :]                                           # what the SISO filter achieves
            # direct-sound arrival of the primary speaker at each position (inside the pair window)
            tau = np.array([q["tau"] + max(0, (-q["dT"] if src == "L" else q["dT"])) / fs for q in prs])
            # target magnitude: the curve target, but never more than ~3 dB above what the SISO design already
            # reaches on average (dips it chose not to fill stay unfilled; per-position nulls can still be filled)
            avg_db = 10 * np.log10(R.oct_smooth(np.mean(np.abs(own) ** 2, axis=0), 1 / 6) + TINY)
            amp = 10 ** (np.minimum(info[src]["tgt"][:k1], avg_db + 3.0) / 20)
            # target phase: the primary's own direct sound inside the MIMO band, blending into the phase the SISO
            # filter already produces where the band fades out (no complex blend of two unrelated solutions)
            u_direct = np.exp(-2j * np.pi * fk[None, :] * (tau[:, None] + lat))
            u_own = own / (np.abs(own) + TINY)
            rho = float(np.clip(getattr(p, "mimo_phase", 1.0), 0.0, 1.0))   # 1 = direct-sound phase (decay control)
            u = (w * rho)[None, :] * u_direct + (1 - w * rho)[None, :] * u_own
            u = u / (np.abs(u) + TINY)
            D = amp[None, :] * u
            resid = D - own
            Ap, As = w[None, :] * H[src], w[None, :] * H[oth]
            a11_0 = np.sum(np.abs(Ap) ** 2, axis=0)
            a22_0 = np.sum(np.abs(As) ** 2, axis=0)
            a12 = np.sum(np.conj(Ap) * As, axis=0)
            b1 = np.sum(np.conj(Ap) * resid, axis=0)
            b2 = np.sum(np.conj(As) * resid, axis=0)
            # gain limits relative to the SISO filter: primary up to 2 dB over its own peak, support up to that peak.
            # Instead of clipping the solution (which breaks the cancellation pattern), the regularisation of a bin
            # is raised until its solution respects the limits, so it shrinks smoothly back towards the SISO filter.
            g_mid = float(np.median(np.abs(F[src][mid]))) + TINY
            pk = max(float(np.abs(Fp[band]).max()) if band.any() else g_mid, g_mid * 10 ** (p.max_boost / 20))
            lim_p, lim_s = pk * 10 ** (2.0 / 20), pk
            prim_pen = 0.0 if getattr(p, "mimo_primary", True) else beta * 1e6
            scale_k = np.ones(k1)
            for _ in range(24):
                a11 = a11_0 + beta * scale_k + prim_pen
                a22 = a22_0 + (beta + mu) * scale_k
                det = a11 * a22 - np.abs(a12) ** 2 + TINY
                dP = (a22 * b1 - a12 * b2) / det
                S = (a11 * b2 - np.conj(a12) * b1) / det
                Wp, Ws = Fp + w * dP, w * S
                bad = (np.abs(Wp) > lim_p) | (np.abs(Ws) > lim_s)
                if not bad.any():
                    break
                scale_k = np.where(bad, scale_k * 2.0, scale_k)
            Wp = Wp * np.minimum(1.0, lim_p / (np.abs(Wp) + TINY))        # safety only; normally inactive now
            Ws = Ws * np.minimum(1.0, lim_s / (np.abs(Ws) + TINY))
            k = p.taps // 5
            fade = 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
            Fn = F[src].copy()
            Fn[:k1] = Wp
            h = np.fft.irfft(Fn, nfft)[:p.taps]
            h[-k:] *= fade
            out_h[src] = h
            Fx = np.zeros_like(Fn)
            Fx[:k1] = Ws
            hx = np.fft.irfft(Fx, nfft)[:p.taps]
            hx[-k:] *= fade
            out_x[src + oth] = hx
        self.mimo_band = (float(p.fmin), fm)
        return out_h, out_x, True

    def _achieved(self, pos, Ft, Fx):
        """Complex response at one measured position for source L, source R and L+R programme (all paths)."""
        q = self.pairs.get(pos)
        if q is None:
            return None
        xLR = Fx.get("LR", 0.0)
        xRL = Fx.get("RL", 0.0)
        aL = q["HL"] * Ft["L"] + q["HR"] * xLR
        aR = q["HR"] * Ft["R"] + q["HL"] * xRL
        return {"L": aL, "R": aR, "LR": aL + aR}

    @staticmethod
    def _band_stats(f, w, before, after, tgt, lo, hi):
        """Same numbers as roomcorr.band_report, from per-position complex spectra (M x K) before/after."""
        sel = (f >= lo) & (f <= hi)

        def stat(Hs):
            db = np.array([10 * np.log10(R.oct_smooth(np.abs(H) ** 2, w) + TINY) for H in Hs])
            avg = 10 * np.log10(R.oct_smooth(np.mean(np.abs(Hs) ** 2, axis=0), w) + TINY)
            e_avg = np.sqrt(np.mean((avg - tgt)[sel] ** 2))
            e_pos = np.mean([np.sqrt(np.mean((x - tgt)[sel] ** 2)) for x in db])
            return e_avg, e_pos
        return stat(before), stat(after)

    def curves_for(self, ds, kind, pos):
        """(before, after) in dB relative to the mid-band level for one cell of the measurement matrix."""
        f = self.f
        Fx = getattr(ds, "Fx", {}) or {}
        if kind in ("L", "R"):
            d = self.data[kind]
            if pos not in d["pos"]:
                return None
            H = d["Hs"][d["pos"].index(pos)]
            b = self.sm(H)
            ach = self._achieved(pos, ds.Ft, Fx) if Fx else None
            a = self.sm(ach[kind]) if ach is not None else self.sm(H * ds.Ft[kind])
            ref = self.common
        else:
            q = self.pairs.get(pos)
            if q is None:
                return None
            b = self.sm(q["HB"] if "HB" in q else q["HL"] + q["HR"])
            a = self.sm(self._achieved(pos, ds.Ft, Fx)["LR"])
            ref = float(b[(f >= 300) & (f <= 3000)].mean())
            a = a - float(a[(f >= 300) & (f <= 3000)].mean()) + 0.0
        return b - ref, a - ref if kind in ("L", "R") else a

    def design(self, p):
        fs, f, nfft = self.fs, self.f, self.nfft
        hs, info, Ft, hx, Fx = {}, {}, {}, {}, {}
        modal_used = {}
        mw, ew = getattr(p, "mag_window", None), getattr(p, "ep_window", None)
        data = self.data_for(*mw) if mw else self.data
        common = float(np.mean([data[c]["ref"] for c in "LR"])) if mw else self.common
        under = None
        if getattr(p, "target_under", False):        # added (Acourate-style): target just under the measured curves
            shift = R.target_under_shift(f, [R.measured_db(f, data[c], p) for c in "LR"], common + R.target_db(f, p),
                                         float(p.fmin), float(p.fmax),
                                         float(getattr(p, "target_under_pct", 20.0)) / 100.0)
            common = common - shift
            under = shift
            # cut only (Acourate: everything under the target is left alone); a downward shift is just a level
            # offset, so design_filter widens max_cut by it
            p = SimpleNamespace(**dict(vars(p), under_shift=shift, max_boost=0.0))
        dch = getattr(p, "delay_by_ch", None) if getattr(p, "phase_mode", "mixed") == "mixed" else None
        for ch in "LR":
            pc = SimpleNamespace(**dict(vars(p), delay_ms=dch[ch])) if dch else p    # added: per-channel delay
            d = data[ch]
            if getattr(p, "guard_thd", False) and self.thd.get(ch):
                d = dict(d, thd=self.thd[ch])        # added: distortion guard data for design_filter
            if ew:                                   # DRC-style: excess phase from a shorter window than the magnitude
                de = self.data_for(*ew)[ch]
                d = dict(d, Hv=de["Hv"], coh=de["coh"])
            secs = []
            if getattr(p, "modal", False) and self.modes_ch.get(ch):
                secs, used, tgt = self.modal_sections(p, ch)
                if secs:
                    modal_used[ch] = dict(modes=used, target=tgt)
            if secs:
                # design the magnitude / phase correction on the response *after* modal EQ, so the two do not
                # both cut the same peak; the final filter is the cascade of both
                Mf = MO.response(secs, f, fs)
                d2 = R.prep(f, d["Hs"] * Mf[None, :], self.base, d.get("wts"))
                d2["pos"] = d["pos"]
                if "thd" in d:
                    d2["thd"] = d["thd"]
                if ew:
                    de = self.data_for(*ew)[ch]
                    d2["Hv"], d2["coh"] = de["Hv"] * Mf, de["coh"]
                h, info[ch] = R.design_filter(f, d2, fs, nfft, pc, common)
                h = np.fft.irfft(rfft(h, nfft) * Mf, nfft)[:p.taps]
                k = p.taps // 5
                h[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
                hs[ch] = h
            else:
                hs[ch], info[ch] = R.design_filter(f, d, fs, nfft, pc, common)
        mimo_used = False
        if getattr(p, "mimo", False):
            hs, hx, mimo_used = self._mimo(p, hs, info)
        pad = {"L": 0, "R": 0}
        if dch:                                  # added: pad the shorter-delay channel (and the support paths it
            for ch in "LR":                      # feeds) so both channels reach the same total latency
                pad[ch] = int(round((p.delay_ms - dch[ch]) * 1e-3 * fs))
                if pad[ch] > 0:
                    hs[ch] = np.concatenate([np.zeros(pad[ch]), hs[ch]])[:p.taps]
            for key in list(hx):
                if pad[key[0]] > 0:
                    hx[key] = np.concatenate([np.zeros(pad[key[0]]), hx[key]])[:p.taps]
        phase_info = None
        if any(getattr(p, k, False) for k in ("xo_phase", "vba", "ap_match")):   # added: all-pass / VBA steps
            import roomcorr_phase as PH
            hs, hx, phase_info = PH.phase_stage(self, p, hs, hx, nfft)
        shift = {"L": 0, "R": 0}
        if p.time_align and self.center:
            dT = self.center["dT"]
            if dT > 0:
                shift["L"] = dT
            elif dT < 0:
                shift["R"] = -dT
        for ch in "LR":
            if shift[ch]:
                hs[ch] = np.concatenate([np.zeros(shift[ch]), hs[ch]])[:p.taps]
            Ft[ch] = rfft(hs[ch], nfft)
        for key in list(hx):                     # cross filters carry the time alignment of their *source* channel
            if shift[key[0]]:
                hx[key] = np.concatenate([np.zeros(shift[key[0]]), hx[key]])[:p.taps]
            Fx[key] = rfft(hx[key], nfft)
        band = (f >= 20) & (f <= 20000)
        peak = {}
        for ch in "LR":                          # per speaker output: own path alone, or own + cross path for mono content
            oth = "R" if ch == "L" else "L"
            x = Fx[oth + ch][band] if (oth + ch) in Fx else 0.0
            peak[ch] = np.maximum(np.abs(Ft[ch][band]), np.abs(Ft[ch][band] + x))
        gmax = max(float(peak[c].max()) for c in "LR")
        scale = min(1.0, 10 ** (-p.headroom / 20) / gmax)
        risk0 = self.clip_risk(Ft, 1.0, Fx)
        if getattr(p, "headroom_mode", "原本") == "建議":   # DRCDesigner recommended pre-attenuation instead of the raw peak
            scale = min(1.0, 10 ** (-(risk0["recommended"] + p.headroom) / 20))
        risk = self.clip_risk(Ft, scale, Fx)
        risk["unscaled_required"], risk["unscaled_recommended"] = risk0["required"], risk0["recommended"]
        risk["raw_peak_db"] = 20 * np.log10(gmax + TINY)
        risk["l1_db"] = {c: 20 * np.log10((np.sum(np.abs(hs[c])) + sum(np.sum(np.abs(v)) for k, v in hx.items()
                                                                        if k[1] == c)) * scale + TINY) for c in "LR"}
        tgt_rel = R.target_db(f, p)
        per = {}
        prs = sorted(self.pairs)
        for ch in "LR":
            d = data[ch]
            if mimo_used and prs:
                before = np.stack([self.pairs[q]["H" + ch] for q in prs])
                after_c = np.stack([self._achieved(q, Ft, Fx)[ch] for q in prs])
                after = 10 * np.log10(R.oct_smooth(np.mean(np.abs(after_c) ** 2, axis=0), d["w"]) + TINY)
                st_lo = self._band_stats(f, d["w"], before, after_c, info[ch]["tgt"], p.fmin, 300)
                st_hi = self._band_stats(f, d["w"], before, after_c, info[ch]["tgt"], 300, p.fmax)
            else:
                after = 10 * np.log10(R.oct_smooth(R.power_avg(d) * np.abs(Ft[ch]) ** 2, d["w"]) + TINY)
                st_lo = R.band_report(f, d, Ft[ch], info[ch]["tgt"], p.fmin, 300)
                st_hi = R.band_report(f, d, Ft[ch], info[ch]["tgt"], 300, p.fmax)
            per[ch] = dict(before=d["M"] - common, after=after - common,
                           stats_lo=st_lo, stats_hi=st_hi, loss=info[ch]["loss"])
        comb = None
        if self.center:
            c = self.center
            before = self.sm(c["HL"] + c["HR"])
            sel = (f >= p.ref_band[0]) & (f <= p.ref_band[1])
            ref_c = float(before[sel].mean())
            comb = dict(before=before - ref_c, after=self.sm(self._achieved(c["pos"], Ft, Fx)["LR"]) - ref_c)
            comb["after"] = comb["after"] - (comb["after"][sel].mean())      # show relative to its own mid-band level
            if "HB" in c:
                comb["measured"] = self.sm(c["HB"]) - float(self.sm(c["HB"])[sel].mean())
        mimo_stats = self._mimo_stats(p, Ft, Fx) if mimo_used else None
        return SimpleNamespace(h={c: hs[c] * scale for c in "LR"}, hx={k: v * scale for k, v in hx.items()},
                               scale=scale, shift=shift, per=per, comb=comb, tgt_rel=tgt_rel, params=p, Ft=Ft, Fx=Fx,
                               mimo_used=mimo_used, mimo_stats=mimo_stats, info=info, modal_used=modal_used,
                               decay=self._decay_stats(hs, hx) if modal_used else None, risk=risk,
                               phase_info=phase_info, under=under, delay_pad=pad)

    def _decay_stats(self, hs, hx):
        """Predicted low-frequency ringing at the centre position, before and after the filters:
        {ch: (median_ms_before, median_ms_after, worst_before, worst_after)}."""
        from scipy.signal import fftconvolve
        import roomcorr_tf as T
        c = self.center
        if not c:
            return None
        out = {}
        for ch in "LR":
            oth = "R" if ch == "L" else "L"
            ir = np.asarray(self.meas[ch][c["pos"]], float)
            y = fftconvolve(ir, hs[ch])
            if (ch + oth) in hx and c["pos"] in self.meas[oth]:
                x = fftconvolve(np.asarray(self.meas[oth][c["pos"]], float), hx[ch + oth])
                n = max(len(y), len(x))
                y = np.pad(y, (0, n - len(y))) + np.pad(x, (0, n - len(x)))
            b, bw = T.modal_decay(ir, self.fs)
            a, aw = T.modal_decay(y, self.fs)
            out[ch] = (b, a, bw, aw)
        return out

    def _mimo_stats(self, p, Ft, Fx):
        """Spread across positions (dB) in the MIMO band and predicted modal decay at the centre: SISO-only part vs
        with support paths.  Used for the design report."""
        f = self.f
        lo, hi = getattr(self, "mimo_band", (p.fmin, 150.0))
        sel = (f >= lo) & (f <= hi)
        prs = sorted(self.pairs)
        if len(prs) < 2:
            return None
        out = {}
        for src in "LR":
            own = np.stack([self.pairs[q]["H" + src] * Ft[src] for q in prs])
            full = np.stack([self._achieved(q, Ft, Fx)[src] for q in prs])

            def spread(Hs):
                db = np.array([10 * np.log10(R.oct_smooth(np.abs(H) ** 2, 1 / 6) + TINY) for H in Hs])
                return float(db[:, sel].std(axis=0).mean())
            out["spread_" + src] = (spread(own), spread(full))
        sup = {k: 20 * np.log10(np.abs(v[sel]).max() / (np.abs(Ft[k[0]][sel]).max() + TINY) + TINY) for k, v in Fx.items()}
        out["support_db"] = sup
        return out

    def phase_capacity(self, p):
        """Report line: below which frequency the mixed-phase excess-phase correction needs more pre-response than the
        filter delay holds (so it gets cut off).  The time-reversed correction of an excess phase seen through an
        N-cycle window reaches up to N / f (at most the window's time limit) before the main peak."""
        if getattr(p, "phase_mode", "mixed") != "mixed" or not p.phase_fmax or p.phase_fmax <= 0:
            return None
        ew = getattr(p, "ep_window", None)
        cyc, tmax = (ew if ew else (self.base.cycles, self.base.tmax))
        delay = p.delay_ms * 1e-3
        if tmax <= delay or delay <= 0:
            return None
        f_full = cyc / delay
        if f_full <= p.fmin:
            return None
        where = (f"整個相位修正範圍（{p.fmin:.0f}–{p.phase_fmax:.0f} Hz）" if f_full >= p.phase_fmax
                 else f"約 {f_full:.0f} Hz 以下")
        return (f"相位修正容量：相位視窗 {cyc:g} 週期、濾波器延遲 {p.delay_ms:.0f} ms → {where}的相位修正需要比延遲更長的"
                "預響應，超出的部分會被截掉（這也是預振鈴與相位修正不完整的來源）；可打開「相位修正改用較短視窗」或加長延遲")

    def design_text(self, ds):
        p = ds.params
        out = []
        for ch, name in (("L", "左"), ("R", "右")):
            r = ds.per[ch]
            (b1, bp1), (a1, ap1) = r["stats_lo"]
            (b2, bp2), (a2, ap2) = r["stats_hi"]
            out.append(f"{name}喇叭 與目標的 RMS 誤差：{p.fmin:.0f}–300 Hz {b1:.1f} → {a1:.1f} dB；"
                       f"300–{p.fmax:.0f} Hz {b2:.1f} → {a2:.1f} dB（預測，平均響應）")
        lat = p.taps / 2 / self.fs * 1000 if getattr(p, "phase_mode", "mixed") == "linear" else p.delay_ms
        dch = getattr(p, "delay_by_ch", None)
        if dch and getattr(p, "phase_mode", "mixed") == "mixed":
            pd = getattr(ds, "delay_pad", {}) or {}
            padded = [f"{'左' if c == 'L' else '右'}聲道前面補 {pd[c] / self.fs * 1000:.0f} ms" for c in "LR" if pd.get(c)]
            out.append(f"左右分別延遲：左 {dch['L']:.0f} ms、右 {dch['R']:.0f} ms 設計"
                       + (f"，{'、'.join(padded)}（含 MIMO 支援濾波器）" if padded else "")
                       + f"，兩聲道總延遲都是 {p.delay_ms:.0f} ms")
        bo = [ds.info[c].get("bass_off", 0.0) for c in "LR"]
        if getattr(p, "keep_bass", False):
            out.append(f"低頻音量基準：保留原本低頻能量（目標在 300 Hz 以下平移 左 {bo[0]:+.1f}、右 {bo[1]:+.1f} dB，"
                       "削峰與補谷在低頻互相抵銷，整體低音量不變）")
        if getattr(ds, "mimo_used", False):
            lo, hi = getattr(self, "mimo_band", (p.fmin, 150.0))
            ms = getattr(ds, "mimo_stats", None) or {}
            sp = [ms.get("spread_" + c) for c in "LR"]
            sup = ms.get("support_db", {})
            mode = "餘音控制" if getattr(p, "mimo_phase", 0.0) >= 0.5 else "空間一致"
            txt = (f"MIMO 支援喇叭（{lo:.0f}–{hi:.0f} Hz，{mode}）：左聲道由右喇叭支援（最大 {sup.get('LR', 0):+.0f} dB）、"
                   f"右聲道由左喇叭支援（最大 {sup.get('RL', 0):+.0f} dB）")
            if all(sp):
                txt += f"；位置間差異 左 {sp[0][0]:.1f} → {sp[0][1]:.1f} dB、右 {sp[1][0]:.1f} → {sp[1][1]:.1f} dB（只用自己的濾波器 → 加上支援）"
            out.append(txt)
        gtxt = []
        for ch, nm in (("L", "左"), ("R", "右")):
            gd = (ds.info.get(ch) or {}).get("guard") or {}
            if not gd:
                continue
            parts = []
            if "pre_scale" in gd:
                wb = gd.get("pre_band")
                band = f"，最嚴重在 {wb:g} Hz 頻段" if wb else ""
                kind = "可聽預振鈴" if gd.get("pre_kind", "acoustic") == "acoustic" else "濾波器本身的預振鈴"
                sc = gd.get("pre_scales")
                if sc and any(v < 1.0 for v in sc.values()):
                    keep = "、".join(f"{fc:g} Hz {v * 100:.0f}%" for fc, v in sorted(sc.items()))
                    parts.append(f"{kind} {gd['pre_before']:.0f}→{gd['pre_after']:.0f} dB（分頻段保留相位修正：{keep}）")
                elif gd["pre_scale"] < 1.0:
                    parts.append(f"{kind} {gd['pre_before']:.0f}→{gd['pre_after']:.0f} dB（相位修正縮小到 {gd['pre_scale'] * 100:.0f}%{band}）")
                else:
                    parts.append(f"{kind} {gd['pre_before']:.0f} dB（在上限內{band}）")
                if "pre_self_before" in gd:
                    parts.append(f"濾波器本身的預振鈴 {gd['pre_self_before']:.0f}→{gd['pre_self_after']:.0f} dB")
            if gd.get("mag_scale", 1.0) < 1.0:
                keep = "、".join(f"{fc:g} Hz {v * 100:.0f}%" for fc, v in sorted(gd.get("mag_scales", {}).items()))
                parts.append(f"相位修正放不進濾波器延遲，幅度偏離設計值 {gd['mag_before']:.1f}→{gd['mag_after']:.1f} dB"
                             f"（最嚴重在 {gd['mag_hz']:.0f} Hz；分頻段保留相位修正：{keep}）")
            if gd.get("bass_hz", 0) > 0:
                parts.append(f"{gd['bass_hz']:.0f} Hz 以下只削不補")
            if "thd_lo" in gd:
                parts.append(f"失真保護：{gd['thd_lo']:.0f}–{gd['thd_hi']:.0f} Hz 減少提升"
                             + (f"（其中 {gd['thd_zero'] * 100:.0f}% 不提升）" if gd.get("thd_zero", 0) > 0.01 else ""))
            if gd.get("boost_before", 0) - gd.get("boost_after", 0) > 0.3:
                parts.append(f"最大提升 {gd['boost_before']:.1f}→{gd['boost_after']:.1f} dB")
            if gd.get("conf_used") and gd.get("conf_low", 0) > 0.01:
                parts.append(f"{gd['conf_low'] * 100:.0f}% 的頻段因各位置不一致而減少修正")
            if parts:
                gtxt.append(f"{nm}：" + "、".join(parts))
        if gtxt:
            out.append("保護機制：" + "；".join(gtxt))
        mu = getattr(ds, "modal_used", None) or {}
        if mu:
            parts = []
            for ch, nm in (("L", "左"), ("R", "右")):
                if ch in mu:
                    parts.append(f"{nm}：" + "、".join(f"{f0:.1f} Hz {t0:.2f}→{t1:.2f} s" for f0, t0, t1 in mu[ch]["modes"]))
            txt = "模態等化（目標餘音 " + f"{list(mu.values())[0]['target']:.2f} s）：" + "；".join(parts)
            dc = getattr(ds, "decay", None)
            if dc:
                txt += "；預測中央位置 30–250 Hz 餘音（降 20 dB）" + "、".join(
                    f"{nm} {dc[ch][0]:.0f}→{dc[ch][1]:.0f} ms（最長 {dc[ch][2]:.0f}→{dc[ch][3]:.0f}）"
                    for ch, nm in (("L", "左"), ("R", "右")) if ch in dc)
            out.append(txt)
            if getattr(ds, "mimo_used", False) and getattr(p, "mimo_phase", 0.0) < 0.5:
                out.append("提示：MIMO「空間一致」會為了讓各位置音量一致而讓支援喇叭也激發模態，抵銷部分模態等化的餘音改善；"
                           "若以縮短餘音為主，可只開模態等化，或把 MIMO 改成「餘音控制」。")
        elif getattr(p, "modal", False):
            out.append("模態等化：沒有找到明顯比正常餘音長的房間模態，未加入。")
        if getattr(p, "env_smooth", False):
            out.append(f"包絡平滑：量測曲線改用追峰、跨谷的包絡（寬度 {getattr(p, 'env_width', 1 / 3):.2f} 倍頻程），"
                       "只削峰、不去補隨位置變化的凹陷")
        if getattr(p, "band_strength", False):
            out.append(f"分頻段校正：{p.bs_f1:.0f} Hz 以下 {p.bs_low:.0f}%，到 {p.bs_f2:.0f} Hz 漸變為 {p.bs_mid:.0f}%，"
                       f"到校正上限 {p.fmax / 1000:g} kHz 漸變為 {p.bs_high:.0f}%（幅度、相位與模態等化都依此比例）")
        if getattr(ds, "under", None) is not None:
            f = self.f
            lg = np.geomspace(max(p.fmin, 10.0), min(p.fmax, f[-1]), 400)
            share = [float(np.mean(np.interp(lg, f, ds.info[c]["corr"]) < -0.5)) * 100 for c in "LR"]
            out.append(f"目標放在量測下方（只削不補）：目標{'下移' if ds.under >= 0 else '上移'} {abs(ds.under):.1f} dB；"
                       f"在目標以下、不修正的頻段 左 {100 - share[0]:.0f}%、右 {100 - share[1]:.0f}%")
        cap = self.phase_capacity(p)
        if cap:
            out.append(cap)
        out.append(f"濾波器整體增益 {20 * np.log10(ds.scale):.1f} dB；延遲約 {lat:.0f} ms"
                   + ("；已啟用 MIMO 聯合校正" if getattr(ds, "mimo_used", False) else "")
                   + (f"；時間對齊：延遲{'左' if ds.shift['L'] else '右'}聲道 "
                      f"{max(ds.shift.values()) / self.fs * 1000:.2f} ms" if any(ds.shift.values()) else ""))
        out += self._extra_text(ds)
        return out

    def _extra_text(self, ds):
        p, out = ds.params, []
        rk = getattr(ds, "risk", None)
        if rk:
            l1 = max(rk["l1_db"].values())
            out.append(f"削波風險（ERB 平滑後的濾波器增益）：需要預先衰減 {rk['unscaled_required']:.1f} dB、建議 "
                       f"{rk['unscaled_recommended']:.1f} dB（原始峰值 {rk['raw_peak_db']:+.1f} dB）；套用後最高 "
                       f"{max(rk['curve'][c][(self.f >= 20) & (self.f <= 20000)].max() for c in 'LR'):+.1f} dB，"
                       f"任意訊號最壞情況 {l1:+.1f} dB"
                       + ("；餘量模式：建議值" if getattr(p, "headroom_mode", "原本") == "建議" else ""))
        extra = []
        st = None
        for k, v in STRENGTHS.items():
            if getattr(p, "mag_window", None) == v["mag"]:
                st = k
        if st:
            extra.append(f"校正強度「{st}」")
        ew = getattr(p, "ep_window", None)
        if ew:
            extra.append(f"相位視窗 {ew[0]:g} 週期／最長 {ew[1] * 1000:.0f} ms")
        pre, post = getattr(p, "fd_pre_cycles", None), getattr(p, "fd_post_cycles", None)
        if pre is not None:
            extra.append(f"頻率相依預振鈴截斷 {pre:g} 週期")
        if post is not None:
            extra.append(f"頻率相依後振鈴截斷 {post:g} 週期")
        if extra:
            out.append("新增功能：" + "、".join(extra))
        pi = getattr(ds, "phase_info", None)
        if pi:
            for ln in pi["log"]:
                out.append("相位工具：" + ln)
        if getattr(self, "cal_minphase", False):
            out.append("麥克風校正：使用最小相位版本（同時修正麥克風相位）")
        return out


# ====================================================================== auto optimisation
AUTO_TARGET = [(20.0, 0.0), (200.0, 0.0), (1000.0, 0.0), (10000.0, -1.5), (20000.0, -3.0)]


def _band_rms(f, y, lo, hi):
    sel = (f >= lo) & (f <= hi)
    return float(np.sqrt(np.mean(y[sel] ** 2))) if sel.any() else 0.0


def auto_settings(an, settings, conservative=0.5, progress=None):
    """Derive filter settings from the measured data and pick the best of a few candidates.
    Returns (new_settings, summary_lines).  conservative 0..1: 0 = correct as much as possible, 1 = gentle."""
    f = an.f
    s = dict(settings)
    L, Rr = an.data["L"], an.data["R"]
    lines = []
    # --- how low do the speakers go?  lowest f where both channels stay within 10 dB of mid-band
    fmin = 25.0
    for fc in np.geomspace(20, 80, 40):
        sel = (f >= fc / 1.1) & (f <= fc * 1.1)
        ok = all(np.mean(d["M"][sel] - an.common) > -10 for d in (L, Rr))
        if ok:
            fmin = max(20.0, float(fc) * 1.1)
            break
        fmin = float(fc) * 1.1
    fmin = float(np.clip(round(fmin / 5) * 5, 20, 60))
    # --- is the HF data usable?  average level and spread between positions in 8-16 kHz
    hf_ok = True
    for d in (L, Rr):
        sel = (f >= 8000) & (f <= 16000)
        if np.mean(d["M"][sel] - an.common) < -18:
            hf_ok = False
        if len(d["pos"]) > 1:
            db = np.array([10 * np.log10(R.oct_smooth(np.abs(H) ** 2, 1 / 3) + 1e-12) for H in d["Hs"]])
            if db[:, sel].std(axis=0).mean() > 6:
                hf_ok = False
    fmax = 16000.0 if hf_ok else 5000.0
    # 校正範圍: the user's own range is kept and every candidate is computed with it (owner request); the values
    # derived from the measurement above are only reported as suggestions.
    fmin_sug, fmax_sug = fmin, fmax
    fmin, fmax = float(settings.get("fmin", fmin_sug)), float(settings.get("fmax", fmax_sug))
    # --- consistency between positions at LF decides how hard we may cut
    spread = []
    for d in (L, Rr):
        if len(d["pos"]) > 1:
            db = np.array([10 * np.log10(R.oct_smooth(np.abs(H) ** 2, 1 / 6) + 1e-12) for H in d["Hs"]])
            sel = (f >= fmin) & (f <= 300)
            spread.append(float(db[:, sel].std(axis=0).mean()))
    spread = float(np.mean(spread)) if spread else 4.0
    npos = min(len(L["pos"]), len(Rr["pos"]))
    # --- time alignment if the arrival difference is clearly measurable
    align = bool(an.center and abs(an.center["dT"]) / an.fs * 1000 > 0.15)
    boost = float(np.interp(conservative, [0, 1], [8, 4]))
    s.update(fmin=fmin, fmax=fmax, max_boost=round(boost, 1), limit_boost=True, dip=10.0, phase="mixed",
             phase_fmax=400.0, decay=True, mimo=bool(settings.get("mimo", False)), modal=bool(settings.get("modal", False)),
             align=align)
    # 目標曲線: every candidate is designed for the user's own target (preset / dragged points / sliders) and the
    # target is never replaced (owner request: all filter computations follow the target curve).  Earlier versions
    # reset the sliders and swapped in AUTO_TARGET here.
    locked = bool(settings.get("target_locked", False))
    # --- candidate search: how much to cut, how fine to follow the curve
    cuts = [9.0, 12.0, 15.0] if spread < 5 else [6.0, 9.0, 12.0]
    smooths = [1 / 6, 1 / 12] if npos >= 3 else [1 / 6, 1 / 3]
    # added: overall-score mode also tries how far up the phase is corrected and the decay control, and judges every
    # candidate by frequency response / low-frequency decay / impulse / group delay / L+R summation (weights)
    use_score = bool(settings.get("auto_score", False)) and an.center is not None
    phs, decs = ([400.0, 200.0, 0.0], [True, False]) if use_score else ([None], [None])
    score_before, score_best = None, None
    best = None
    k, n = 0, len(cuts) * len(smooths) * len(phs) * len(decs)
    for cut, sm, ph, dc in itertools.product(cuts, smooths, phs, decs):
        k += 1
        if progress:
            progress(f"自動最佳化：試算 {k}/{n}…")
        cand = dict(s, max_cut=cut, smooth=sm)
        if ph is not None:
            cand["phase_fmax"] = ph
        if dc is not None:
            cand["decay"] = dc
        ds = an.design(params_from_settings(cand))
        if use_score:
            if score_before is None:
                score_before = _score_metrics(an, None, ds)
            parts = _score_parts(score_before, _score_metrics(an, ds, ds))
            used = sum(float(np.mean(np.abs(ds.info[ch]["corr"]))) / 10 for ch in "LR")
            cost = _score_total(parts, score_weights(settings)) + 0.1 * conservative * used
            if best is None or cost < best[0]:
                best, score_best = (cost, cand, ds), parts
            continue
        cost, used = 0.0, 0.0
        bs = R.band_strength_curve(f, ds.params)     # 分頻段校正: judged against the per-band intended response
        for ch in "LR":
            r = ds.per[ch]
            tgt = ds.tgt_rel
            if bs is not None:                       # (high band kept as measured is not an error)
                tgt = R.band_strength_intended(f, r["before"], tgt, bs, ds.params.ref_band)
            e_lo = _band_rms(f, r["after"] - tgt, fmin, 300)
            e_hi = _band_rms(f, r["after"] - tgt, 300, fmax)
            (_, _), (_, pos_lo) = r["stats_lo"]
            cost += 0.6 * e_lo + 0.4 * pos_lo + 0.5 * e_hi
            used += float(np.mean(np.abs(ds.info[ch]["corr"]))) / 10
        cost += conservative * used
        if best is None or cost < best[0]:
            best = (cost, cand, ds)
    cost, cand, ds = best
    base = an.design(params_from_settings(settings)) if progress else None
    for ch, nm in (("L", "左"), ("R", "右")):
        r = ds.per[ch]
        (b_avg, b_pos), (a_avg, a_pos) = r["stats_lo"]
        (b2, _), (a2, _) = r["stats_hi"]
        lines.append(f"{nm}聲道：{fmin:.0f}–300 Hz 誤差 {b_avg:.1f} → {a_avg:.1f} dB（各位置 {b_pos:.1f} → {a_pos:.1f}）；"
                     f"300 Hz–{fmax / 1000:g} kHz {b2:.1f} → {a2:.1f} dB")
    lines.append(f"選定：修正 {fmin:.0f} Hz–{fmax / 1000:g} kHz，最大提升 {cand['max_boost']:g} dB，最大衰減 {cand['max_cut']:g} dB，"
                 f"平滑 1/{round(1 / cand['smooth'])} oct，位置間差異 {spread:.1f} dB"
                 + ("，啟用左右時間對齊" if align else ""))
    lines.append(f"校正範圍：沿用你的設定 {fmin:.0f} Hz–{fmax / 1000:g} kHz（量測資料建議 {fmin_sug:.0f} Hz–{fmax_sug / 1000:g} kHz"
                 + ("；高頻資料可能不可靠" if not hf_ok else "") + "）")
    lines.append("目標曲線：" + ("已確定，" if locked else "") + "沿用你設定的目標曲線設計（自動最佳化不更改目標曲線）")
    if R.band_strength_curve(f, ds.params) is not None:
        lines.append(f"分頻段校正：每組候選都依頻段強度設計與評分（{cand.get('bs_f1', 200.0):g} Hz 以下 "
                     f"{cand.get('bs_low', 100.0):g}%、{cand.get('bs_f2', 500.0):g} Hz {cand.get('bs_mid', 50.0):g}%、"
                     f"校正上限 {cand.get('bs_high', 0.0):g}%；保留原本聲音的頻段不算誤差）")
    if score_best is not None:
        w = score_weights(settings)
        names = dict(freq="頻率響應", decay="低頻衰減", impulse="Impulse", gd="Group Delay", coherence="左右合成")
        tot = sum(w.values()) or 1.0
        lines.append("綜合評分（" + "、".join(f"{names[k]} {w[k] / tot * 100:.0f}%" for k in names if w.get(k, 0) > 0)
                     + f"）：總分 {_score_total(score_best, w):.2f}（修正前＝1，越小越好）；"
                     + "、".join(f"{names[k]} {score_best[k]:.2f}" for k in names if k in score_best))
        if score_weights_zero(settings):
            lines.append("綜合評分：五項比重都是 0，改用預設比重（30/25/15/15/15）")
        lines.append(f"綜合評分選定：相位修正到 {cand['phase_fmax']:.0f} Hz"
                     + ("、低頻衰減控制開" if cand.get("decay") else "、低頻衰減控制關") + f"（共試算 {n} 組）")
    return cand, lines, ds


def score_weights(settings):
    """The overall-score weights from the settings (自動最佳化 / 綜合評分)."""
    w = dict(freq=float(settings.get("auto_w_freq", 30.0)), decay=float(settings.get("auto_w_decay", 25.0)),
             impulse=float(settings.get("auto_w_impulse", 15.0)), gd=float(settings.get("auto_w_gd", 15.0)),
             coherence=float(settings.get("auto_w_coh", 15.0)))
    if not any(v > 0 for v in w.values()):   # all zero: nothing to score by → fall back to the defaults
        w = dict(SCORE_DEFAULTS)
    return w


SCORE_DEFAULTS = dict(freq=30.0, decay=25.0, impulse=15.0, gd=15.0, coherence=15.0)


def score_weights_zero(settings):
    """True when the user set every overall-score weight to 0 (score_weights then uses the defaults)."""
    return not any(float(settings.get(k, d)) > 0 for k, d in
                   (("auto_w_freq", 30.0), ("auto_w_decay", 25.0), ("auto_w_impulse", 15.0),
                    ("auto_w_gd", 15.0), ("auto_w_coh", 15.0)))


def _score_metrics(an, ds, ref):
    """Measured (ds None: no correction) or predicted (with ds's filters) metrics at the measurement positions,
    as the FIR tool's evaluation table computes them: RMS deviation, decay, pre-ringing / D50, group delay, L+R."""
    import roomcorr_firopt as FO
    kw = band_model_args(an, ref)                  # 分頻段校正: deviations measured from the per-band intended response
    if ds is None:
        u = np.zeros(int(ref.h["L"].shape[0]))
        u[0] = 1.0
        m = FO.Model(an, {"L": u, "R": u}, ref.tgt_rel, an.fs, **kw)
    else:
        m = FO.Model(an, ds.h, ds.tgt_rel, an.fs, hx=getattr(ds, "hx", None) or None, **kw)
    return m.metrics([], int(ref.h["L"].shape[0]))


def band_model_args(an, ds):
    """FIR-tool model arguments for 分頻段校正: per channel the response the design intends (measured + strength x
    (target - measured)) and the strength itself as a weight, so later optimisation does not fill in what the per-band
    design deliberately leaves as the speaker sounds.  {} when the design has it off (the model is then unchanged)."""
    bs = R.band_strength_curve(an.f, ds.params)
    if bs is None:
        return {}
    return dict(tgt_ch={c: R.band_strength_intended(an.f, ds.per[c]["before"], ds.tgt_rel, bs, ds.params.ref_band)
                        for c in "LR"}, wband=bs)


def _score_parts(before, after):
    import roomcorr_firopt as FO
    return FO.score_parts(before, after)


def _score_total(parts, w):
    import roomcorr_firopt as FO
    return FO.total_score(parts, w)
