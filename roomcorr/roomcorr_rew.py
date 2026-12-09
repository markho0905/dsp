"""roomcorr_rew.py - added: use measurements made in Room EQ Wizard (REW) instead of RoomCorr's own sweeps.

Sources
  * the REW program itself, through its API (REW 5.20+: Preferences -> API -> "Start server", default port 4735).
    Impulse responses are fetched un-normalised (?normalised=false) so the levels of L / R / positions stay relative,
    with REW's time axis (startTime), so the timing between speakers measured with a timing reference is kept.
  * files exported from REW: "Export impulse response as text" (.txt: carries sample interval and start time) or
    "Export impulse response as WAV" (.wav: no time information; every file is taken to start at the same moment).

to_session() writes the impulse responses into an ordinary RoomCorr measurement session (the same .npz files the
sweep measurement writes), so analysis, filter design and export work on it unchanged.  The session remembers that
it came from REW and whether REW already applied the microphone calibration (then RoomCorr does not apply it again).
Nothing here is used unless the user opens 「匯入 REW…」 on the measurement page."""
import base64
import json
import os
import re
import urllib.error
import urllib.request
from math import gcd

import numpy as np
from scipy import signal
from scipy.io import wavfile

DEFAULT_API = "http://localhost:4735"
MAX_POS = 99                 # RoomCorr stores any number of positions; the analysis averages all of them
PRE_S = 0.1                  # keep this much before time 0 (REW's t = 0 is the timing reference / the peak)


class RewError(Exception):
    pass


# ------------------------------------------------------------------------------------------------ REW API
def _get(url, timeout=10.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RewError("連不到 REW。請確認 REW 已開啟，並在 REW 的「Preferences → API」按「Start server」"
                       f"（預設埠 4735）。\n（{getattr(e, 'reason', e)}）") from e
    except (ValueError, OSError) as e:
        raise RewError(f"REW 回傳的資料無法讀取：{e}") from e


def api_list(base=DEFAULT_API):
    """Measurements currently loaded in REW: list of dicts (id, title, fs, timing, date, snr, spl_offset)."""
    d = _get(base.rstrip("/") + "/measurements", timeout=5.0)
    out = []
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d, 1)):
        v = v or {}
        out.append(dict(id=str(k), title=str(v.get("title", f"測量 {k}")), fs=float(v.get("sampleRate") or 0),
                        timing=str(v.get("timingReference", "")), date=str(v.get("date", "")),
                        snr=v.get("signalToNoisedB"), spl_offset=float(v.get("splOffsetdB") or 0.0)))
    return out


def decode_data(data):
    """REW sends sample arrays as Base64 big-endian float32 (older builds: a JSON list)."""
    if isinstance(data, list):
        return np.asarray(data, float)
    return np.frombuffer(base64.b64decode(data), ">f4").astype(float)


def api_ir(mid, base=DEFAULT_API):
    """(ir, fs, t0) of one REW measurement; t0 = time of the first sample in seconds (REW's time axis)."""
    d = _get(f"{base.rstrip('/')}/measurements/{mid}/impulse-response?normalised=false", timeout=30.0)
    if not isinstance(d, dict) or "data" not in d:
        raise RewError(f"REW 沒有傳回測量 {mid} 的脈衝響應。")
    x = decode_data(d["data"])
    fs = float(d.get("sampleRate") or 1.0 / float(d["sampleInterval"]))
    if not len(x) or not np.all(np.isfinite(x)):
        raise RewError(f"測量 {mid} 的脈衝響應是空的或含無效數值。")
    return x, fs, float(d.get("startTime", 0.0))


def api_distortion(mid, base=DEFAULT_API):
    """REW's THD vs frequency of a measurement: [(freq, thd%), ...], or None when REW has none (e.g. no sweep
    distortion data).  Rows with a non-positive fundamental level are skipped."""
    try:
        d = _get(f"{base.rstrip('/')}/measurements/{mid}/distortion", timeout=15.0)
    except RewError:
        return None
    return parse_distortion(d)


def parse_distortion(d):
    if not isinstance(d, dict) or not isinstance(d.get("data"), list):
        return None
    hdr = [str(h).lower() for h in d.get("columnHeaders") or []]
    fi = next((i for i, h in enumerate(hdr) if h.startswith("freq")), 0)
    ti = next((i for i, h in enumerate(hdr) if h.startswith("thd")), None)
    if ti is None:
        return None
    out = []
    for row in d["data"]:
        try:
            fq, thd = float(row[fi]), float(row[ti])
        except (TypeError, ValueError, IndexError):
            continue
        if fq > 0 and thd == thd and thd >= 0:
            out.append((fq, thd))
    return out or None


def combine_distortion(meta):
    """Per-speaker THD curve for the analysis from session.json: the (weighted) mean over the positions of each
    speaker on the union of their frequencies.  {"L": [(f, thd), ...], "R": ...}; {} when there is none."""
    import roomcorr_guard as G
    dist, wts = meta.get("distortion") or {}, meta.get("weights") or {}
    out = {}
    for ch in ("L", "R"):
        curves = [(k[len(ch):], v) for k, v in dist.items() if k.startswith(ch) and k[len(ch):].isdigit() and v]
        if not curves:
            continue
        fq = np.unique(np.concatenate([np.asarray(v, float)[:, 0] for _, v in curves]))
        w = np.array([float(wts.get(ch, {}).get(p, 1.0)) for p, _ in curves])
        if w.sum() <= 0:
            w = np.ones(len(curves))
        thd = np.average([G.thd_at(fq, v) for _, v in curves], axis=0, weights=w)
        out[ch] = [(float(a), float(b)) for a, b in zip(fq, thd)]
    return out


# ------------------------------------------------------------------------------------------------ files
def _read_txt(path):
    """REW 'Export impulse response as text'.  Returns (ir, fs, t0); rejects frequency-response exports."""
    head, vals = {}, []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("*") or s.startswith("#"):
                low = s.lower()
                if "freq(hz)" in low.replace(" ", "") or "frequency response" in low:
                    raise RewError(f"{os.path.basename(path)} 是頻率響應，不是脈衝響應。"
                                   "請在 REW 用「File → Export → Export impulse response as text」或 WAV 匯出。")
                continue
            if "//" in s:
                v, _, key = s.partition("//")
                try:
                    head[key.strip().lower()] = float(v.strip())
                except ValueError:
                    pass
                continue
            parts = re.split(r"[\s,;]+", s)
            try:
                nums = [float(p) for p in parts if p]
            except ValueError:
                continue
            if len(nums) >= 2 and not vals and "sample interval (seconds)" not in head:
                raise RewError(f"{os.path.basename(path)} 看起來是頻率響應（每行有兩個以上的數字），不是脈衝響應。")
            vals.append(nums[0])
    dt = next((v for k, v in head.items() if k.startswith("sample interval")), None)
    if dt is None or dt <= 0 or len(vals) < 16:
        raise RewError(f"{os.path.basename(path)} 不是 REW 匯出的脈衝響應文字檔（找不到 Sample interval）。")
    t0 = next((v for k, v in head.items() if k.startswith("start time")), 0.0)
    return np.asarray(vals, float), 1.0 / dt, float(t0)


def read_file(path):
    """Impulse responses in a REW export: list of dicts (title, ir, fs, t0); t0 None = unknown (WAV)."""
    name = os.path.splitext(os.path.basename(path))[0]
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        try:
            fs, x = wavfile.read(path)
        except Exception as e:  # noqa: BLE001
            raise RewError(f"無法讀取 {os.path.basename(path)}：{e}") from e
        if x.dtype.kind in "iu":
            x = x.astype(float) / float(np.iinfo(x.dtype).max)
        x = np.asarray(x, float)
        if x.ndim == 1:
            return [dict(title=name, ir=x, fs=float(fs), t0=None)]
        return [dict(title=f"{name} [聲道 {c + 1}]", ir=x[:, c], fs=float(fs), t0=None) for c in range(x.shape[1])]
    if ext in (".txt", ".csv", ".frd"):
        ir, fs, t0 = _read_txt(path)
        return [dict(title=name, ir=ir, fs=fs, t0=t0)]
    if ext == ".mdat":
        raise RewError("RoomCorr 讀不了 REW 的 .mdat 檔。請在 REW 打開它，再按「從 REW 程式讀取」，"
                       "或用「File → Export → Export impulse response as text / WAV」匯出。")
    raise RewError(f"不支援的檔案類型：{os.path.basename(path)}（可用 REW 匯出的脈衝響應 .txt 或 .wav）")


# ------------------------------------------------------------------------------------------------ naming
_KIND_RULES = (
    (re.compile(r"(?i)(\bL\s*\+\s*R\b|\bL\s*&\s*R\b|\bLR\b|\bboth\b|\bstereo\b|雙聲道|兩聲道|左右)"), "LR"),
    (re.compile(r"(?i)(?:\bsub(?:woofer)?\s*([1-4])?|\bSW\s*([1-4])?\b|\bS([1-4])\b|低音砲\s*([1-4])?)"), "S"),
    (re.compile(r"(?i)(\bL(?:eft)?\b|左|(?<![A-Za-z])L(?=[\s_\-\d]|$))"), "L"),
    (re.compile(r"(?i)(\bR(?:ight)?\b|右|(?<![A-Za-z])R(?=[\s_\-\d]|$))"), "R"),
)
_POS_RULE = re.compile(r"(?i)(?:\bpos(?:ition)?|\bP|位置|點|#|\bMP)\s*[-_ ]?(\d{1,2})(?!\d)")


def guess(title):
    """(kind, pos) guessed from a REW measurement name, e.g. 'L pos2' -> ('L', 2), 'Sub 1' -> ('S1', 1).
    kind None when nothing matches; pos 1 when no position is named."""
    kind = None
    for rx, k in _KIND_RULES:
        m = rx.search(title)
        if m:
            if k == "S":
                n = next((g for g in m.groups() if g), "1")
                kind = f"S{n}"
            else:
                kind = k
            break
    m = _POS_RULE.search(title)
    pos = int(m.group(1)) if m and 1 <= int(m.group(1)) <= MAX_POS else 1
    return kind, pos


def assign(titles):
    """Guess (kind, pos) for a list of names; repeated measurements of the same speaker without a named position go
    to positions 1, 2, 3 ... in REW's order (L and R measured alternately pair up by position).  The user can change
    everything in the import dialog."""
    used, out = set(), []
    for t in titles:
        kind, pos = guess(t)
        if kind is not None and not _POS_RULE.search(t):
            while (kind, pos) in used and pos < MAX_POS:
                pos += 1
        if kind is not None:
            used.add((kind, pos))
        out.append((kind, pos))
    return out


# ------------------------------------------------------------------------------------------------ session
def _resample(x, fs_from, fs_to):
    if int(round(fs_from)) == int(round(fs_to)):
        return np.asarray(x, float)
    a, b = int(round(fs_to)), int(round(fs_from))
    g = gcd(a, b)
    return signal.resample_poly(np.asarray(x, float), a // g, b // g)


def common_fs(items):
    """The sample rate most of the items use (ties: the highest)."""
    rates = [int(round(it["fs"])) for it in items]
    return max(set(rates), key=lambda r: (rates.count(r), r))


def place(ir, fs, t0, ir_len=1.0):
    """The IR on RoomCorr's grid: sample 0 = time -PRE_S, length PRE_S + ir_len + 0.5 s (zero padded).
    t0 None (WAV) counts as 0, i.e. the file starts at time 0."""
    t0 = 0.0 if t0 is None else float(t0)
    n = int(round((PRE_S + ir_len + 0.5) * fs))
    start = int(round((-PRE_S - t0) * fs))           # index in ir of grid sample 0
    out = np.zeros(n)
    lo = max(start, 0)
    seg = np.asarray(ir, float)[lo:start + n]
    out[lo - start:lo - start + len(seg)] = seg
    return out


def to_session(session, items, cal_applied=True, ir_len=1.0):
    """Write items into a RoomCorr Session.  items: dicts with kind ('L','R','LR','S1'..), pos (1..9), ir, fs, t0,
    optional gain_db (level correction, e.g. REW SPL offsets), thd ([(f, thd%), ...] from REW), weight (share in the multi-position average; 1 =
    normal, 0 = not imported) and title.  Returns the sample rate used.
    All items are resampled to one rate and put on one time axis, so their relative timing and level are kept."""
    items = [it for it in items if float(it.get("weight", 1.0)) > 0]
    if not items:
        raise RewError("沒有選任何要匯入的測量（比重 0 的不匯入）。")
    keys = [(it["kind"], int(it["pos"])) for it in items]
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})
        raise RewError("同一個喇叭／位置選了兩次：" + "、".join(f"{k} 位置 {p}" for k, p in dup))
    if not any(k == "L" for k, _ in keys) or not any(k == "R" for k, _ in keys):
        raise RewError("至少要有左喇叭和右喇叭各一個測量（位置相同最好）。")
    fs = common_fs(items)
    # positions first measured by L or R set the time anchor (as RoomCorr's own measurement order does)
    order = sorted(items, key=lambda it: (int(it["pos"]), {"L": 0, "R": 1, "LR": 2}.get(it["kind"], 3)))
    for it in order:
        x = _resample(it["ir"], it["fs"], fs) * 10 ** (float(it.get("gain_db", 0.0)) / 20)
        full = place(x, fs, it.get("t0"), ir_len)
        session.save(it["kind"], int(it["pos"]), full, fs, it.get("snr"), ir_len=ir_len)
    session.meta["source"] = "REW"
    session.meta["cal_applied"] = bool(cal_applied)
    w = {}
    for it in items:
        if it["kind"] in ("L", "R"):
            w.setdefault(it["kind"], {})[str(int(it["pos"]))] = float(it.get("weight", 1.0))
    if any(v != 1.0 for d in w.values() for v in d.values()):
        session.meta["weights"] = w                  # read by MainWindow.run_analysis -> Analysis(weights=...)
    dist = {f"{it['kind']}{int(it['pos'])}": [list(map(float, r)) for r in it["thd"]] for it in items if it.get("thd")}
    if dist:
        session.meta["distortion"] = dist            # THD vs frequency from REW, for the distortion guard
    session.meta["rew_titles"] = {f"{it['kind']}{int(it['pos'])}": it.get("title", "") for it in items}
    session._save_meta()
    return fs
