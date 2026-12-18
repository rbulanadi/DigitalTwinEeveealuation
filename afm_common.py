"""
afm_common.py -- shared helpers for the hackathon problem scripts (p1-p4) and the test suite.

Connect with the key in the environment (never in code):   export AFM_KEY=afm_...
"""
import json
import os
import re
import time

import numpy as np

FORCE_CAP = 10e-9          # N: the hackathon cap (problems 1 and 3); nothing we do should come near it
HARD = 8e-9                # any line above this: back off at once
K_REF = 3.43               # N/m, AC240: the probe every default below was developed on


def connect(url="https://smartafm.com", key=None):
    """A Twin using `key` (unless it is still the placeholder) or else $AFM_KEY, with requests retried on drops."""
    import requests
    from afm_client import Twin
    if not key or "PUT_YOUR_KEY" in key:
        key = os.environ.get("AFM_KEY")
    if not key:
        raise SystemExit("No API key: put it in API_KEY at the top of the script (or set $AFM_KEY).")
    twin = Twin(url, key=key)
    add_retries(twin, requests)
    return twin


def add_retries(twin, requests=None, attempts=8):
    """Retry every request on connection errors (seen in practice: 'Connection aborted', SSL EOF)."""
    if requests is None:
        import requests
    if getattr(twin, "_retrying", False) or not hasattr(twin, "_call"):
        return twin
    orig = twin._call

    def call(*a, **k):
        # (connect, read): the line reader is a long poll the server answers within ~25 s even with no new line,
        # so 90 s of silence means a dead connection (seen 10:0x: a CLOSED socket waited 240 s per attempt)
        k["timeout"] = (10.0, 90.0)
        sp_retry = k.pop("_sp_retry", False)
        last = None
        for i in range(attempts):
            try:
                return orig(*a, **k)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                last = e
                time.sleep(2 * (i + 1))
            except Exception as e:
                # the server's free amplitude can be a few % below our drive x calibration estimate (seen: 1-3 %):
                # take the true value from its message and retry once at 92 % of it
                m = re.search(r"not below the free amplitude \(([0-9.]+) V\)", str(e))
                body = k.get("json")
                if not m or not isinstance(body, dict) or sp_retry:
                    raise
                free = float(m.group(1))
                sc = (body.get("settings") or {}).get("scan") if isinstance(body.get("settings"), dict) else body.get("scan")
                if not isinstance(sc, dict):                   # image: settings.scan; next/settings: scan
                    raise
                sc["setpoint_ac"] = max(0.010, 0.92 * free)
                print(f"  (setpoint lowered to {sc['setpoint_ac'] * 1e3:.0f} mV: the server's free amplitude is {free * 1e3:.0f} mV)")
                k["_sp_retry"] = True
                return call(*a, **k)
        raise last
    twin._call = call
    twin._retrying = True
    return twin


def stop_leftovers(twin):
    """Stop any scan of ours still running (one run per person is allowed)."""
    for r in getattr(twin, "runs", lambda: [])() or []:
        if r.get("status") in ("queued", "running"):
            run = twin.run(r["id"])
            run.stop()
            t0 = time.time()
            while run.state()["status"] in ("queued", "running") and time.time() - t0 < 120:
                time.sleep(0.5)


def wait_stopped(run, timeout=120):
    try:
        if run.state()["status"] in ("queued", "running"):
            run.stop()
        t0 = time.time()
        while run.state()["status"] in ("queued", "running") and time.time() - t0 < timeout:
            time.sleep(0.5)
    except Exception:
        pass


def probe_k(twin):
    """Spring constant of the present probe (N/m); also remembered for the force estimate."""
    try:
        k = float(twin.settings()["params"].get("k", K_REF))
    except Exception:
        k = K_REF
    FORCE_CTX["k"] = k
    return k


def calibration(twin):
    """Free amplitude (detector V) per volt of drive at the present drive frequency, from a tune sweep."""
    t = twin.tune()
    s = twin.settings()["scan"]
    fd = float(s.get("drive_freq") or t["drive_frequency"])     # the drive actually set (set_drive), else the tune's
    return float(np.interp(fd, t["frequency"], t["amplitude"])) / float(s["drive_amp"])


def peak_drive(twin):
    """Move the drive frequency to the resonance peak, for every later scan. The auto-tune drives just BELOW the
    peak (as Asylum's -5 % default), which favours repulsive mode; at or above the peak the twin images in
    attractive mode at small amplitudes, as Asylum advises (map 17 Dec: AC160 21-26 safe attractive settings at
    the peak, none at the auto-tuned frequency; AC240 all 64). Returns (old, new) drive frequency, Hz."""
    t = twin.tune()
    f, a = np.asarray(t["frequency"], float), np.asarray(t["amplitude"], float)
    fd = float(f[int(np.argmax(a))])
    old = float(twin.settings()["scan"].get("drive_freq") or t["drive_frequency"])
    twin.set(scan={"drive_freq": fd})
    print(f"drive frequency moved to the resonance peak: {old / 1e3:.2f} -> {fd / 1e3:.2f} kHz")
    return old, fd


# Channels a real microscope has (organisers): the only ones an entry may read at evaluation.
ALLOWED = ["Height", "Amplitude", "Phase", "Deflection", "ZSensor"]
LINE_CH = ["Height", "Amplitude", "Phase", "Deflection"]
USE_MAXFORCE = False         # development: MaxForce for safety and training; the submission build sets False


def _rms(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a ** 2))) if a.size else np.nan


def metrics_from(line):
    """Per-line numbers from allowed channels only (checked against the server's metrics on real runs: phase and
    attractive share exact, trace-retrace within 1-5 %). error_rms: amplitude spread about the line's median."""
    d = line.data
    m = {}
    if "Height" in d and "Retrace" in d["Height"]:
        m["trace_retrace_rms"] = _rms(np.asarray(d["Height"]["Trace"], float) - np.asarray(d["Height"]["Retrace"], float))
    if "Amplitude" in d:
        a = np.concatenate([np.asarray(v, float) for v in d["Amplitude"].values()])
        m["error_rms"] = _rms(a - np.nanmedian(a))
    if "Phase" in d:
        p = np.concatenate([np.asarray(v, float) for v in d["Phase"].values()])
        p = p[np.isfinite(p)]
        m["phase_mean"] = float(p.mean()) if p.size else np.nan
        m["attractive_fraction"] = float((p > 90).mean()) if p.size else np.nan
    for k, v in (getattr(line, "metrics", None) or {}).items():    # only for channels not delivered (the mock)
        m.setdefault(k, v)
    return m


def image_metrics(run):
    """Whole-image numbers from allowed channels only."""
    ht, hr = run.image("Height", "Trace"), run.image("Height", "Retrace")
    a = np.concatenate([np.ravel(run.image("Amplitude", x)) for x in ("Trace", "Retrace")])
    p = np.concatenate([np.ravel(run.image("Phase", x)) for x in ("Trace", "Retrace")])
    p = p[np.isfinite(p)]
    return dict(trace_retrace_rms=_rms(ht - hr), error_rms=_rms(a - np.nanmedian(a)),
                phase_mean=float(p.mean()) if p.size else np.nan,
                attractive_fraction=float((p > 90).mean()) if p.size else np.nan)


LINE_FEATURES = ["amp_rel_min", "amp_rel_p02", "amp_drop_kN", "kA_med", "phase_min", "phase_med", "phase_std",
                 "dphase_min", "defl_dev_kN", "defl_neg_kN", "slope_max", "logk"]


def line_features(data, k):
    """One line summarised from ALLOWED channels only (Amplitude, Phase, Deflection, Height) and the spring
    constant: the inputs of the force estimate. Trace pixel 0 is skipped (integration error, organisers)."""
    amp, ph, de, sl = [], [], [], []
    for d in ("Trace", "Retrace"):
        s = slice(1, None) if d == "Trace" else slice(None)
        amp.append(np.asarray(data["Amplitude"][d], float)[s])
        ph.append(np.asarray(data["Phase"][d], float)[s])
        de.append(np.asarray(data["Deflection"][d], float)[s])
        h = np.asarray(data["Height"][d], float)
        sl.append(np.abs(np.diff(h))[s] if len(h) > 2 else np.zeros(1))
    a, p, e, g = (np.concatenate(v) for v in (amp, ph, de, sl))
    a_med, p_med, e_med = np.nanmedian(a), np.nanmedian(p), np.nanmedian(e)
    a_med = a_med if a_med > 0 else np.nan
    q = lambda v, x: float(np.nanpercentile(v, x)) if np.isfinite(v).any() else np.nan
    return [float(np.nanmin(a) / a_med), q(a, 2) / a_med, float((a_med - np.nanmin(a)) * k), float(a_med * k),
            float(np.nanmin(p)), float(p_med), float(np.nanstd(p)), float(np.nanmin(p) - p_med),
            float(np.nanmax(np.abs(e - e_med)) * k), float((np.nanmin(e) - e_med) * k),
            float(np.nanmax(g)), float(np.log10(k))]


FORCE_CTX = dict(k=None, model=None)
K_CAP = 26.0               # stiffest probe with dangerous lines in the training data (AC160); AC55 is scaled as 26 N/m
FORCE_THR = 0.05           # model probability above which a line counts as dangerous (> 4 nN)


def _force_model():
    if FORCE_CTX["model"] is None:
        import joblib
        FORCE_CTX["model"] = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_model.joblib"))
    return FORCE_CTX["model"]


def force_estimate(line):
    """Estimated peak force of a line from ALLOWED channels only: afm_common.line_features (Amplitude, Phase,
    Deflection, Height, k) into a gradient-boosted classifier of "line peak above 4 nN", trained on the twin's
    runs with MaxForce as the label (train_force_lines.py), threshold chosen on held-out runs.
    Returned as a force-like number: above HARD when dangerous, else graded below the 6 nN target."""
    M = _force_model()
    k = min(FORCE_CTX["k"] or K_REF, K_CAP)          # stiffer probes than in training (AC55): scale as the stiffest seen
    X = np.array([line_features(line.data, k)], float)
    if not np.all(np.isfinite(X)):
        return 0.0
    p = float(M["model"].predict_proba(X)[0, 1])
    thr = float(M.get("threshold", FORCE_THR))
    return HARD * 1.05 if p >= thr else 5e-9 * p / thr


FLIP_GUARD = dict(attractive=False)     # set once an image/search runs in attractive mode (large amplitude)


def flipped(line):
    """Model-independent danger rule from Phase only: in attractive mode (large amplitude), a line that drops
    below 50 % attractive has flipped to repulsive taps at a large amplitude (judge case 4: 79-112 nN, missed by
    the force estimate, which has not seen such amplitudes)."""
    if not FLIP_GUARD["attractive"] or "Phase" not in line.data:
        return False
    p = np.concatenate([np.asarray(v, float) for v in line.data["Phase"].values()])
    p = p[np.isfinite(p)]
    return bool(p.size) and float((p > 90).mean()) < 0.5


def line_force(line):
    """Peak force of a line: the true MaxForce in development (first trace pixel excluded, as the organisers do),
    the allowed-channel estimate in the submission (USE_MAXFORCE False)."""
    return HARD * 1.05 if flipped(line) else force_estimate(line)


def line_height_range(line):
    h = np.asarray(line.data["Height"]["Trace"], float)
    h = h[np.isfinite(h)]
    return float(np.percentile(h, 99) - np.percentile(h, 1)) if len(h) > 5 else np.nan


def tune_sweep(twin):
    """A plain tune sweep (frequency, amplitude, peak index, drive amplitude used). Does not move the drive."""
    t = twin.tune(auto=False)
    f, a = np.asarray(t["frequency"], float), np.asarray(t["amplitude"], float)
    return f, a, int(np.argmax(a)), float(twin.settings()["scan"]["drive_amp"])


def side_drive(sweep, frac, side="left"):
    """Drive frequency on one side of the resonance peak where the amplitude has fallen to frac of the peak
    (Asylum's Target Percent: left 0.95 = -5 %, right 0.9 = +10 %) and the free amplitude per volt of drive there.
    None if the sweep does not reach that far."""
    f, a, i, drive_amp = sweep
    if side == "left":
        idx = np.where(a[:i + 1] <= frac * a[i])[0]
        if not len(idx):
            return None
        j = int(idx[-1])
    else:
        idx = np.where(a[i:] <= frac * a[i])[0]
        if not len(idx):
            return None
        j = i + int(idx[0])
    return float(f[j]), float(a[j]) / drive_amp


def set_drive(twin, frac=0.95, side="left", log=print):
    """Set the drive frequency explicitly, for every later scan, rather than relying on whatever Auto Tune the judge
    ran: by default -5 % (left of the peak, amplitude 95 % of the peak), Asylum's setting for repulsive AC imaging.
    Problem 3 (and problem 1 on stiff probes) override it per scan with +10 %. Returns (sweep, drive frequency)."""
    sw = tune_sweep(twin)
    got = side_drive(sw, frac, side)
    old = float(twin.settings()["scan"].get("drive_freq") or 0)
    if got is None:
        log(f"drive frequency: sweep does not reach {side} {frac:.0%}; keeping {old / 1e3:.2f} kHz")
        return sw, old
    twin.set(scan={"drive_freq": got[0]})
    log(f"drive frequency set: {'-' if side == 'left' else '+'}{(1 - frac) * 100:.0f} % ({got[0] / 1e3:.2f} kHz; peak "
        f"{sw[0][sw[2]] / 1e3:.2f} kHz, was {old / 1e3:.2f} kHz)")
    return sw, got[0]


FIRM_RATIOS = (0.75, 0.65)   # problem 1 firmness check: light tapping (ratio ~0.9) parachutes off down-steps


def pick_firmness(twin, final, settings, log=print, lines_each=3):
    """Problem 1: on a FULL-SIZE scan line (so the sample's steps are in it), compare the chosen setting with firmer
    setpoint ratios, each at the chosen gain and at 2x gain, and keep the lowest trace-retrace. A flagged line or a
    force estimate above 6 nN rules out that setting and anything firmer. Returns the settings to use."""
    a0 = settings["setpoint_ac"] / max(1e-6, settings.get("_ratio", 0.9))
    base_r = settings.get("_ratio", 0.9)
    scan = {**final, "lines": max(8, 4 * (lines_each + 1) * (1 + 2 * len(FIRM_RATIOS)))}
    held = Held(twin, scan, {k: v for k, v in settings.items() if k != "_ratio"})
    best, best_t = dict(settings), np.inf
    try:
        held.line()
        cands = [(base_r, 1.0)] + [(r, g) for r in FIRM_RATIOS for g in (1.0, 2.0)]
        stop_r = 0.0
        for r, gm in cands:
            if r < stop_r:
                continue
            s = {k: v for k, v in settings.items() if k != "_ratio"}
            s["setpoint_ac"], s["gain"] = r * a0, min(100.0, float(settings["gain"]) * gm)
            recs = [held.line(s) for _ in range(lines_each)]
            good = recs[1:]
            f = max(x["f"] for x in recs)
            tvr = float(np.mean([x["tvr"] for x in good]))
            bad = any(x["too_high"] for x in recs) or f > 6e-9
            log(f"  firmness: ratio {r:.2f}, gain {s['gain']:.0f}: trace-retrace {tvr * 1e9:.2f} nm, force {f * 1e9:.2f} nN"
                f"{' (too firm)' if bad else ''}")
            if bad:
                stop_r = r + 1e-9                                   # nothing firmer than this
                held.line({**s, "setpoint_ac": base_r * a0, "gain": settings["gain"]})
                continue
            if tvr < 0.9 * best_t or best_t == np.inf:
                best, best_t = {**s, "_ratio": r}, tvr
    except OutOfLines:
        pass
    finally:
        held.close()
    log(f"  firmness: final image at ratio {best.get('_ratio', base_r):.2f}, gain {best['gain']:.0f}")
    return best


SLOW_FACTORS = (1.0, 0.5, 0.25)   # problem 1: scan-rate factors tried before the final image (accuracy over time)
SLOW_GAIN = 0.10                  # slow down only while each step improves trace-retrace by more than this


def pick_rate(twin, search, settings, log=print, lines_each=4):
    """Problem 1 is scored on accuracy, not time: measure trace-retrace at the chosen settings at the planned rate and
    slower ones, on the search window (same tip speed and pixel size as the final image would have at that rate), and
    keep slowing while each step improves it by more than SLOW_GAIN. A flagged line, or (in attractive mode) a flip,
    ends the check at the last good rate. Returns the factor for the final image's scan rate."""
    best_f, prev = 1.0, None
    for fac in SLOW_FACTORS:
        held = Held(twin, {**search, "scan_rate": search["scan_rate"] * fac, "lines": max(8, lines_each + 2)}, settings)  # twin: >= 8 lines
        recs = []
        try:
            for _ in range(lines_each):
                recs.append(held.line(settings))
        except OutOfLines:
            pass
        finally:
            held.close()
        good = recs[1:] or recs
        bad = any(r["too_high"] for r in recs) or (FLIP_GUARD.get("attractive") and any((r["af"] or 0) < 0.5 for r in recs))
        tvr = float(np.mean([r["tvr"] for r in good])) if good else np.inf
        log(f"  scan rate x{fac:g}: trace-retrace {tvr * 1e9:.3f} nm, force {max((r['f'] for r in recs), default=0) * 1e9:.2f} nN"
            f"{' (flagged)' if bad else ''}")
        if bad:
            break
        if prev is not None and not tvr < (1 - SLOW_GAIN) * prev:
            break
        best_f, prev = fac, tvr
    log(f"  final image at x{best_f:g} the planned scan rate")
    return best_f


def scan_plan(scan_size, points=None, lines=None, scan_rate=None):
    """Final image and a smaller, same-tip-speed search window for a target scan size.
    Final rate: 1 Hz up to 1 um, slower above so the tip speed stays <= 2 um/s."""
    points = points or 128
    lines = lines or 64
    rate = scan_rate or min(1.0, 1e-6 / scan_size)
    final = dict(scan_size=scan_size, points=points, lines=lines, scan_rate=rate, aspect="1:1", scan_angle=0.0)
    s_size = max(min(scan_size, 300e-9), scan_size / 2.5)              # never below 300 nm (or the target)
    s_rate = min(10.0, rate * scan_size / s_size)                       # same tip speed, within the API limit
    s_size = scan_size * rate / s_rate if s_rate >= 10.0 else s_size    # if capped, keep the tip speed by size
    s_points = max(32, int(round(points * s_size / scan_size)))         # same pixel size
    search = dict(scan_size=s_size, points=s_points, lines=512, scan_rate=s_rate, aspect="1:1", scan_angle=0.0)
    return final, search


def fidelity(run):
    """Summary of a finished image from allowed channels only (no Truth, MaxForce or MinForce)."""
    m = image_metrics(run)
    return dict(maxforce_nN=None, err_rms_nm=None, tvr_nm=m["trace_retrace_rms"] * 1e9,
                error_nm=m["error_rms"] * 1e9, run_id=run.id)


def record(problem, case, result, path=os.path.join("results", "suite.jsonl")):
    """Append one result line (JSON) for the suite report."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), problem=problem, case=case, **result)
    with open(path, "a") as fh:
        fh.write(json.dumps(row, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
    return row


class OutOfLines(Exception):
    pass


class Held:
    """A held search scan: every call to line(settings) scans exactly one line with those settings
    (the first line uses the starting settings) and returns its numbers. A line above HARD is reported
    with too_high=True; the caller must back off."""

    def __init__(self, twin, search, start_settings, channels=None):
        channels = channels or (LINE_CH)
        self.search = search
        self.run = twin.image(hold=True, **{**search, **start_settings})
        self.it = iter(self.run.lines(channels=list(channels)))
        self.first, self.lines, self.t0 = True, [], time.time()

    def line(self, settings=None):
        if len(self.lines) >= self.search["lines"] - 1:
            raise OutOfLines
        try:
            if not self.first:
                self.run.next(scan=dict(settings or {}))
            self.first = False
            ln = next(self.it)
        except StopIteration:
            raise OutOfLines
        except Exception as e:                    # the server ended the run (seen after ~70 min: "not a running
            if "not a running image" in str(e):   # image"): treat as the end of the scan, not a crash
                raise OutOfLines
            raise
        m = metrics_from(ln)
        rec = dict(f=line_force(ln), af=m.get("attractive_fraction"), tvr=m.get("trace_retrace_rms"),
                   err=m.get("error_rms"), hr=line_height_range(ln) if "Height" in ln.data else np.nan,
                   phase=m.get("phase_mean"), settings=dict(settings or {}), raw=ln)
        rec["too_high"] = rec["f"] > HARD
        self.lines.append(rec)
        return rec

    @property
    def max_force(self):
        return max((r["f"] for r in self.lines), default=0.0)

    def close(self):
        wait_stopped(self.run)


def settings_of(a0, ratio, gain, cal):
    """Instrument settings from free amplitude (detector V), setpoint ratio and gain."""
    ratio = float(np.clip(ratio, 0.05, 0.97))
    a0 = max(a0, 0.0105 / ratio)                              # setpoint (>= 10 mV) must stay below the free amplitude
    drive = float(np.clip(a0 / cal, 0.001, 2.0))             # instrument limits: 1 mV ... 2 V
    a0 = drive * cal                                          # the amplitude that drive actually gives
    return dict(drive_amp=drive, setpoint_ac=float(np.clip(ratio * a0, 0.01, 0.96 * a0)), gain=gain)


def engage_image(twin, final, settings, engage_ratio=0.97, engage_gain=30.0):
    """Start an image with a GENTLE FIRST LINE, then the chosen settings for the rest.
    Without this, the tip landing at the start of a new image can overshoot (seen: 163 nN in pixel 3 of the
    first line on an AC160 probe with a tiny amplitude and low gain, while every other line stayed < 1 nN)."""
    eng = dict(settings)
    if "setpoint_ac" in eng and "drive_amp" in eng:
        a0_v = eng["setpoint_ac"] / max(1e-6, settings.get("_ratio", 0.9))
        eng["setpoint_ac"] = max(eng["setpoint_ac"], min(engage_ratio * a0_v, a0_v * 0.96))
    eng["gain"] = max(float(eng.get("gain", engage_gain)), engage_gain)
    eng.pop("_ratio", None)
    chosen = {k: v for k, v in settings.items() if k != "_ratio"}
    run = twin.image(hold=True, **{**final, **eng})
    it = iter(run.lines(channels=LINE_CH))
    try:
        next(it)                                              # the engage line
        run.next(scan=chosen)                                 # chosen settings from the second line on
        run.hold(False)                                       # and let the image run freely
    except StopIteration:
        pass
    return run


def watch_image(run, limit=HARD):
    """Follow a running image line by line; stop it at the first line whose max force exceeds `limit`
    (seen: 2 uN at line starts on a tall TipCheck sample). Returns the worst line force (N) seen."""
    worst = 0.0
    try:
        for line in run.lines(channels=LINE_CH):
            f = line_force(line)
            worst = max(worst, f)
            if f > limit:
                print(f"  !! final image line {line.number}: {f*1e9:.0f} nN > {limit*1e9:.0f} nN: stopping the image")
                wait_stopped(run)
                break
    except Exception as e:
        print(f"  (could not follow the image: {type(e).__name__})")
    run.wait()
    return worst


LAST_FINAL = {}
FINAL_FORCE_STOP = False    # 17 Dec evening: final images are NOT stopped or retaken on the line-profile force estimate.
                            # Training data (4,251 search lines with true force): at the searched settings (0.5-4x the
                            # start amplitude, setpoint ratio 0.7-0.95) only 4 lines exceeded 8 nN; the estimate falsely
                            # stopped a 0.5 nN single-groove image three times, and a real crash is already too late.
RETAKE_GAIN_FIRST = os.environ.get("AFM_RETAKE_GAIN_FIRST") == "1"   # test variant (env: survives the tuner's reload): the FIRST retake keeps amplitude and setpoint and doubles the gain (an alarm on a
                            # clean step is poor tracking, not force: single groove 17 Dec, true max 0.52 nN, three alarms,
                            # each lighter retake tracked worse); only the second retake goes lighter


def safe_final(twin, final, settings, ratio=0.9, engage_ratio=0.97, retries=2):
    """Final image, watched; if a line exceeds HARD it is stopped and retaken with lighter tapping (ratio +0.04)
    and a higher gain (x1.5, better tracking of tall features), up to `retries` times.
    Returns (run, worst line force N, number of retakes)."""
    cur, r = dict(settings), float(ratio or 0.9)
    run = engage_image(twin, final, {**cur, "_ratio": r}, engage_ratio=engage_ratio)
    worst, tries = watch_image(run, limit=HARD if FINAL_FORCE_STOP else np.inf), 0
    while FINAL_FORCE_STOP and worst > HARD and tries < retries:
        tries += 1
        a0 = cur["setpoint_ac"] / r
        if RETAKE_GAIN_FIRST and tries == 1:
            cur["gain"] = min(100.0, float(cur["gain"]) * 2.0)            # same tapping, tighter feedback
        else:
            r = min(0.97, r + 0.04)
            cur["setpoint_ac"], cur["gain"] = r * a0, min(100.0, float(cur["gain"]) * 1.5)
        if tries >= 2 and "drive_amp" in cur:
            # second retake: HALF the amplitude at the lightest setpoint. Amplitude x setpoint maps (17 Dec, cases
            # 2 and 6, punch tips) were safe at 0.5x the usual amplitude for every setpoint, and crashed at 2-8x;
            # the earlier doubled-amplitude retake never rescued an image (20 tries, all failed)
            half = 0.5 if 0.97 * a0 * 0.5 >= 0.0105 else 1.0      # the setpoint cannot go below 10 mV
            cur["drive_amp"] = max(0.001, float(cur["drive_amp"]) * half)
            r = 0.97
            cur["setpoint_ac"] = r * a0 * half
        # more lines, not slower: crashes are at PIXEL 0 of trace lines, where the tip lands after the slow-axis step
        # to the next row; with 64 lines over 500 nm that step is 7.8 nm, tens of nm of rise on TipCheck's faces
        # (searches: 512 lines over 300 nm, 0.6 nm steps, never crash). Judge test case 1: 124-752 nN at line 2, pixel 0.
        final = {**final, "lines": int(min(512, final["lines"] * 4))}
        print(f"  retaking the final image ({tries}/{retries}): ratio {r:.2f}, gain {cur['gain']:.0f}, {final['lines']} lines "
              f"(row step {final['scan_size'] / final['lines'] * 1e9:.1f} nm)")
        run = engage_image(twin, final, {**cur, "_ratio": r}, engage_ratio=max(engage_ratio, r))
        worst = watch_image(run)
    LAST_FINAL.clear()
    LAST_FINAL.update(final)                                  # the scan actually used (lines may have grown)
    return run, worst, tries


def final_image(twin, final, settings, ratio=None, engage_ratio=0.97):
    """Take the final image (gentle engage line first); return (run, score dict incl. simulated time).
    engage_ratio: setpoint ratio of the engage line. Light (0.97) by default; problem 2 passes its own (firm) ratio,
    because a light engage puts the tip in the attractive branch and tapping can stay there (bistability)."""
    run, worst, tries = safe_final(twin, final, settings, ratio or 0.9, engage_ratio)
    final = dict(LAST_FINAL) or final
    sc = fidelity(run)
    sc["sim_time_s"] = final["lines"] / final["scan_rate"]
    sc["stopped_for_force"] = bool(FINAL_FORCE_STOP and worst > HARD)
    sc["retakes"] = tries
    try:
        sc["attractive_fraction"] = image_metrics(run).get("attractive_fraction")
    except Exception:
        pass
    return run, sc
