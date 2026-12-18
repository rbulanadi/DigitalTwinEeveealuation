"""
gen_tune_floor.py -- gen_tune.py with a FLOOR STOP: the search ends once tracking error is negligible
compared with the surface itself, i.e. once the model's best trace-retrace <= FLOOR_FRAC x the height range
this scan measures (no truth needed, so it works on a real instrument too). Below that, the remaining
reconstruction error is set by the tip and the sample, which tuning cannot improve.
Calibrated on 5 searches (stiff/soft, blazed): near the floor trace-retrace was ~0.7-2.6% of the height range.

PROFILE STOP (for tip- or material-limited samples, where trace-retrace never gets small enough for the
floor stop): the search also ends once the best few settings, measured at clearly different settings, give the
same height profile within the line-to-line noise -- further tuning would not change the image.

Also, from the first benchmark:
  * the final choice prefers the SMALLEST free amplitude among settings within noise of the best trace-retrace
    (on blazed, error fell from 1.84 to 1.45 nm as amplitude went from 0.37 to 0.15 V, invisible to trace-retrace);
  * walking steps grow up to WALK_FAR x when max force is far below TARGET (walking was ~55-60% of all lines);
  * gain from OSCILLATION ONSET: gain is raised until a 10% setpoint step makes the line start ring, then
    OSC_FRACTION x that gain is used (the settling itself is faster than a pixel, so it cannot be timed).

Safe, sample-agnostic tuning of drive amplitude, setpoint and integral gain (AC Mode).
Needs a connected `twin` (afm_client.Twin). Run Auto Tune first.

  0. Noise:     measure a gentle start setting several times -> this sample's line-to-line noise
  1. Explore:   rings of combined settings around the start, nearest first, widening only while safe
  2. Screen:    parameters whose effect stays within the noise are fixed; the rest stay free
  3. Optimise:  safe Bayesian optimisation over the free parameters, stopping at the noise level
  4. Choose:    among settings within the noise of the best, the one with the lowest force
  5. Verify:    a reliability check (many lines) at the choice, then a full-size image
"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
try:
    from IPython.display import display
except ImportError:
    display = None
import os
import json
import builtins

# every printed line is also kept, and saved with the run (results/runs/<time>__<label>__<sample>/log.txt)
_RUN_LOG = []
def print(*args, **kw):
    builtins.print(*args, **kw)
    _RUN_LOG.append(kw.get("sep", " ").join(str(a) for a in args))
STOP_REASON = dict(text=None)

# ---- limits ---------------------------------------------------------------------------------
FORCE_LIMIT = 10e-9      # N: never to be exceeded in the final image
TARGET      = 6e-9       # the search only goes where it is confident max force stays below this
HARD        = 8e-9       # any line above this: back to the last safe settings at once
BETA        = 1.5        # confident = typical force (model) + BETA x its uncertainty, times the outlier factor, < SAFE_PEAK
SAFE_PEAK   = 0.9 * FORCE_LIMIT   # what an outlier line at a proposed setting may reach
PRIOR_SPIKE = 3.0        # assumed outlier factor (worst line / typical) where no larger one has been seen nearby
SPIKE_RADIUS = 0.10      # outliers count against settings within this (normalised) distance
REGIME_JUMP = 0.5        # a change of attractive share by more than this between lines: step back

# ---- search space (instrument terms, not sample-specific) ------------------------------------
A0_RANGE    = (0.10, 1.50)   # free amplitude, detector V (converted to drive with the tune calibration)
RATIO_RANGE = (0.60, 0.95)   # setpoint / free amplitude
GAIN_RANGE  = (2.0, 80.0)    # integral gain
START       = dict(a0=0.12, ratio=0.90, gain=10.0)   # gentle: small amplitude, light tapping, moderate gain

# ---- procedure ------------------------------------------------------------------------------
NOISE_REPEATS = 2            # stage 0: repeats of the start setting
MEASURE       = 2            # lines per evaluation (trace-retrace averaged, force: worst line)
SETTLE        = 1            # line after each move that is not judged
RINGS         = (0.2,)       # stage 1 radii (share of each range); one ring (two rings cost ~25 more lines)
RING_POINTS   = 6            # settings per ring (each moves all parameters)
TRUST         = 0.15         # stage 3 proposals stay this close to a setting measured safe
MAX_BO        = 12           # stage 3: most settings
STALL         = 3            # stage 3 stops when the best has not improved by > noise for this many settings...
EI_NOISE      = 0.5          # ...and expected improvement < this x the noise of one evaluation
INACTIVE      = 1.0          # stage 2: a parameter is fixed if its effect < this x noise...
MIN_SPAN      = 0.15         # ...and only once it has been explored over at least this share of its range
RELIABILITY_LINES = 12       # stage 5: lines at the chosen setting; any above 0.8 x FORCE_LIMIT rejects it
RELIABILITY_LOW   = (globals().get("OPTIONS") or {}).get("reliability_low", 6)   # ...only this many if every search line stayed below LOW_FORCE
LOW_FORCE         = 0.4 * FORCE_LIMIT
MAX_NSTEP     = 0.06         # largest move per line (normalised), shrinking as force nears TARGET
MAX_WALK      = 40           # a single walk gives up after this many lines (it should never need that many)
N_CAND        = 4000
LIVE_PLOT     = True
rng = np.random.default_rng(0)

# ---- optional methods (set OPTIONS = {...} before %run, or let benchmark.py set it) ----------
OPTIONS     = globals().get("OPTIONS") or {}
STEP_GAIN   = OPTIONS.get("step_gain", False)        # 1: set gain from the loop's step response, then search narrowly
STOP_TVR    = OPTIONS.get("stop_tvr_factor")         # 2: stop searching once trace-retrace <= this x the start's
BO_SKIP_FRAC = OPTIONS.get("bo_skip_frac", 0.025)    # skip BO if the best trace-retrace is already <= this x height range
FLOOR_FRAC  = OPTIONS.get("floor_frac", 0.015)       # floor stop: best trace-retrace <= this x measured height range (None = off)
FLOOR_MIN_SETTINGS = OPTIONS.get("floor_min_settings", 6)   # ...but never before this many settings were measured
PROFILE_STOP = OPTIONS.get("profile_stop", True)     # stop once the best settings give the same height profile
PROFILE_TOP  = 3             # ...the best this many settings (by trace-retrace)...
PROFILE_TOL  = 1.5           # ...agree within this x the profile difference between two lines at the same setting
PROFILE_SPREAD = 0.05        # ...and differ from each other by at least this (normalised), so the test means something
PROFILE_MIN_EXPLORED = 6     # ...and only once this many settings beyond the noise stage have been measured
PROFILE_STALL = 3            # ...and trace-retrace has not improved beyond noise over this many settings
OSC_GAIN    = OPTIONS.get("osc_gain", False)          # gain from oscillation onset (replaces the step-settling test)
OSC_LEVEL   = OPTIONS.get("osc_level", 0.25)         # ringing = pixel-to-pixel alternation after a step, above this...
OSC_CONFIRM = OPTIONS.get("osc_confirm", 2)          # ...at this many consecutive gains (a single borderline reading is ignored)
DIM_FRAC    = OPTIONS.get("dim_frac", 0.005)         # diminishing returns: stop when the last DIM_WINDOW settings improved the
DIM_WINDOW  = OPTIONS.get("dim_window", 3)           # best trace-retrace by less than DIM_FRAC x the height range (None = off)
OSC_FRACTION = 0.5           # use this share of the gain where ringing starts (classic rule of thumb)
OSC_CTRL    = 3.0            # ringing must also exceed this x the same index measured without a step
OSC_MAX_LEVEL = 0.8          # if that threshold would exceed this, ringing cannot be seen on this sample: stop testing
WALK_FAR    = OPTIONS.get("walk_far", 2.0)           # walking steps up to this x larger when force is far below TARGET
SMALL_A0    = OPTIONS.get("prefer_small_amplitude", True)   # final choice: smallest amplitude among near-best
ADAPTIVE    = OPTIONS.get("adaptive_measure", False) # 3: 1 line per setting, more only if it might be the best
WALK_LINES  = OPTIONS.get("walk_lines", False)       # 4: lines walked between settings also feed the tracking model
PLOTS       = OPTIONS.get("plots", True)
LIVE_PLOT   = LIVE_PLOT and PLOTS
STEP        = 0.10           # step test: setpoint lowered by this share for one line
STEP_OVERSHOOT = 0.10        # step test: the highest gain whose response overshoots by at most this is chosen
MEASURE_MAX = 3              # adaptive: most lines per setting

FINAL_SCAN = dict(points=128, lines=64, scan_size=1e-6, scan_rate=1.0, aspect="4:1", scan_angle=0.0)
ZOOM = 2.5                   # search window: 1/ZOOM the size at ZOOM x the rate (same tip speed)
SCAN = dict(points=round(FINAL_SCAN["points"] / ZOOM), lines=512, scan_size=FINAL_SCAN["scan_size"] / ZOOM,
            scan_rate=FINAL_SCAN["scan_rate"] * ZOOM, aspect="1:1", scan_angle=0.0)
if OPTIONS.get("final_scan"):                   # target image (scan size, points, lines, rate) from the caller
    FINAL_SCAN = dict(OPTIONS["final_scan"])
if OPTIONS.get("search_scan"):                  # matching search window (same tip speed), e.g. afm_common.scan_plan()
    SCAN = dict(OPTIONS["search_scan"])
FINAL_SCAN["lines"] = OPTIONS.get("final_lines", FINAL_SCAN["lines"])
MAX_BO = OPTIONS.get("max_bo", MAX_BO)
START["a0"] = OPTIONS.get("start_a0", START["a0"])
NOISE_REPEATS = OPTIONS.get("noise_repeats", NOISE_REPEATS)
SETTLE = OPTIONS.get("settle", SETTLE)
MAX_NSTEP = OPTIONS.get("max_nstep", MAX_NSTEP)
MEASURE = OPTIONS.get("measure", MEASURE)
RINGS = tuple(OPTIONS.get("rings", RINGS))
RING_POINTS = OPTIONS.get("ring_points", RING_POINTS)

# ----------------------------------------------------------------------------------------------

T_START = time.time()
t = twin.tune()
CAL = float(np.interp(t["drive_frequency"], t["frequency"], t["amplitude"])) / twin.settings()["scan"]["drive_amp"]
print(f"Calibration: {CAL:.2f} V free amplitude per V drive")

# stiffer probes tap harder at the same amplitude: scale amplitudes by K_REF / k (AC240 = 1, AC160 ~0.13)
try:
    K_PROBE = float(twin.settings()["params"].get("k", 3.43))
except Exception:
    K_PROBE = 3.43
PROBE_SCALE = min(1.0, 3.43 / K_PROBE)
A0_RANGE = (max(0.012, A0_RANGE[0] * PROBE_SCALE, 0.0011 * CAL), max(0.05, A0_RANGE[1] * PROBE_SCALE, 0.0011 * CAL * 4))
START["a0"] = float(np.clip(START["a0"] * PROBE_SCALE, A0_RANGE[0], A0_RANGE[1]))
if OPTIONS.get("start_drive"):
    # start oscillating properly: drive at least start_drive (V), and allow up to the instrument's 2 V drive
    _a = float(OPTIONS["start_drive"]) * CAL
    A0_RANGE = (max(A0_RANGE[0], _a), max(A0_RANGE[1], 2.0 * CAL))      # never below the start drive
    START["a0"] = max(START["a0"], _a)
    print(f"Start drive {OPTIONS['start_drive'] * 1e3:.0f} mV (free amplitude {_a:.2f} V); amplitude range "
          f"{A0_RANGE[0]:.2f}-{A0_RANGE[1]:.2f} V")
if PROBE_SCALE < 1:
    print(f"Probe k = {K_PROBE:.1f} N/m: amplitudes scaled by {PROBE_SCALE:.2f} (start {START['a0']:.3f} V)")
SPACE = {"a0": (*A0_RANGE, True), "ratio": (*RATIO_RANGE, False), "gain": (*GAIN_RANGE, True)}
NAMES = list(SPACE)
active = list(NAMES)                 # parameters still being tuned (stage 2 may fix some)

def to_x(p):
    return np.array([(np.log(p[k]) - np.log(lo)) / (np.log(hi) - np.log(lo)) if lg else (p[k] - lo) / (hi - lo)
                     for k, (lo, hi, lg) in SPACE.items()])

def from_x(x):
    return {k: float(np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo)))) if lg else float(lo + v * (hi - lo))
            for (k, (lo, hi, lg)), v in zip(SPACE.items(), np.clip(x, 0, 1))}

CAUTION = dict(r=0.0, hits=0, a0_min=0.0)       # after a line above HARD: never tap firmer than that ratio again, no long leaps

def scan_settings(p):
    p = {**p, "ratio": max(p["ratio"], CAUTION["r"]), "a0": max(p["a0"], CAUTION["a0_min"])}   # floors (choke point)
    a0 = max(p["a0"], 0.0105 / p["ratio"])                     # setpoint (>= 10 mV) must stay below the free amplitude
    drive = float(np.clip(a0 / CAL, 0.001, 2.0))              # instrument limits: 1 mV ... 2 V
    a0 = drive * CAL
    return dict(drive_amp=drive, setpoint_ac=float(np.clip(p["ratio"] * a0, 0.01, 0.96 * a0)), gain=p["gain"])

state, safe = dict(START), dict(START)
last = dict(force=0.0, att=None)
cur_eval = dict(id=None)                  # index of the evaluation whose judged lines are being scanned

def height_profile(line):
    """Measured height along one line (trace), its median removed; None if missing."""
    try:
        h = np.asarray(line.data["Height"]["Trace"], float)
    except KeyError:
        return None
    return h - np.nanmedian(h) if np.isfinite(h).sum() > 5 else None
stage = dict(name="start")                # current stage, for the convergence plot

def height_range(line):
    """Spread of the measured height along one line (1st to 99th percentile), metres -- from the scan itself, no truth."""
    try:
        h = np.asarray(line.data["Height"]["Trace"], float)
    except KeyError:
        return np.nan
    h = h[np.isfinite(h)]
    return float(np.percentile(h, 99) - np.percentile(h, 1)) if len(h) > 5 else np.nan

def line_error(line):
    """Submission: the Truth channel is never read."""
    return np.nan

obs, evals = [], []

class OutOfLines(Exception):
    pass

class TooClose(Exception):
    pass

run = twin.image(hold=True, **{**SCAN, **scan_settings(state)})
import afm_common as _CM
lines_it = iter(run.lines(channels=_CM.LINE_CH))      # Amplitude is in LINE_CH

def take(judged=False, kind=None):
    line = next(lines_it)
    last["line"] = line
    f = _CM.line_force(line)                              # MaxForce in development, the estimate in the submission
    m = _CM.metrics_from(line)                            # from allowed channels only
    jump = last["att"] is not None and abs(m["attractive_fraction"] - last["att"]) > REGIME_JUMP
    last.update(force=f, att=m["attractive_fraction"])
    obs.append(dict(x=to_x(state), f=f, t=m["trace_retrace_rms"], att=m["attractive_fraction"], phase=m["phase_mean"],
                    err=line_error(line), hr=height_range(line), elapsed=time.time() - T_START, stage=stage["name"],
                    kind="judged" if judged else (kind or "other"),
                    eval=cur_eval["id"] if judged else None, prof=height_profile(line) if judged else None,
                    judged=judged, line=line.number, row=line.line, **state))
    if f > HARD:
        raise TooClose(f"a line hit {f * 1e9:.2f} nN")
    return f, m["trace_retrace_rms"], jump

def scan_line(judged=False, kind=None):
    if len(obs) >= SCAN["lines"]:
        raise OutOfLines
    run.next(scan=scan_settings(state))
    return take(judged, kind)

def back_off(why):
    print(f"  !! {why}: back to the last safe settings")
    CAUTION["hits"] += 1
    CAUTION["r"] = min(0.95, max(CAUTION["r"], float(state["ratio"])))   # seen: 11.7 nN at ratio 0.89, then 42.8 nN at 0.86
    print(f"     from now on: ratio >= {CAUTION['r']:.3f}, normal walking steps only")
    state.update(safe)
    try:
        scan_line()
    except TooClose as e:
        # seen (case 49, deep stiff/soft steps, blunt tip, AC160): after a 34 nN line the tip stayed stuck and the
        # last safe settings gave 10.7 nN too. One release line, much lighter and faster-tracking, then carry on there.
        rel = {**safe, "ratio": min(0.97, float(safe["ratio"]) + 0.06), "gain": min(GAIN_RANGE[1], float(safe["gain"]) * 1.5)}
        print(f"  !! {e} at the last safe settings too: release line at ratio {rel['ratio']:.3f}, gain {rel['gain']:.1f}")
        CAUTION["r"] = max(CAUTION["r"], float(safe["ratio"]))
        state.update(rel)
        try:
            scan_line()
        except TooClose:
            raise RuntimeError("still above HARD after the release line")
        safe.update(rel)

def walk(x_goal):
    """Move toward x_goal one line at a time; steps shrink as force nears TARGET. False if it had to step back."""
    x_goal = np.clip(np.asarray(x_goal, float), 0, 1)       # targets outside the current ranges are unreachable
    for _ in range(MAX_WALK):
        x = to_x(state)
        d = x_goal - x
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return True
        room = max(0.1, min(1.0, (TARGET - last["force"]) / TARGET))
        far = 1 + (WALK_FAR - 1) * max(0.0, room - 0.5) / 0.5     # 1 at half the target or above, WALK_FAR at zero force
        if CAUTION["hits"]:
            far = 1.0                  # after a crash the last (safe) line's low force says nothing about the way ahead
        prev = dict(state)
        state.update(from_x(x + d * min(1.0, MAX_NSTEP * room * far / dist)))
        try:
            f, _, jump = scan_line(kind="walk")
        except TooClose as e:
            back_off(e)
            return False
        if f > TARGET or jump:
            print(f"  {'regime change' if jump else f'{f * 1e9:.2f} nN'} on the way: stepping back")
            state.update(prev)
            return False
    print(f"  walk did not arrive within {MAX_WALK} lines: giving up on this setting")
    return False

ready = dict(t=False, noise=0.10)            # tracking model fitted yet; line-to-line noise (log) from stage 0

def might_be_best(tvrs):
    """Adaptive repeats: is this setting within noise of the current best, so that more lines could change the decision?"""
    if not ready["t"] or len(safe_points()) == 0:
        return True
    _, best = incumbent()
    return np.log(np.mean(tvrs)) <= best + 2 * ready["noise"] / np.sqrt(len(tvrs))

def evaluate(x_goal, why, n=None):
    """Walk to a setting, settle, measure MEASURE lines. Returns (worst force, mean trace-retrace) or None."""
    target = from_x(x_goal)
    if not walk(x_goal):
        evals.append(dict(why=why, stage=stage["name"], **target, maxforce_nN=last["force"] * 1e9, tvr_nm=np.nan,
                          err_nm=np.nan, ok=False, elapsed=time.time() - T_START, lines_so_far=len(obs)))
        return None
    try:
        for _ in range(SETTLE):
            scan_line(kind="settle")
        n = n or (1 if ADAPTIVE else MEASURE)
        cur_eval["id"] = len(evals)
        res = [scan_line(judged=True) for _ in range(n)]
        while ADAPTIVE and why != "noise" and len(res) < MEASURE_MAX and might_be_best([r[1] for r in res]):
            res.append(scan_line(judged=True))
    except TooClose as e:
        cur_eval["id"] = None
        evals.append(dict(why=why, stage=stage["name"], **state, maxforce_nN=last["force"] * 1e9, tvr_nm=np.nan,
                          err_nm=np.nan, ok=False, elapsed=time.time() - T_START, lines_so_far=len(obs)))
        back_off(e)
        return None
    cur_eval["id"] = None
    f, tvr = max(r[0] for r in res), float(np.mean([r[1] for r in res]))
    ok = f <= TARGET
    if ok:
        safe.update(state)
    err = float(np.nanmean([o["err"] for o in obs[-len(res):]]))
    evals.append(dict(why=why, stage=stage["name"], **state, maxforce_nN=f * 1e9, tvr_nm=tvr * 1e9, err_nm=err * 1e9,
                      ok=ok, elapsed=time.time() - T_START, lines_so_far=len(obs), n_lines=len(res)))
    d = scan_settings(state)
    print(f"  [{len(evals):2d} {why:8s}] A0 {state['a0']:.2f} V (drive {d['drive_amp'] * 1e3:5.1f} mV)  ratio {state['ratio']:.3f}"
          f"  gain {state['gain']:5.1f}  ->  {f * 1e9:5.2f} nN  {tvr * 1e9:6.3f} nm{'' if ok else '  ABOVE TARGET'}")
    return f, tvr

# ---- models -----------------------------------------------------------------------------------
def make_gp():
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern([0.3] * len(NAMES), (0.03, 10.0), nu=2.5) + WhiteKernel(1e-2, (1e-6, 2.0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)

gp_f, gp_t = make_gp(), make_gp()

spike = dict(ratio=PRIOR_SPIKE, n=0)

def fit_models():
    """Force model of the TYPICAL line (outlier lines removed), plus the largest outlier factor seen;
    trace-retrace model from settled lines."""
    X = np.array([o["x"] for o in obs])
    F = np.log(np.maximum([o["f"] for o in obs], 0.1e-9))
    J = [o for o in obs if (o["judged"] or (WALK_LINES and o.get("kind") == "walk")) and np.isfinite(o["t"]) and o["t"] > 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp_f.fit(X, F)
        r = F - latent(gp_f, X)[0]
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        out = r > max(0.4, 3 * mad)
        if out.any() and (~out).sum() >= 3:
            gp_f.fit(X[~out], F[~out])                    # refit on typical lines only
        r = F - latent(gp_f, X)[0]
        spike.update(ratio=max(PRIOR_SPIKE, float(np.exp(r.max()))), n=int(out.sum()), X=X, r=r)
        gp_t.fit(np.array([o["x"] for o in J]), np.log([o["t"] for o in J]))
        ready["t"] = True

def latent(gp, X):
    """Mean and std of the underlying function (measurement noise removed) -- for expected improvement."""
    mu, sd = gp.predict(X, return_std=True)
    noise = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
    return mu, np.sqrt(np.maximum(sd ** 2 - noise, 1e-12))

def noise_sd(gp):
    return float(np.sqrt(gp.kernel_.k2.noise_level) * gp._y_train_std)

def safe_points():
    return np.array([o["x"] for o in obs if o["judged"] and o["f"] <= TARGET])

def restrict(X, anchor):
    X = X.copy()
    for i, k in enumerate(NAMES):
        if k not in active:
            X[:, i] = anchor[i]
    return X

def incumbent():
    S = safe_points()
    mu, _ = latent(gp_t, S)
    i = int(np.argmin(mu))
    return S[i], float(mu[i])

def local_spike(X):
    """Outlier factor at each setting: the worst seen within SPIKE_RADIUS, at least PRIOR_SPIKE."""
    if "X" not in spike:
        return np.full(len(X), np.log(PRIOR_SPIKE))
    d = np.linalg.norm(X[:, None, :] - spike["X"][None, :, :], axis=2)
    worst = np.where(d < SPIKE_RADIUS, spike["r"][None, :], -np.inf).max(axis=1)
    return np.maximum(np.log(PRIOR_SPIKE), worst)

def confident_safe(X):
    """Typical force (upper bound) times the local outlier factor must stay below SAFE_PEAK."""
    mu, sd = latent(gp_f, X)
    return mu + BETA * sd + local_spike(X) < np.log(SAFE_PEAK)

def propose(anchor):
    S = safe_points()
    _, best = incumbent()
    cand = np.vstack([rng.random((N_CAND, len(NAMES))),
                      np.clip(anchor + rng.normal(0, 0.05, (N_CAND // 4, len(NAMES))), 0, 1)])
    cand = restrict(cand, anchor)
    near = np.min(np.linalg.norm(cand[:, None, :] - S[None, :, :], axis=2), axis=1) <= TRUST
    ok = near & confident_safe(cand)
    if not ok.any():
        return None, 0.0
    mu, sd = latent(gp_t, cand[ok])
    z = (best - mu) / sd
    ei = (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
    i = int(np.argmax(ei))
    return cand[ok][i], float(ei[i])

def effect_sizes(anchor):
    """For each parameter: spread of the model's trace-retrace (log) across the range explored, others at anchor."""
    J = np.array([o["x"] for o in obs if o["judged"]])
    out = {}
    for i, k in enumerate(NAMES):
        g = np.linspace(J[:, i].min(), J[:, i].max(), 50)
        X = np.repeat(anchor[None, :], 50, axis=0); X[:, i] = g
        mu, _ = latent(gp_t, X)
        out[k] = float(mu.max() - mu.min())
    return out

# ---- live view -------------------------------------------------------------------------------
class LivePlot:
    def __init__(self):
        self.fig, self.ax = plt.subplots(2, len(NAMES), figsize=(5 * len(NAMES), 6), constrained_layout=True)
        self.handle = display(self.fig, display_id=True) if (display and LIVE_PLOT) else None
        plt.close(self.fig)

    def update(self, title):
        if self.handle is None or len(safe_points()) == 0:
            return
        xb, _ = incumbent()
        J = [o for o in obs if o["judged"]]
        for j, k in enumerate(NAMES):
            at, af = self.ax[0, j], self.ax[1, j]
            at.clear(); af.clear()
            g = np.linspace(0, 1, 120)
            X = np.repeat(xb[None, :], 120, axis=0); X[:, j] = g
            vals = [from_x(x)[k] for x in X]
            for ax, gp, src, col in ((at, gp_t, J, "t"), (af, gp_f, obs, "f")):
                mu, sd = latent(gp, X)
                ax.plot(vals, np.exp(mu) * 1e9, "C0-", lw=1.5)
                ax.fill_between(vals, np.exp(mu - 2 * sd) * 1e9, np.exp(mu + 2 * sd) * 1e9, color="C0", alpha=0.15)
                ax.scatter([o[k] for o in src], [o[col] * 1e9 for o in src], s=10, c="0.5", alpha=0.5)
                ax.axvline(from_x(xb)[k], color="C2", ls="--", lw=1)
                ax.set_xscale("log" if SPACE[k][2] else "linear")
                ax.set_xlim(SPACE[k][0], SPACE[k][1])
            af.axhline(TARGET * 1e9, color="C1", ls="--", lw=1); af.axhline(HARD * 1e9, color="C3", ls=":", lw=1)
            at.set_title(k + ("" if k in active else "  (fixed)"))
            at.set_ylabel("trace-retrace (nm)"); af.set_ylabel("max force (nN)"); af.set_xlabel(k)
            at.set_ylim(0, None); af.set_ylim(0, HARD * 1.3e9)
        self.fig.suptitle(f"{title}   (green: current best; band: ±2σ; grey: measured lines)")
        self.handle.update(self.fig)

live = LivePlot()

# ---- run -------------------------------------------------------------------------------------
class Reached(Exception):
    pass

thresh = dict(tvr=None)

def profile_converged():
    """(D, N) when the PROFILE_TOP best safe settings are comparable, else None.
    D: largest rms difference between their mean height profiles (offset removed).
    N: typical rms difference between two lines at the same setting (the noise)."""
    groups = {}
    for o in obs:
        if o.get("eval") is not None and o.get("prof") is not None:
            groups.setdefault(o["eval"], []).append(o["prof"])
    rms = lambda a: float(np.sqrt(np.nanmean((a - np.nanmedian(a)) ** 2)))
    ok_ids = [i for i, e in enumerate(evals) if e["ok"] and i in groups and len(groups[i]) >= 2
              and np.isfinite(e["tvr_nm"]) and e["why"] != "noise"]           # explored settings, 2+ lines each
    if len(ok_ids) < max(PROFILE_TOP, PROFILE_MIN_EXPLORED):
        return None
    top = []                                                  # best by trace-retrace, all clearly different settings
    for i in sorted(ok_ids, key=lambda i: evals[i]["tvr_nm"]):
        if all(np.linalg.norm(to_x(evals[i]) - to_x(evals[j])) >= PROFILE_SPREAD for j in top):
            top.append(i)
        if len(top) == PROFILE_TOP:
            break
    if len(top) < PROFILE_TOP:
        return None
    noise = float(np.median([rms(groups[i][0] - groups[i][1]) for i in top]))   # the best settings' own noise
    means = [np.nanmean(groups[i], axis=0) for i in top]
    D = max(rms(a - b) for k, a in enumerate(means) for b in means[k + 1:])
    return D, noise

def check_reached():
    """Method 2: stop once the model's best safe setting is at or below the trace-retrace threshold.
    Floor stop: stop once it is <= FLOOR_FRAC x the median measured height range (after FLOOR_MIN_SETTINGS settings)."""
    if thresh["tvr"] is not None and ready["t"] and len(safe_points()):
        _, best = incumbent()
        if best <= np.log(thresh["tvr"]):
            raise Reached(f"trace-retrace {np.exp(best) * 1e9:.3f} nm <= threshold {thresh['tvr'] * 1e9:.3f} nm")
    measured = sum(1 for e in evals if e["ok"])
    if FLOOR_FRAC and ready["t"] and len(safe_points()) and measured >= FLOOR_MIN_SETTINGS:
        hr = np.nanmedian([o["hr"] for o in obs if o["judged"]])
        _, best = incumbent()
        if np.isfinite(hr) and hr > 0 and np.exp(best) <= FLOOR_FRAC * hr:
            raise Reached(f"floor reached: trace-retrace {np.exp(best) * 1e9:.3f} nm is {np.exp(best) / hr:.1%} of the "
                          f"{hr * 1e9:.1f} nm height range (<= {FLOOR_FRAC:.1%})")
    if DIM_FRAC and stage["name"] == "3 optimise":
        # only while optimising: exploration maps the space and is not expected to improve step by step
        ex = [e["tvr_nm"] for e in evals if e["ok"] and e["why"] != "noise" and np.isfinite(e["tvr_nm"])]
        n_opt = sum(1 for e in evals if e.get("stage") == "3 optimise")
        hr = np.nanmedian([o["hr"] for o in obs if o["judged"]])
        if n_opt >= DIM_WINDOW and len(ex) > DIM_WINDOW and np.isfinite(hr) and hr > 0:
            gain_nm = min(ex[:-DIM_WINDOW]) - min(ex)                 # improvement of the best over the last DIM_WINDOW
            if gain_nm < DIM_FRAC * hr * 1e9:
                raise Reached(f"diminishing returns: the last {DIM_WINDOW} settings improved trace-retrace by "
                              f"{gain_nm:.3f} nm, < {DIM_FRAC:.1%} of the {hr * 1e9:.1f} nm height range")
    if PROFILE_STOP:
        pc = profile_converged()
        # also require trace-retrace to have stopped improving: best of the explored settings no better (beyond noise)
        # than it was PROFILE_STALL settings ago -- the profile test alone cannot see improvements that only cut noise
        ex = [e["tvr_nm"] for e in evals if e["ok"] and e["why"] != "noise" and np.isfinite(e["tvr_nm"])]
        stalled = len(ex) > PROFILE_STALL and (np.log(min(ex[:-PROFILE_STALL])) - np.log(min(ex))) < ready["noise"]
        if pc is not None and stalled and pc[0] <= PROFILE_TOL * pc[1]:
            raise Reached(f"reconstruction no longer changing: the best {PROFILE_TOP} settings' height profiles differ by "
                          f"{pc[0] * 1e9:.2f} nm, within {PROFILE_TOL}x the {pc[1] * 1e9:.2f} nm line-to-line noise")

def step_response(g):
    """Method 1: two lines at gain g, the second with the setpoint STEP lower from its first pixel.
    The difference of their error signals (amplitude - setpoint) along the line is the loop's step response,
    in units of the step: 1 at the start, settling to 0; negative values are overshoot."""
    state["gain"] = g
    scan_line(kind="step")                                     # lets the previous step settle
    scan_line(kind="step")                                     # control line: same settings as the reference
    lc = last["line"]
    scan_line(kind="step")                                     # reference line
    l0 = last["line"]
    r0 = state["ratio"]
    state["ratio"] = r0 * (1 - STEP)
    try:
        scan_line(kind="step")
    finally:
        state["ratio"] = r0
    l1 = last["line"]
    e0 = np.asarray(l0.data["Amplitude"]["Trace"], float) - l0.setpoint
    e1 = np.asarray(l1.data["Amplitude"]["Trace"], float) - l1.setpoint
    dsp = l0.setpoint - l1.setpoint
    r = (e1 - e0) / dsp
    n = len(r) // 2                                            # the first half of the trace
    r = r[:n]
    settle = int(np.argmax(np.abs(r) < 0.2)) if (np.abs(r) < 0.2).any() else n
    over = float(max(0.0, -r.min()))
    big = r[np.abs(r) > 0.1]
    rings = int(np.sum(np.diff(np.sign(big)) != 0)) if len(big) > 1 else 0
    osc = float(np.sqrt(np.mean(np.diff(r[1:14]) ** 2) / 2))   # ringing: pixel-to-pixel alternation after the step
    # control: the same index for two lines WITHOUT a step (control vs reference) -- the sample's own line-to-line
    # variation, e.g. on deep grooves, in the same units; ringing must clearly exceed it
    ec = np.asarray(lc.data["Amplitude"]["Trace"], float) - lc.setpoint
    rc = ((e0 - ec) / dsp)[:n]
    osc_ctrl = float(np.sqrt(np.mean(np.diff(rc[1:14]) ** 2) / 2))
    return dict(gain=g, start=float(r[0]), settle_px=settle, overshoot=over, sign_changes=rings, osc=osc, osc_ctrl=osc_ctrl)

def gain_test():
    """Gain from oscillation onset; narrows the gain range around OSC_FRACTION x the ringing gain.
    Run only if the first ring did not already reach the floor (it costs ~4 lines per gain tested)."""
    global x0, step_result
    stage["name"] = "1a gain test"
    print("Stage 1a: gain from oscillation onset (10% setpoint step, raising gain until the line start rings)")
    g, tests, onset, seen = START["gain"], [], None, 0
    try:
        while g <= GAIN_RANGE[1] * 1.01:
            sr = step_response(g)
            tests.append(sr)
            level = max(OSC_LEVEL, OSC_CTRL * sr["osc_ctrl"])
            print(f"  gain {g:5.1f}: ringing {sr['osc']:.2f}, without a step {sr['osc_ctrl']:.2f} (threshold {level:.2f})")
            if level > OSC_MAX_LEVEL:                          # the sample alone varies too much to see ringing
                print("  the sample's own line-to-line variation hides any ringing: gain test abandoned")
                break
            if sr["osc"] > level:
                seen += 1
                if seen >= OSC_CONFIRM:
                    onset = tests[-OSC_CONFIRM]["gain"]               # the first of the consecutive ringing gains
                    break
            else:
                seen = 0
            g *= 1.5
    except TooClose as e:
        back_off(e)
    state["gain"] = START["gain"]
    if onset is not None and onset > tests[0]["gain"]:
        gs = float(np.clip(OSC_FRACTION * onset, GAIN_RANGE[0], GAIN_RANGE[1]))
        step_result = dict(gain=gs, onset=onset, tests=len(tests))
        g_best = from_x(incumbent()[0])["gain"] if ready["t"] and len(safe_points()) else gs
        SPACE["gain"] = (max(GAIN_RANGE[0], min(gs / 1.5, g_best)), min(GAIN_RANGE[1], max(gs * 1.5, g_best)), True)
        START["gain"] = state["gain"] = safe["gain"] = gs
        for o in obs:
            o["x"] = to_x(o)
        x0 = to_x(START)
        print(f"  ringing starts at gain {onset:.1f}: using {gs:.1f}, searching gain within "
              f"{SPACE['gain'][0]:.1f}-{SPACE['gain'][1]:.1f}")
    elif onset is not None:
        print("  already ringing at the start gain: keeping the full gain range")
    else:
        print(f"  no ringing up to gain {tests[-1]['gain'] if tests else '?'}: keeping the full gain range")
    stage["name"] = "1 explore"

x0 = to_x(START)
chosen = None
step_result = None
try:
    try:
        take()
    except TooClose:
        pass
    for _ in range(4):                                 # gentle start must really be gentle (unknown probe/sample)
        if last["force"] <= 0.3 * TARGET:
            break
        START["a0"] = max(SPACE["a0"][0], START["a0"] / 2)
        print(f"  start force {last['force'] * 1e9:.2f} nN is high: start amplitude halved to {START['a0']:.3f} V")
        state.update(START); safe.update(START)
        try:
            scan_line(kind="start")
        except TooClose:
            pass
    if last["force"] > 0.3 * TARGET:
        # still too firm at the smallest amplitude: go the OTHER way. In the twin, small amplitudes stay caught near
        # the surface (water layer) and a flat punch tip then touches hard; a larger amplitude at a light setpoint
        # lifts the tip into the attractive (near non-contact) regime (judge case 6: punch tip, every small-amplitude
        # line flagged; case 4: 3.4 nm repulsive, 8.2 nm attractive at ratio 0.96).
        # Not just "one safe line": the tip must reach ATTRACTIVE mode (phase > 90 deg on >= 90 % of a line) and
        # stay there (judge case 6: at 2x amplitude the lines looked safe but were still repulsive; the image then
        # crashed mid-way). Once rescued, the search keeps this amplitude as a floor and the light setpoint.
        base = START["a0"]
        for mult in (2, 3, 4.5, 7, 10, 15):
            START.update(a0=min(SPACE["a0"][1], base * mult), ratio=RATIO_RANGE[1])
            print(f"  still high or not attractive ({last['force'] * 1e9:.2f} nN, attractive {last['att'] or 0:.0%}): "
                  f"larger amplitude, light setpoint (A0 {START['a0']:.3f} V, ratio {START['ratio']:.2f})")
            state.update(START); safe.update(START)
            try:
                scan_line(kind="start")
            except TooClose:
                continue
            if last["force"] <= 0.3 * TARGET and (last["att"] or 0) >= 0.9:
                break
            if START["a0"] >= SPACE["a0"][1]:
                break
        CAUTION["r"] = max(CAUTION["r"], RATIO_RANGE[1] - 0.01)
        CAUTION["a0_min"] = START["a0"]
        _CM.FLIP_GUARD["attractive"] = (last["att"] or 0) >= 0.9   # a flip back to repulsive is then dangerous
        print(f"  attractive-mode imaging: A0 >= {START['a0']:.3f} V, ratio >= {CAUTION['r']:.2f} from now on")
    x0 = to_x(START)
    stage["name"] = "0 noise"
    print(f"Stage 0: noise, {NOISE_REPEATS} repeats of the start setting")
    for _ in range(NOISE_REPEATS):
        evaluate(x0, "noise")
    J0 = [o for o in obs if o["judged"]]
    for _ in range(3):                                 # every noise line backed off: lighter start, try again
        if len(J0) >= 2:
            break
        START["ratio"] = min(0.96, START["ratio"] + 0.03)
        print(f"  no clean noise lines: lighter start (ratio {START['ratio']:.2f})")
        state.update(START); safe.update(START)
        x0 = to_x(START)
        evaluate(x0, "noise")
        J0 = [o for o in obs if o["judged"]]
    J0 = J0 or [o for o in obs if np.isfinite(o["t"])] or [dict(t=1e-9, f=0.0)]
    sd_t = float(np.std(np.log([o["t"] for o in J0]), ddof=1)) if len(J0) > 1 else 0.10
    print(f"  line-to-line noise: trace-retrace ±{sd_t:.0%}, max force "
          f"{min(o['f'] for o in J0) * 1e9:.2f}–{max(o['f'] for o in J0) * 1e9:.2f} nN")
    ready["noise"] = max(sd_t, 0.03)
    start_tvr = float(np.exp(np.mean(np.log([o["t"] for o in J0]))))
    if STOP_TVR:
        thresh["tvr"] = STOP_TVR * start_tvr
        print(f"  threshold: stop once trace-retrace <= {thresh['tvr'] * 1e9:.3f} nm ({STOP_TVR:.0%} of the start's)")

    fit_models()
    try:
        check_reached()
    except Reached as e:
        print(f"  {e}")                                  # noted; the stop itself happens once FLOOR_MIN_SETTINGS are in
    if STEP_GAIN:
        stage["name"] = "1a step test"
        print("Stage 1a: gain from the loop's step response")
        g, steps = START["gain"], []
        try:
            while g <= GAIN_RANGE[1]:
                sr = step_response(g)
                steps.append(sr)
                print(f"  gain {g:5.1f}: response starts at {sr['start']:.2f}, settles in {sr['settle_px']} px, "
                      f"overshoot {sr['overshoot']:.0%}, sign changes {sr['sign_changes']}")
                if sr["overshoot"] > STEP_OVERSHOOT or sr["sign_changes"] >= 2:
                    break
                g *= 1.5
        except TooClose as e:
            back_off(e)
        state["gain"] = START["gain"]
        good = [x for x in steps if x["start"] > 0.3 and x["overshoot"] <= STEP_OVERSHOOT and x["sign_changes"] < 2]
        if steps and steps[0]["start"] <= 0.3:
            print("  the step is not visible in the first pixel (the loop settles faster than a pixel): step test unresolved")
        elif good:
            gs = max(x["gain"] for x in good)
            step_result = dict(gain=gs, tests=len(steps))
            SPACE["gain"] = (max(GAIN_RANGE[0], gs / 1.5), min(GAIN_RANGE[1], gs * 1.5), True)
            START["gain"] = state["gain"] = safe["gain"] = gs
            for o in obs:                                      # re-express every point in the narrowed space
                o["x"] = to_x(o)
            x0 = to_x(START)
            print(f"  step test: gain {gs:.1f} (highest without overshoot); searching gain only within "
                  f"{SPACE['gain'][0]:.1f}–{SPACE['gain'][1]:.1f} from here")
        else:
            print("  every tested gain overshot: step test inconclusive")

    try:
        stage["name"] = "1 explore"
        print("Stage 1: explore in rings around the start")
        Q, _ = np.linalg.qr(rng.normal(size=(len(NAMES), len(NAMES))))     # directions that move every parameter
        dirs = np.vstack([Q, -Q])[:RING_POINTS]
        for r in RINGS:
            fit_models()
            pts = [np.clip(x0 + r * d, 0, 1) for d in dirs]
            while pts:                                           # nearest first, from wherever we are
                here = to_x(state)
                i = int(np.argmin([np.linalg.norm(p - here) for p in pts]))
                p = pts.pop(i)
                for _ in range(3):                               # not confident: try closer to the start
                    if len(obs) <= 3 or confident_safe(p[None, :])[0]:
                        break
                    p = x0 + (p - x0) / 2
                else:
                    print("  skipping a ring direction the force model is not confident about, even at 1/8 radius")
                    continue
                evaluate(p, f"ring {r}")
                fit_models()
                check_reached()
            live.update(f"explored to radius {r}")
            if OSC_GAIN and r == RINGS[0]:
                print("  floor not reached in the first ring: measuring the gain where the loop starts to ring")
                gain_test()

        fit_models()
        xb, _ = incumbent()
        eff, sd_n = effect_sizes(xb), noise_sd(gp_t)
        Jx = np.array([o["x"] for o in obs if o["judged"]])
        span = {k: float(np.ptp(Jx[:, i])) for i, k in enumerate(NAMES)}
        active = [k for k in NAMES if eff[k] > INACTIVE * sd_n or span[k] < MIN_SPAN]
        print("Stage 2: effect of each parameter vs noise (" + ", ".join(f"{k} {eff[k] / sd_n:.1f}x over {span[k]:.0%} of range" for k in NAMES) + ")")
        print(f"  outlier lines: {spike['n']}, worst outlier factor {spike['ratio']:.1f}x typical")
        print(f"  tuning {active or 'nothing'}; fixed at the current best: {[k for k in NAMES if k not in active] or 'none'}")

        hr_now = np.nanmedian([o["hr"] for o in obs if o["judged"]])
        near = (BO_SKIP_FRAC and np.isfinite(hr_now) and hr_now > 0 and np.exp(incumbent()[1]) <= BO_SKIP_FRAC * hr_now)
        if active and near:
            # data (30 overnight runs): this close to the floor BO changed the error by -4..+9 % of ~1 nm at ~38 s each
            print(f"  near the floor already (trace-retrace {np.exp(incumbent()[1]) * 1e9:.3f} nm <= {BO_SKIP_FRAC:.1%} "
                  f"of the {hr_now * 1e9:.1f} nm range): skipping the optimisation")
            STOP_REASON["text"] = (f"near the floor after exploring: trace-retrace {np.exp(incumbent()[1]) * 1e9:.3f} nm "
                                   f"<= {BO_SKIP_FRAC:.1%} of the height range, BO skipped")
        elif active:
            stage["name"] = "3 optimise"
            print("Stage 3: safe Bayesian optimisation")
            hist = [incumbent()[1]]
            for _ in range(MAX_BO):
                xb, _ = incumbent()
                x, ei = propose(xb)
                if x is None:
                    print("  no candidate the force model is confident about: stopping")
                    STOP_REASON["text"] = "no confident candidate"
                    break
                evaluate(x, f"EI {ei:.3f}")
                fit_models()
                check_reached()
                hist.append(incumbent()[1])
                eval_noise = noise_sd(gp_t) / np.sqrt(MEASURE)
                stalled = len(hist) > STALL and hist[-STALL - 1] - hist[-1] < eval_noise
                live.update(f"{len(evals)} settings")
                if stalled and ei < EI_NOISE * eval_noise:
                    print("  no improvement beyond the noise, and little expected: converged")
                    STOP_REASON["text"] = "converged (no improvement beyond noise)"
                    break
    except Reached as e:
        print(f"  {e}: stopping the search")
        STOP_REASON["text"] = str(e)

    print("Stage 4: choose -- among settings within the noise of the best, the "
          + ("smallest amplitude" if SMALL_A0 else "lowest force"))
    fit_models()
    S = safe_points()
    mu_t, _ = latent(gp_t, S)
    mu_f, _ = gp_f.predict(S, return_std=True)
    near_best = mu_t <= mu_t.min() + noise_sd(gp_t) / np.sqrt(MEASURE)
    if SMALL_A0:
        a0x = S[:, NAMES.index("a0")]                              # normalised (log) amplitude
        pool = near_best & (a0x <= a0x[near_best].min() + 0.05)    # clearly the smallest amplitudes among near-best...
        key = np.where(pool, mu_t, 10 + a0x)                      # ...best trace-retrace among those, then by amplitude
    else:
        key = mu_f
    order = np.argsort(np.where(near_best, key, np.inf))
    candidates = [S[i] for i in order if near_best[i]]

    stage["name"] = "5 verify"
    n_rel = RELIABILITY_LOW if max(o["f"] for o in obs) < LOW_FORCE else RELIABILITY_LINES
    print(f"Stage 5: reliability check, {n_rel} lines per candidate"
          + (f" (every search line stayed below {LOW_FORCE * 1e9:.0f} nN)" if n_rel == RELIABILITY_LOW else ""))
    for c in candidates[:3]:
        if not walk(c):
            continue
        fs = []
        try:
            for _ in range(n_rel):
                fs.append(scan_line(judged=True)[0])
        except TooClose as e:
            back_off(e)
            fs.append(HARD)
        worst = max(fs)
        p = from_x(c)
        print(f"  A0 {p['a0']:.2f} V  ratio {p['ratio']:.3f}  gain {p['gain']:.1f}: worst of {len(fs)} lines {worst * 1e9:.2f} nN")
        if worst < 0.8 * FORCE_LIMIT:
            chosen = p
            break
except OutOfLines:
    print("Ran out of lines.")
except (StopIteration, RuntimeError) as e:
    print(f"Search stopped early ({e or 'the scan ended'}).")
except KeyboardInterrupt:
    print("Interrupted.")
finally:
    if run.state()["status"] in ("queued", "running"):
        run.stop()
    t0 = time.time()
    while run.state()["status"] in ("queued", "running") and time.time() - t0 < 60:
        time.sleep(0.5)

timing = dict(search_s=time.time() - T_START, search_lines=len(obs), search_settings=len(evals))
log, ev = pd.DataFrame(obs).drop(columns=["x", "prof"], errors="ignore"), pd.DataFrame(evals)
if chosen is None:
    ok = [e for e in evals if e["ok"] and np.isfinite(e["tvr_nm"])]
    pick = min(ok, key=lambda e: e["tvr_nm"] * (1 + e["maxforce_nN"] / 10)) if ok else safe
    chosen = {k: pick[k] for k in NAMES}
    print("No candidate passed the reliability check: using the best measured-safe setting.")
best = scan_settings(chosen)
print(f"\nChosen: drive {best['drive_amp'] * 1e3:.1f} mV (A0 {chosen['a0']:.2f} V), setpoint {best['setpoint_ac'] * 1e3:.0f} mV "
      f"(ratio {chosen['ratio']:.3f}), gain {best['gain']:.1f}")
print(f"Search: {len(evals)} settings, {len(obs)} lines, highest line {log.f.max() * 1e9:.2f} nN")

t_final = time.time()
import importlib, afm_common as _C                       # gentle engage line first (avoids a landing overshoot)
_C = importlib.reload(_C)                                 # always the latest version of the shared helpers
if OPTIONS.get("firm_check"):
    # light tapping parachutes off down-steps (single groove 17 Dec: each direction 2-3 px slow where the surface drops
    # away); compare firmer setpoints on a full-size line, which contains the sample's steps
    _b = _C.pick_firmness(twin, FINAL_SCAN, {**best, "_ratio": chosen.get("ratio", 0.9)}, log=print)
    chosen = {**chosen, "ratio": _b.pop("_ratio", chosen.get("ratio", 0.9))}
    best = _b
if OPTIONS.get("slow_check"):
    # problem 1 is scored on accuracy, not time: slow the final image down while trace-retrace (measured on the
    # search window at the same tip speed and pixel size) improves; the search scan moves with it, so every check
    # matches the final image
    _fac = _C.pick_rate(twin, SCAN, best, log=print)
    FINAL_SCAN = {**FINAL_SCAN, "scan_rate": FINAL_SCAN["scan_rate"] * _fac}
    SCAN = {**SCAN, "scan_rate": SCAN["scan_rate"] * _fac}
    timing["slow_factor"] = _fac
final, _worst, _retakes = _C.safe_final(twin, FINAL_SCAN, best, chosen.get("ratio", 0.9))   # watched; retaken safer if > 8 nN
timing["final_s"] = time.time() - t_final
fmax = np.nan                                  # submission: no MaxForce
fm = _C.image_metrics(final)
print(f"Final image {final.id}: " + (f"max force {fmax * 1e9:.2f} nN ({'PASS' if fmax < FORCE_LIMIT else 'FAIL'} vs "
      f"{FORCE_LIMIT * 1e9:.0f} nN), " if np.isfinite(fmax) else "") + f"trace-retrace {fm['trace_retrace_rms'] * 1e9:.3f} nm, "
      f"error {fm['error_rms'] * 1e9:.3f} nm, phase {fm['phase_mean']:.1f}°")
print(f"Time: search {timing['search_s'] / 60:.1f} min ({timing['search_lines']} lines), final image {timing['final_s'] / 60:.1f} min")

try:                                                  # score the reconstruction if scoreboard.py is next to this file
    raise ImportError  # submission: no scoreboard (it reads Truth)
    score = score_image(final, FORCE_LIMIT)
    sample = twin.settings()["params"].get("profile", "?")
    if "SAMPLE_LABEL" in globals():
        sample = SAMPLE_LABEL
    if step_result:
        timing.update(step_gain=step_result["gain"])
    record(RUN_LABEL if "RUN_LABEL" in globals() else "gen_tune_floor", sample, score, timing, chosen)
    if PLOTS:
        show(final, {**score, "total_s": timing["search_s"] + timing["final_s"]})
        from scoreboard import convergence
        convergence(ev, log, score, timing, chosen)
except ImportError:
    pass

def _save_run_record():
    """results/runs/<time>__<label>__<sample>/: log.txt (all printed lines), settings.csv, lines.csv, summary.json."""
    slug = lambda t: "".join(c if c.isalnum() else "_" for c in str(t)).strip("_")
    label = RUN_LABEL if "RUN_LABEL" in globals() else "gen_tune_floor"
    try:
        smp = SAMPLE_LABEL if "SAMPLE_LABEL" in globals() else twin.settings()["params"].get("profile", "?")
    except Exception:
        smp = "?"
    d = os.path.join("results", "runs", f"{time.strftime('%Y%m%d-%H%M%S')}__{slug(label)}__{slug(smp)}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "log.txt"), "w") as fh:
        fh.write("\n".join(_RUN_LOG) + "\n")
    ev.to_csv(os.path.join(d, "settings.csv"), index=False)
    log.to_csv(os.path.join(d, "lines.csv"), index=False)
    summary = dict(label=label, sample=smp, options={k: v for k, v in OPTIONS.items()},
                   stop_reason=STOP_REASON["text"] or "optimisation budget used (MAX_BO)",
                   chosen=chosen, timing=timing, gain_test=step_result,
                   score=globals().get("score"), search_lines=len(obs), settings=len(evals),
                   highest_line_nN=float(max(o["f"] for o in obs)) * 1e9)
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print(f"Run record saved in {d}")

try:
    if OPTIONS.get("save_record", True):
        _save_run_record()
except Exception as _e:
    print(f"(could not save the run record: {_e})")
ev
