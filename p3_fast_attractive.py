"""
p3_fast_attractive.py -- Problem 3: the fastest ATTRACTIVE-mode scan that still meets a fidelity threshold,
under the 10 nN cap. Scored on simulated scan time.

solve(twin, final, search) -> result dict.
Method:
  0. Drive frequency: ABOVE resonance (+10 %: where the amplitude has fallen to 90 % on the right of the peak), as
     Asylum's guide advises for attractive mode. The twin's auto-tune drives just below the peak (the repulsive side).
     Then, once attractive, keep raising the amplitude while trace-retrace improves by > 10 %, and try firmer
     setpoints that stay attractive (17 Dec maps and A/B tests; see SUBMISSION_REPORT.md section 8c).
  1. Attractive operating point (the original rule, still the fallback): light tapping (ratio 0.96) and a LARGER amplitude step by step until the phase
     stays above 90 deg (attractive share >= 90 %). Data from the twin (judge case 4, soft sinusoid, AC240, ratio
     0.96): free amplitude 3.4 nm -> repulsive, 5.5 nm -> 64 % attractive, 8.2 nm -> 95-98 % attractive; small
     amplitudes stay caught near the surface (water layer). Each step is guarded by the force estimate.
  2. Speed ladder: for tip-speed multipliers 1, 2, 4, 8 (scan rate x m, capped at 10 Hz), a short held scan
     tries a few gains (gain needs to grow with speed) and keeps the best trace-retrace. A speed passes if
     trace-retrace <= FID_FRAC x the measured height range (truth-free fidelity proxy), force < 6 nN and the
     scan stays attractive. The ladder stops at the first speed that fails.
  3. Final image at the fastest passing rate; report reconstruction error, force and simulated scan time.
"""
import time
import numpy as np
import afm_common as C
from afm_common import Held, OutOfLines, calibration, probe_k, settings_of, final_image, K_REF

FID_FRAC = 0.02           # fidelity proxy: trace-retrace <= 2% of the height range
SPEEDS = (1, 2, 4, 8)      # relative ladder, used only when RATES is None (problem 1's stiff route: SPEEDS = (1,))
RATES = (0.8, 1.5, 3.0, 4.5, 6.0, 8.2)   # final-image scan rates tried, Hz (each search at the matching tip speed)
F_HEAD = 4e-9             # go faster only while the force estimate stays below this (headroom to the 8 nN back-off)
F_WARN = 6e-9             # a line above this is "approaching the limit": that speed fails, or a fast final image stops
Q_WATCH = 1.5             # a fast final image stops if its trace-retrace runs above this x the fidelity proxy
LINES_PER_TRIAL = 3       # settle + 2 measured


PEAK_FREQ = True          # drive ABOVE resonance (+10 %), as Asylum advises for attractive mode. A/B 17 Dec: AC160
                          # 0-0.2 % -> 99-100 % attractive; AC240 passes the fidelity proxy the old method missed
                          # (the auto-tuned frequency sits just below the peak: the repulsive side)


def _peak_drive(twin, log):
    """Drive frequency above the resonance peak (from a tune sweep) and the free amplitude per volt of drive there.
    Also returns the sweep, so a retry can move further right without another tune."""
    t = twin.tune(auto=False)
    f, a = np.asarray(t["frequency"], float), np.asarray(t["amplitude"], float)
    i = int(np.argmax(a))
    s = twin.settings()["scan"]
    sweep = (f, a, i, float(s["drive_amp"]))
    # ABOVE the peak, where the amplitude has fallen to 90 % (Asylum's +10 %), not at the peak itself: one sweep
    # places the peak only to ~30 Hz, and an estimate just below it is the repulsive side again (17 Dec, case 3:
    # "peak" 299.986 kHz -> 3 % attractive; 300.015 kHz -> 95 %). The map was attractive at +5 to +20 %.
    fd, cal = _offset_drive(sweep, 0.9)
    log(f"  drive frequency: above resonance (+10 %) {fd / 1e3:.2f} kHz; peak {f[i] / 1e3:.2f} kHz, "
        f"auto-tune had {float(s.get('drive_freq') or 0) / 1e3:.2f} kHz")
    return fd, cal, sweep


def _offset_drive(sweep, frac):
    """Drive frequency right of the peak where the amplitude has fallen to frac of the peak (Asylum's Target Percent:
    0.9 = +10 %, 0.8 = +20 %), and the free amplitude per volt of drive there."""
    f, a, i, drive_amp = sweep
    right = np.where(a[i:] <= frac * a[i])[0]
    fd = float(f[i + right[0]]) if len(right) else float(f[i])
    return fd, float(np.interp(fd, f, a)) / drive_amp


SP_WIDE = True             # ADOPTED 17 Dec 21:40 (case 3: error 4.83 -> 3.76 nm, trace-retrace 4.5 -> 2.6 nm): setpoint step as a small grid (amplitude x1/2/3 x ratio 0.88/0.80/0.72)
START_DRIVE = None         # problem 1's stiff route: start at this drive (V) at least, climb up to the 2 V drive limit
SLOW_CHECK = False         # problem 1's stiff route: measure slower scan rates before the final image (accuracy)
REQUIRE_ATTRACTIVE = True  # problem 3: a non-attractive final image is a failure. Problem 1's stiff-probe route
                           # uses this method but only needs a good image, so it sets this False.
ATT_MIN = 0.9            # attractive share that counts as attractive mode (search and final image)
RETRY_FRACS = (0.8, 0.7, 0.6)   # retry drives: +20 % (the far end of Asylum's +10 to +20 %), then +30 %, +40 %
RETRY_SET = ((1, 0.96), (0.5, 0.96), (0.25, 0.96), (2, 0.96), (4, 0.96), (1, 0.90), (1, 0.85))  # (x start amp, ratio)


def _retry_attractive(held, sweep, a_s, gain, log):
    """Rounds of retries further right of the peak; each round tries smaller, then larger amplitudes, then firmer
    setpoints (2 guarded lines each). Returns (a0, ratio, tvr, a0, fd, cal) at the first attractive setting under
    6 nN, or None; the caller then drives at the returned frequency and calibration."""
    a_cap, q_floor, flags = np.inf, 0.0, 0
    for frac in RETRY_FRACS:
        fd, cal = _offset_drive(sweep, frac)
        if fd <= _offset_drive(sweep, 0.9)[0]:
            continue                                                    # the sweep does not reach this far right
        Sx = lambda a, r, g: {**settings_of(a, r, g, cal), "drive_freq": fd}
        log(f"  not attractive: retrying at +{(1 - frac) * 100:.0f} % ({fd / 1e3:.2f} kHz)")
        for k, q in RETRY_SET:
            a = k * a_s
            if a >= a_cap or q < q_floor:
                continue                                                # never firmer than a flagged setting
            try:
                chk = _measure(held, Sx(a, q, gain), 2)
            except OutOfLines:
                log("    out of search lines: retry stopped")
                return None
            log(f"    A0 {a:.3f} V ratio {q:.2f}: attractive {chk['af']:.0%}, "
                f"trace-retrace {chk['tvr'] * 1e9:.2f} nm, force {chk['f'] * 1e9:.1f} nN")
            if chk["too_high"]:
                flags += 1
                a_cap, q_floor = min(a_cap, a), max(q_floor, q)
                try:
                    held.line(Sx(0.25 * a_s, 0.97, gain))                 # one light release line
                except OutOfLines:
                    return None
                if flags >= 2:
                    log("    second flagged line: retry stopped")
                    return None
                log("    line flagged: only lighter settings from now on")
                continue
            if chk["af"] >= ATT_MIN and chk["f"] < 6e-9:
                log(f"  attractive ({chk['af']:.0%}) at +{(1 - frac) * 100:.0f} %, A0 {a:.3f} V ratio {q:.2f}")
                return a, q, chk["tvr"], a, fd, cal
    log("  still not attractive after the retries")
    return None


FLIP = 0.5               # once attractive, a line below this attractive share has flipped to repulsive


def _measure(held, s, n=LINES_PER_TRIAL, attractive=False):
    """n lines at settings s. Once in attractive mode (large amplitude), a line that FLIPS to repulsive is
    dangerous (judge case 4: 79-112 nN at 4x/8x speed after a flip, which the force estimate did not see):
    stop at once and report it as too high."""
    recs = []
    for _ in range(n):
        r = held.line(s)
        recs.append(r)
        if r["too_high"] or (attractive and (r["af"] or 0) < FLIP):
            break
    good = recs[1:] if len(recs) > 1 else recs
    flipped = attractive and any((r["af"] or 0) < FLIP for r in recs)
    return dict(tvr=float(np.mean([r["tvr"] for r in good])), f=max(r["f"] for r in recs),
                af=float(min(r["af"] or 0 for r in good)), hr=float(np.nanmedian([r["hr"] for r in good])),
                too_high=any(r["too_high"] for r in recs) or flipped, flipped=flipped)


def _watched_fast(twin, fin, settings, ratio, log):
    """Final image at a fast speed, followed line by line. Stops it as soon as a line approaches the force limit
    (> F_WARN), flips out of attractive mode, or trace-retrace (median of the last 4 lines) runs above Q_WATCH x the
    fidelity proxy. Returns (run, None) if it completed cleanly, else (run, reason)."""
    from afm_common import engage_image, line_force, metrics_from, line_height_range, wait_stopped
    run = engage_image(twin, fin, {**settings, "_ratio": ratio}, engage_ratio=0.97)
    tv, hr = [], []
    try:
        for n, line in enumerate(run.lines(channels=list(C.LINE_CH))):     # allowed channels only: the force model
            f, mt = line_force(line), metrics_from(line)
            # quality only (trace-retrace, staying attractive): the line-profile force estimate is not used here
            if C.FLIP_GUARD["attractive"] and (mt.get("attractive_fraction") or 0) < FLIP:
                wait_stopped(run)
                return run, f"line {n} flipped to repulsive"
            if n >= 1:                                               # line 0 is the gentle engage line
                tv.append(mt.get("trace_retrace_rms") or np.nan)
                hr.append(line_height_range(line))
            if len(tv) >= 4:
                q, h = float(np.nanmedian(tv[-4:])), float(np.nanmedian(hr))
                if np.isfinite(q) and h > 0 and q > Q_WATCH * FID_FRAC * h:
                    wait_stopped(run)
                    return run, f"trace-retrace {q * 1e9:.2f} nm, {q / h:.1%} of the range"
    except Exception as e:
        log(f"  (could not follow the image: {type(e).__name__})")
        wait_stopped(run)
        return run, "lost the image"
    run.wait()
    return run, None


def _score(run, fin):
    """The same numbers final_image() reports, for an image taken by _watched_fast()."""
    sc = C.fidelity(run)
    sc["sim_time_s"] = fin["lines"] / fin["scan_rate"]
    sc["stopped_for_force"], sc["retakes"] = False, 0
    try:
        sc["attractive_fraction"] = C.image_metrics(run).get("attractive_fraction")
    except Exception:
        pass
    return sc


def solve(twin, final, search, log=print):
    t0 = time.time()
    cal = calibration(twin)
    fd, sweep = None, None
    if PEAK_FREQ:
        fd, cal, sweep = _peak_drive(twin, log)
    S = lambda a, r, g: {**settings_of(a, r, g, cal), **({"drive_freq": fd} if fd else {})}
    scale = min(1.0, K_REF / probe_k(twin))
    a0, ratio, gain0 = 0.12 * scale, 0.96, 20.0
    a_cap = 1.5
    if START_DRIVE:
        a0, a_cap = max(a0, START_DRIVE * cal), max(1.5, 2.0 * cal)
        log(f"  start drive {START_DRIVE * 1e3:.0f} mV: free amplitude {a0:.3f} V (up to {a_cap:.2f} V)")
    lines_used, sim_search, best = 0, 0.0, None
    g_flip = np.inf                                              # lowest gain that flipped attractive -> repulsive
    ladder = list(RATES) if RATES else [min(10.0, final["scan_rate"] * m) for m in SPEEDS]
    passed = []                                                  # speeds that passed, slowest first
    for k, f_rate in enumerate(ladder):
        m = f_rate / final["scan_rate"]
        # search window at the SAME tip speed and pixel size as a final image at f_rate (window shrinks if the search
        # rate would pass the 10 Hz limit)
        srch = C.scan_plan(final["scan_size"], final["points"], final["lines"], scan_rate=f_rate)[1] if RATES else search
        s_rate = srch["scan_rate"] if RATES else min(10.0, search["scan_rate"] * m)
        held = Held(twin, {**srch, "scan_rate": s_rate, "lines": 128 if k == 0 else 64}, S(a0, ratio, gain0))
        try:
            held.line()                                            # first line at the start settings
            if k == 0:                                             # find the attractive regime once
                prev, prev_tvr, att_tvr, att_a0, misses = a0, None, None, None, 0
                for _ in range(12):                                  # stiff probes start small (0.016 V on AC160)
                    chk = _measure(held, S(a0, ratio, gain0), 2)
                    if chk["too_high"]:                              # flagged: back to the last amplitude, stop
                        a0 = att_a0 if att_a0 is not None else prev
                        held.line(S(a0, ratio, gain0))
                        log(f"  line flagged at the larger amplitude: back to A0 {a0:.3f} V")
                        break
                    if (att_tvr is None and prev_tvr is not None and chk["tvr"] > 1.5 * prev_tvr and chk["tvr"] > 0.1 * chk["hr"]
                            and chk["hr"] > 3e-9):
                        # tracking collapsed (only meaningful with real relief: on a flat sample, ~1 nm rough,
                        # noise alone exceeds 10 % of the range; judge case 6 stopped there, still repulsive)
                        a0 = prev
                        log(f"  tracking lost: keeping A0 {a0:.3f} V")
                        break
                    if att_tvr is not None:
                        # peak drive, already attractive: keep the amplitude with the best trace-retrace. One step is
                        # too noisy to judge on tall rough samples (case 7, TipCheck: 14.5 -> 17.8 nm at the first
                        # step, while the map found 1.4 nm near 0.1 V), so stop only after TWO steps without a > 10 %
                        # improvement, or on leaving attractive mode, and go back to the best amplitude seen
                        if chk["af"] >= 0.9 and chk["tvr"] < 0.9 * att_tvr:
                            att_tvr, att_a0, misses = chk["tvr"], a0, 0
                        else:
                            misses += 1
                            if chk["af"] < 0.9 or misses >= 2:
                                a0 = att_a0
                                held.line(S(a0, ratio, gain0))
                                log(f"  no better ({chk['tvr'] * 1e9:.2f} nm, attractive {chk['af']:.0%}): best A0 {a0:.3f} V "
                                    f"({att_tvr * 1e9:.2f} nm)")
                                break
                    elif chk["af"] >= 0.9:
                        if att_tvr is None:
                            log(f"  attractive ({chk['af']:.0%}) at A0 {a0:.3f} V ratio {ratio:.2f}")
                            C.FLIP_GUARD["attractive"] = True    # final-image watch: a flip is dangerous
                        if not PEAK_FREQ:
                            break
                        # peak drive: larger amplitudes stay attractive and track better (map 17 Dec: AC160 0.016 V
                        # 36 % of range, 0.05 V ratio 0.75 1.4 nm; AC240 0.12 V vs 0.9 V one speed step): keep
                        # climbing while trace-retrace improves by > 10 %
                        att_tvr, att_a0, misses = chk["tvr"], a0, 0
                    if a0 >= a_cap:
                        if att_a0 is not None and a0 != att_a0:
                            a0 = att_a0
                            held.line(S(a0, ratio, gain0))
                        break
                    prev, prev_tvr, a0 = a0, chk["tvr"], min(a_cap, a0 * 1.5)
                    log(f"  attractive {chk['af']:.0%}{f', trace-retrace {att_tvr * 1e9:.2f} nm' if att_tvr else ''}: "
                        f"larger amplitude, A0 {a0:.3f} V (ratio {ratio:.2f})")
            if k == 0 and not C.FLIP_GUARD["attractive"] and sweep is not None:
                # never attractive at +10 %: Asylum's advice when attractive mode will not hold (drive further right,
                # a smaller drive amplitude, then a lower setpoint), repeated further right each round. A flagged
                # line caps the amplitude below it and the setpoint above it from then on; two flags end the retry.
                hit = _retry_attractive(held, sweep, 0.12 * scale, gain0, log)
                if hit:
                    a0, ratio, att_tvr, att_a0, fd, cal = hit
                    C.FLIP_GUARD["attractive"] = True
                else:
                    fd, cal = _offset_drive(sweep, 0.9)                     # back to the +10 % drive
            if k == 0 and PEAK_FREQ and att_tvr is not None:
                # peak drive: a FIRMER setpoint keeps attractive mode and tracks much better (map 17 Dec, AC160 at
                # 0.05 V: trace-retrace 6.8 / 3.6 / 3.5 / 1.4 nm at ratio 0.97 / 0.93 / 0.85 / 0.75, all attractive)
                best_tvr = _measure(held, S(a0, ratio, gain0), 2)["tvr"]
                if SP_WIDE:
                    # case 3 (stiff/soft, AC160) stopped at 0.016 V / 0.96 with 0 nN and 3.9 nm: floating too high. The
                    # map found 1.4 nm at 0.05 V / 0.75, still attractive: try amplitude AND setpoint together
                    a_best, q_best = a0, ratio
                    for mm in (1.0, 2.0, 3.0):
                        for q in (0.88, 0.80, 0.72):
                            chk = _measure(held, S(a0 * mm, q, gain0), 2, attractive=True)
                            log(f"  A0 {a0 * mm:.3f} V ratio {q:.2f}: trace-retrace {chk['tvr'] * 1e9:.2f} nm, "
                                f"attractive {chk['af']:.0%}, {chk['f'] * 1e9:.1f} nN")
                            if chk["too_high"] or chk["f"] > F_WARN:
                                held.line(S(a_best, q_best, gain0))
                                break                              # firmer at this amplitude only adds force
                            if chk["af"] >= 0.9 and chk["tvr"] < 0.9 * best_tvr:
                                a_best, q_best, best_tvr = a0 * mm, q, chk["tvr"]
                    a0, ratio = a_best, q_best
                    held.line(S(a0, ratio, gain0))
                    log(f"  chosen A0 {a0:.3f} V ratio {ratio:.2f} (trace-retrace {best_tvr * 1e9:.2f} nm)")
                for q in (() if SP_WIDE else (0.88, 0.80, 0.72)):
                    chk = _measure(held, S(a0, q, gain0), 2, attractive=True)
                    if chk["too_high"] or chk["af"] < 0.9 or chk["f"] > 6e-9 or chk["tvr"] > 0.9 * best_tvr:
                        held.line(S(a0, ratio, gain0))
                        log(f"  setpoint ratio {q:.2f}: no better ({chk['tvr'] * 1e9:.2f} nm, attractive {chk['af']:.0%}, "
                            f"{chk['f'] * 1e9:.1f} nN): keeping {ratio:.2f}")
                        break
                    ratio, best_tvr = q, chk["tvr"]
                    log(f"  setpoint ratio {q:.2f}: trace-retrace {best_tvr * 1e9:.2f} nm, attractive {chk['af']:.0%}")
            trials = []
            gains = sorted({min(100.0, gain0 * m ** p) for p in (0.5, 1.0, 1.3)})
            gains = [x for x in gains if x < g_flip / 1.2] or [min(gains[0], g_flip / 1.2)]
            for g in gains:
                r = _measure(held, S(a0, ratio, g), attractive=C.FLIP_GUARD["attractive"])
                trials.append((r["tvr"], g, r))
                if (r["tvr"] <= FID_FRAC * r["hr"] and r["af"] > 0.9 and not r["too_high"] and r["f"] < F_HEAD):
                    break                      # good, with force headroom: no need to try more gains, go faster
                if r["f"] >= F_WARN and not r["too_high"]:
                    log(f"  approaching the force limit at gain {g:.0f} ({r['f'] * 1e9:.1f} nN): stop here")
                    break
                if r["too_high"]:
                    if r.get("flipped"):
                        g_flip = min(g_flip, g)            # the gain, not the speed, flipped it: cap the gain
                    log(f"  {'flipped to repulsive' if r.get('flipped') else 'line flagged'} at gain {g:.0f}: "
                        f"gains below {g_flip / 1.2:.0f} from now on")
                    break
            safe_trials = [t for t in trials if not t[2]["too_high"]]
            tvr, g, r = min(safe_trials or trials, key=lambda t: t[0])
            if not safe_trials:
                r = {**r, "too_high": True}
            ok = tvr <= FID_FRAC * r["hr"] and r["f"] < F_WARN and r["af"] > 0.9 and not r["too_high"]
            headroom = ok and r["f"] < F_HEAD
            log(f"  speed x{m:.2g} ({f_rate:.2f} Hz final): best gain {g:.0f}, trace-retrace {tvr*1e9:.3f} nm "
                f"({tvr / r['hr']:.1%} of range), force {r['f']*1e9:.2f} nN, attractive {r['af']:.0%} -> {'pass' if ok else 'fail'}")
        except OutOfLines:
            ok = False
        finally:
            held.close()
            lines_used += len(held.lines)
            sim_search += len(held.lines) / s_rate
        if not ok:
            break
        best = dict(m=m, rate=f_rate, gain=g)
        passed.append(best)
        if f_rate >= 10.0 or not headroom:
            if not headroom:
                log(f"  {f_rate:.2f} Hz passes but with little force headroom ({r['f'] * 1e9:.1f} nN): no faster")
            break
    if best is None:                                               # even the slowest speed failed: use it anyway
        best = dict(m=ladder[0] / final["scan_rate"], rate=ladder[0], gain=gain0)
        log(f"  the slowest speed ({ladder[0]:.2f} Hz) did not meet the fidelity proxy; imaging there")
    fin = {**final, "scan_rate": best["rate"]}
    slow = 1.0
    if SLOW_CHECK:                                                 # problem 1 (stiff probes): accuracy over time
        slow = C.pick_rate(twin, {**search, "scan_rate": min(10.0, search["scan_rate"] * best["m"])},
                           S(a0, ratio, best["gain"]), log=log)
        fin["scan_rate"] *= slow
    run = None
    # fastest passing speed first; if that image starts to go wrong (quality, or approaching the force limit), stop it
    # and go back down to the next speed that passed. The slowest candidate is taken with the usual safe final image.
    for cand in sorted(passed, key=lambda b: -b["rate"])[:-1] if RATES and len(passed) > 1 else []:
        f_try = {**final, "scan_rate": cand["rate"]}
        run_try, why = _watched_fast(twin, f_try, S(a0, ratio, cand["gain"]), ratio, log)
        if why is None:
            run, best, fin = run_try, cand, f_try
            sc = _score(run_try, f_try)
            break
        log(f"  final image at {cand['rate']:.2f} Hz stopped ({why}): back down to a slower speed")
        best = None
    if run is None:
        if RATES and passed:
            best = sorted(passed, key=lambda b: -b["rate"])[-1] if best is None else best
            fin = {**final, "scan_rate": best["rate"]}
        run, sc = final_image(twin, fin, S(a0, ratio, best["gain"]), ratio=ratio)
    # problem 3 asks for an ATTRACTIVE image: a repulsive one is not an answer. The image is still kept (run_id),
    # but the result says plainly that attractive mode was not reached (share of phase > 90 deg, allowed channel).
    af = sc.get("attractive_fraction")
    attractive = (af is not None and np.isfinite(af) and af >= ATT_MIN) or not REQUIRE_ATTRACTIVE
    if not attractive:
        log(f"  FAILED: attractive mode not reached (final image {0 if af is None else af:.0%} attractive)")
    return dict(ok=bool(attractive), attractive_reached=bool(attractive), slow_factor=slow,
                **({} if attractive else dict(reason=f"attractive mode not reached "
                                                     f"(final image {0 if af is None else af:.0%} attractive)")),
                drive_freq=fd, rate_hz=best["rate"], speed_x=best["m"], gain=best["gain"], a0=a0, ratio=ratio,
                sim_time_s=sc["sim_time_s"], sim_search_s=sim_search, lines=lines_used, search_s=time.time() - t0,
                err_nm=sc["err_rms_nm"], maxforce_nN=sc["maxforce_nN"], attractive_share=sc.get("attractive_fraction"),
                run_id=run.id)
