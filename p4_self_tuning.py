"""
p4_self_tuning.py -- Problem 4: choose the integral gain LINE BY LINE while the image is scanned, so that the
loop tracks steps without ringing, on an unseen sample.

solve(twin, final, search) -> result dict. The image itself is scanned held: after every line the controller
picks the gain for the next line from that line's trace-retrace (lag) and error signal.
Controller:
  climb : gain x CLIMB per line while trace-retrace keeps improving by > 5%;
  settle: when it stops improving, or ringing appears (error jumps while trace-retrace rises), go back to the
          best gain so far (one step lower if ringing) and hold it; the line count at this point is reported;
  track : every DITHER_EVERY lines try +-15% for one line, adopt it only if clearly better.
Amplitude and setpoint stay at gentle values (scaled for the probe's stiffness).
"""
import time
import numpy as np
from afm_common import Held, OutOfLines, calibration, probe_k, settings_of, K_REF, fidelity, wait_stopped, HARD

G_START, G_MAX, CLIMB = 5.0, 100.0, 1.4
FAST_CLIMB = 2.0           # climb per improving line (A/B, 17 Dec: 9 -> 6 lines on case 4, equal on 1 and 5, +1 on 3)
DITHER_EVERY = 10


def solve(twin, final, search, log=print):
    """If the image has to be stopped for force, scan it again with 4x, then 8x the lines (up to 512), starting
    from the gain already learned: the crashes on tall steep samples (TipCheck) are at pixel 0 of trace lines,
    where the tip lands after the slow-axis step to the next row (7.8 nm per row at 64 lines over 500 nm)."""
    t0, g0, res = time.time(), G_START, None
    for k, mult in enumerate((1, 4, 8)):
        fin = {**final, "lines": int(min(512, final["lines"] * mult))}
        if k:
            log(f"  image stopped for force: scanning it again with {fin['lines']} lines "
                f"(row step {fin['scan_size'] / fin['lines'] * 1e9:.1f} nm), starting at gain {g0:.1f}")
        res = _solve_once(twin, fin, search, log, g0, 0.88 if k == 0 else 0.95)
        res["restarts"] = k
        if not res.pop("_stopped") or fin["lines"] >= 512:
            break
        g0 = max(G_START, res["final_gain"])
    res["search_s"] = time.time() - t0
    return res


def _solve_once(twin, final, search, log, g_start, ratio0=0.88):
    t0 = time.time()
    cal = calibration(twin)
    scale = min(1.0, K_REF / probe_k(twin))
    a0, ratio = 0.15 * scale, ratio0
    g = g_start
    held = Held(twin, final, settings_of(a0, 0.97, 30.0, cal))      # gentle engage line (landing overshoot)
    mode, best_m, best_g, settle_at, prev_err, flat, crashes = "climb", np.inf, g, None, None, 0, 0
    hist = []
    try:
        held.line()                                        # the engage line
        rec = held.line(settings_of(a0, ratio, g, cal))
        while True:
            m, err = rec["tvr"], rec["err"]
            hist.append((g, m, err, rec["f"]))
            ringing = prev_err is not None and err > 1.5 * prev_err and m > 1.1 * best_m
            if mode == "climb":
                if m < 0.95 * best_m and not ringing:
                    best_m, best_g, flat = m, g, 0
                    g = min(G_MAX, g * (FAST_CLIMB or CLIMB))
                else:
                    flat += 1
                    if ringing or m > 1.15 * best_m or flat >= 2 or g >= G_MAX:
                        g = best_g / (CLIMB if ringing else 1.0)
                        mode, settle_at = "track", len(held.lines)
                        log(f"  settled at line {settle_at}: gain {g:.1f}{' (ringing seen)' if ringing else ''}")
                    else:
                        g = min(G_MAX, g * CLIMB)
            elif mode == "track":
                best_m = min(best_m, m) if g == best_g else best_m
                n = len(held.lines)
                if n % DITHER_EVERY == 0:
                    trial_g = g * (1.15 if (n // DITHER_EVERY) % 2 else 1 / 1.15)
                    trial = held.line(settings_of(a0, ratio, trial_g, cal))
                    if trial["tvr"] < 0.95 * m and trial["err"] <= 1.2 * err:
                        g, best_g = trial_g, trial_g
                    rec = trial
                    prev_err = rec["err"]
                    continue
            if rec["too_high"]:                                   # HARD safety: back off at once, stop if it persists
                crashes += 1
                if crashes >= 1:          # one line over the cap already invalidates the image: rescan at once
                    log(f"  line above {HARD*1e9:.0f} nN again ({rec['f']*1e9:.0f} nN): stopping the image")
                    break
                ratio, g, mode = 0.95, min(G_MAX, max(best_g, g) * 1.5), "safe"   # lighter AND faster tracking
                log(f"  line above {HARD*1e9:.0f} nN ({rec['f']*1e9:.0f} nN): light tapping (ratio 0.95), gain up to {g:.1f}, no more trials")
            elif rec["f"] > 6e-9:
                g = max(G_START, g / CLIMB)                       # force rising: less aggressive loop
            prev_err = err
            rec = held.line(settings_of(a0, ratio, g, cal))
    except (OutOfLines, StopIteration):
        pass
    finally:
        if crashes < 1:
            # Held stops one line short (it is built for search scans); this image is the result: finish it
            try:
                held.run.next(scan=settings_of(a0, ratio, g, cal))
                held.run.hold(False)
                held.run.wait()
            except Exception:
                wait_stopped(held.run)
        else:
            wait_stopped(held.run)
    try:
        sc = fidelity(held.run)
    except Exception:
        sc = {}
    tv = np.array([h[1] for h in hist])
    er = np.array([h[2] for h in hist])
    after = slice(settle_at or 0, None)
    return dict(ok=True, _stopped=crashes >= 1, settle_lines=settle_at, final_gain=g, a0=a0, ratio=ratio, lines=len(held.lines),
                tvr_mean_nm=float(np.nanmean(tv)) * 1e9, err_mean_nm=float(np.nanmean(er)) * 1e9,
                tvr_after_settle_nm=float(np.nanmean(tv[after])) * 1e9 if len(tv) else None,
                err_nm=sc.get("err_rms_nm"), maxforce_nN=sc.get("maxforce_nN"),
                max_line_nN=held.max_force * 1e9, search_s=time.time() - t0, run_id=held.run.id)
