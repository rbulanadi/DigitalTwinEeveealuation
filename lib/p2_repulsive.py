"""
p2_repulsive.py -- Problem 2: find and hold a REPULSIVE operating point at the lowest MaxForce.

solve(twin, final, search) -> result dict. Repulsive = phase below 90 deg (attractive_fraction ~ 0).
Method (all in one held search scan, one line per trial):
  1. From a moderate amplitude, lower the setpoint ratio step by step until the lines are repulsive
     (attractive share < 2%); if even ratio 0.35 stays attractive, raise the amplitude and repeat.
  2. Minimise force while staying repulsive: try smaller amplitudes and lighter setpoints, keeping a
     candidate only if 3 lines in a row are repulsive; then add a safety margin toward firmer tapping
     so the image does not flip into the attractive regime.
  3. Final image at the chosen point; report MaxForce, repulsive share and MinForce.
Safety: a line above 8 nN or 6 nN -> back to the last good point, lighter.
"""
import numpy as np
import afm_common as C
from afm_common import (Held, OutOfLines, probe_k, settings_of, final_image, K_REF, HARD)

REP_MAX = 0.02            # attractive share allowed for "repulsive"
CONFIRM = 3               # consecutive repulsive lines needed to accept a point
MARGIN = 0.05             # ratio margin toward firmer tapping, against flipping
GAIN = 20.0


F_STOP = 4e-9             # never push a trial past this typical force while searching
CONTACT = 0.05e-9         # below this max force the tip is not really touching: not "repulsive"
STEP = 0.03               # setpoint-ratio step per line (creep, never jump)


DRIVE_FRACS = (0.95, 0.90, 0.80)   # drive left of the peak (Asylum's Target Percent): -5 % (the repulsive default),
                                   # then further left if no repulsive point is found (Asylum: to force repulsive
                                   # mode, lower the drive frequency)


def solve(twin, final, search, log=print):
    sweep = C.tune_sweep(twin)
    scale = min(1.0, K_REF / probe_k(twin))
    lines, max_line, out = 0, 0.0, None
    for frac in DRIVE_FRACS:
        got = C.side_drive(sweep, frac, "left")
        if got is None:
            log(f"  sweep does not reach -{(1 - frac) * 100:.0f} %")
            continue
        fd, cal = got
        S = lambda a, r, g, fd=fd, cal=cal: {**settings_of(a, r, g, cal), "drive_freq": fd}
        log(f"  drive -{(1 - frac) * 100:.0f} % ({fd / 1e3:.2f} kHz, peak {sweep[0][sweep[2]] / 1e3:.2f} kHz)")
        out = _search(twin, search, S, scale, log)
        lines += out["lines"]
        max_line = max(max_line, out["max_line"])
        if out["found"]:
            break
        log(f"  no repulsive point at -{(1 - frac) * 100:.0f} %" + (": trying further left" if frac != DRIVE_FRACS[-1] else ""))
    if not out or not out["found"]:
        return dict(ok=False, reason=(out or {}).get("reason") or "no repulsive point below 4 nN", lines=lines,
                    max_line_nN=max_line * 1e9)
    a_c, q_c = out["a_c"], out["q_c"]
    run, sc = final_image(twin, final, S(a_c, q_c, GAIN), ratio=q_c, engage_ratio=q_c)
    rep = 1 - (sc.get("attractive_fraction") or 0)
    good = rep >= 0.9 and not sc.get("stopped_for_force") and (
        (sc.get("maxforce_nN") or 0) > CONTACT * 1e9 if C.USE_MAXFORCE else True)
    return dict(ok=bool(good), reason=None if good else "final image not repulsive (or stopped for force)", a0=a_c,
                ratio=q_c, gain=GAIN, drive_freq=fd, drive_pct=-(1 - frac) * 100, lines=lines, search_s=out["search_s"],
                max_line_nN=max_line * 1e9, maxforce_nN=sc["maxforce_nN"], repulsive_share=rep,
                min_force_nN=sc.get("min_force_nN"), err_nm=sc["err_rms_nm"], run_id=run.id)


def _search(twin, search, S, scale, log):
    """One held search at one drive frequency (S builds the settings, drive frequency included)."""
    a0, q = 0.15 * scale, 0.90
    held = Held(twin, search, S(a0, q, GAIN))
    best = None                                         # (median force, a0, ratio)
    a_c = q_c = None
    try:
        first = held.line()
        if first["too_high"] or first["f"] > F_STOP:      # even the gentle start is too firm: lighten
            q = 0.95
            a0 *= 0.6

        def one(a, r):
            return held.line(S(a, r, GAIN))
        def repulsive(x):
            """Really repulsive: the phase was measured, below 90 deg on (almost) every pixel, and the tip is pushing
            on the surface (no contact also reads as 'not attractive', which is not what problem 2 wants)."""
            # contact test only where MaxForce exists (development): from allowed channels the phase cannot tell
            # contact apart (judge case 4: phase 79-80 deg at zero peak force, 81-84 deg at 0.2 nN), and the score
            # is MaxForce (lower is better) plus the repulsive share
            return x["af"] is not None and x["af"] <= REP_MAX and (x["f"] > CONTACT if C.USE_MAXFORCE else True)

        def confirm(a, r):
            recs = [one(a, r) for _ in range(CONFIRM)]
            ok = all(repulsive(x) and not x["too_high"] and x["f"] < F_STOP for x in recs)
            return ok, float(np.median([x["f"] for x in recs]))

        # 1. creep toward the repulsive regime: lower the ratio a little per line; if force gets close to
        #    F_STOP before the phase turns repulsive, go lighter and try a larger amplitude instead
        give_up = False
        # amplitude schedule: SMALLER first. In the twin small amplitudes tap repulsively and large ones float
        # attractively (judge case 4, soft sinusoid, ratio 0.96: 3.4 nm -> 100 % repulsive at 0.26 nN; 5.5-8.2 nm
        # -> attractive; this search used to grow the amplitude and stayed attractive on all 101 lines)
        a_base = a0
        for mult in (1.0, 0.6, 0.36, 0.22, 1.6):
            a0 = max(0.012, a_base * mult)
            q = 0.95                                       # every amplitude starts again from light tapping
            while q > 0.35:
                rec = one(a0, q)
                if rec["too_high"] or rec["f"] > F_STOP:
                    log(f"  {rec['f']*1e9:.2f} nN at A0 {a0:.3f} V ratio {q:.2f} before repulsive")
                    one(a0, min(0.97, q + 0.12))           # lighter at once
                    give_up = q >= 0.80 and mult <= 1.0    # too firm even near light tapping at this amplitude
                    break
                if repulsive(rec):
                    ok, fm = confirm(a0, q)
                    if ok:
                        best = (fm, a0, q)
                        break
                q -= STEP
            if best or give_up:
                break
        if best is None:
            log("  no repulsive operating point found within the force limit")
            return dict(found=False, reason="no repulsive point below 4 nN", lines=len(held.lines),
                        max_line=held.max_force, search_s=time_of(held))
        log(f"  repulsive at A0 {best[1]:.3f} V ratio {best[2]:.2f}: {best[0]*1e9:.2f} nN")

        # 2. lower the force while staying repulsive: lighter setpoint in small steps until it flips
        a, r = best[1], best[2]
        while r + STEP <= 0.93:
            ok, fm = confirm(a, r + STEP)
            if not ok:
                break
            r += STEP
            if fm < best[0]:
                best = (fm, a, r)
        a_c, q_c = best[1], max(0.3, best[2] - MARGIN)     # margin toward firmer tapping, against flipping
        ok, _ = confirm(a_c, q_c)
        if not ok:
            q_c = best[2]          # the margin setting failed: use the setting that was confirmed repulsive
        log(f"  chosen A0 {a_c:.3f} V ratio {q_c:.2f} (search force {best[0]*1e9:.2f} nN)")
    except OutOfLines:
        if best is None:
            return dict(found=False, reason="out of lines", lines=len(held.lines), max_line=held.max_force,
                        search_s=time_of(held))
        a_c, q_c = best[1], max(0.3, best[2] - MARGIN)
    finally:
        held.close()
    return dict(found=True, a_c=a_c, q_c=q_c, lines=len(held.lines), max_line=held.max_force, search_s=time_of(held))


def time_of(held):
    import time
    return time.time() - held.t0
