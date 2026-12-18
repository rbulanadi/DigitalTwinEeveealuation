"""submit_p1.py -- Problem 1: best image under the 10 nN force cap. Run with $AFM_KEY set."""
import time
import numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))   # shared code
import entry

API_KEY = "afm_PUT_YOUR_KEY_HERE"          # judges: replace with your key (or set $AFM_KEY)

t0 = time.time()
twin, final, search = entry.start(API_KEY)
if entry.C.probe_k(twin) > 10.0:         # stiff probe: attractive mode above resonance (see SUBMISSION_REPORT.md)
    import p3_fast_attractive as M
    M.PEAK_FREQ, M.SPEEDS, M.REQUIRE_ATTRACTIVE = True, (1,), False
    M.RATES = None                     # problem 1: the planned rate only (no speed ladder)
    M.SLOW_CHECK = True                # problem 1 is scored on accuracy: slow down if that tracks better
    print("stiff probe: attractive-mode imaging, driven above resonance")
    entry.report("p1", M.solve(twin, final, search, log=print), t0)
    raise SystemExit(0)
g = {"twin": twin, "RUN_LABEL": "p1", "SAMPLE_LABEL": "judge", "__name__": "__submission__",
     "OPTIONS": {"plots": False, "final_scan": final, "search_scan": search, "save_record": False, "slow_check": True}}
exec(compile(open("tuner.py").read(), "tuner.py", "exec"), g)
run = g["final"]
entry.C.wait_stopped(run)
tm, ch = g.get("timing") or {}, g.get("chosen") or {}
res = dict(ok=True, run_id=run.id, chosen=ch, search_lines=tm.get("search_lines"), search_s=tm.get("search_s"),
           final_s=tm.get("final_s"), stop=g.get("STOP_REASON", {}).get("text"),
           max_line_nN=max(o["f"] for o in g["obs"]) * 1e9)
entry.report("p1", res, t0)
