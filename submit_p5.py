"""submit_p5.py -- Problem 5: blind tip estimation (radius, half-angle, shape) from GIVEN scans.

An analysis problem: this script never scans. Give it the scans to analyse:
    python submit_p5.py --h5 images.h5 [--h5 other.h5 ...]   downloaded image files (only the Height images and the
                                                             scan geometry are read, never the file's tip parameters)
    python submit_p5.py --run RUN_ID [--run RUN_ID ...]      existing image runs on the twin (read only)
Several scans of the same tip are combined (median radius and angle, shape by a confidence-weighted vote).
"""
import argparse
import os
import sys
import time

API_KEY = "afm_PUT_YOUR_KEY_HERE"          # judges: replace with your key (or set $AFM_KEY); needed for --run only

ap = argparse.ArgumentParser(description="Blind tip estimation from given scans (no scanning).")
ap.add_argument("--run", action="append", default=[], help="existing run id to analyse (repeatable)")
ap.add_argument("--h5", action="append", default=[], help="downloaded images.h5 to analyse (repeatable)")
a = ap.parse_args()
if not (a.run or a.h5):
    ap.print_usage()
    print("submit_p5.py: give the scans to analyse with --h5 FILE and/or --run RUN_ID (this script does not scan)")
    sys.exit(2)
a.h5 = [os.path.abspath(p) for p in a.h5]   # before entry changes to this script's folder
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))   # shared code
import entry
import p5_tip_estimate as M
t0 = time.time()
if a.h5 and not a.run:
    res = M.combine([M.analyse_h5(p) for p in a.h5])
else:
    twin = entry.C.connect(key=API_KEY)
    res = M.combine([M.analyse_run(twin, r) for r in a.run] + [M.analyse_h5(p) for p in a.h5])
res = {k: res[k] for k in ("shape", "radius_nm", "half_angle") if k in res}   # the estimate only
res["ok"] = True
entry.report("p5", res, t0)
