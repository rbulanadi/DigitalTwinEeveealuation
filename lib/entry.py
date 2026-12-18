"""entry.py -- shared start-up for the submit_pN.py scripts: connect, read the judge's scan, report."""
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)   # e.g. means over the (never read) truth marker
os.chdir(os.path.dirname(os.path.abspath(__file__)))      # frozen helpers next to this file
sys.path.insert(0, os.getcwd())
import afm_common as C


def start(key=None, peak=False):
    twin = C.connect(key=key)                             # the script's API_KEY, else $AFM_KEY; retries on drops
    C.stop_leftovers(twin)
    if peak:                                              # A/B variants: drive at the resonance peak
        C.peak_drive(twin)
    else:                                                 # never rely on the judge's Auto Tune: set -5 % explicitly
        C.set_drive(twin, 0.95, "left")
    k = C.probe_k(twin)                                   # spring constant (calibration value): for the force estimate
    s = twin.settings()["scan"]
    size = float(s.get("scan_size") or 1e-6)
    points = int(s.get("points") or 128)
    lines = int(s.get("lines") or 64)
    final, search = C.scan_plan(size, max(32, min(points, 1024)), max(16, min(lines, 512)))
    print(f"scan from the twin: {size*1e9:.0f} nm, {final['points']} x {final['lines']}, {final['scan_rate']:.2f} Hz; k {k:.2f} N/m")
    return twin, final, search


def report(problem, res, t0):
    res = {k: (v.item() if hasattr(v, "item") else v) for k, v in res.items()}
    res.update(problem=problem, wall_s=time.time() - t0)
    with open(os.path.join(os.path.dirname(os.getcwd()), f"result_{problem}.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("RESULT " + json.dumps(res, default=str), flush=True)
