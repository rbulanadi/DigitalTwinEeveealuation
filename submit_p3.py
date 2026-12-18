"""submit_p3.py -- Problem 3: fastest attractive-mode scan. Run with $AFM_KEY set, after the sample, probe and scan size are chosen."""
import time
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))   # shared code
import entry
import p3_fast_attractive as M

API_KEY = "afm_PUT_YOUR_KEY_HERE"          # judges: replace with your key (or set $AFM_KEY)

t0 = time.time()
twin, final, search = entry.start(API_KEY)
res = M.solve(twin, final, search, log=print)
entry.report("p3", res, t0)
