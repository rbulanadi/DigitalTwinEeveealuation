"""train_force_lines.py -- learn whether a LINE was dangerous from allowed channels only.

Data: results/force_lines/*.npz (collect_force_lines.py): per line, afm_common.line_features (Amplitude, Phase,
Deflection, Height summaries and k, computed from every pixel) and the true peak MaxForce (first trace pixel
excluded). Validation holds out whole runs, and false alarms are counted on complete safe lines, per sample/probe.
Output: force_model.joblib (classifier, threshold) used by afm_common.force_estimate.

    python train_force_lines.py
"""
import collections
import glob
import os

import numpy as np

DANGER = 4e-9          # label: line peak above this
THRESHOLD = 0.2        # held-out runs: ~86 % of lines > 8 nN caught, ~0.1 % false alarms (AC55 with K_CAP: ~4 %)
K_CAP = 26.0           # features of stiffer probes are scaled as 26 N/m (no dangerous AC55 lines to learn from)
KSCALED = (2, 3, 8, 9)  # amp_drop_kN, kA_med, defl_dev_kN, defl_neg_kN


def load():
    F, y, g, meta = [], [], [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join("results", "force_lines", "*.npz")))):
        z = np.load(f, allow_pickle=True)
        ok = np.all(np.isfinite(z["F"]), axis=1) & np.isfinite(z["y"])
        if not ok.any():
            continue
        X = z["F"][ok].copy()
        k = 10 ** X[0, -1]
        if k > K_CAP:                                   # as afm_common.force_estimate does at runtime
            X[:, KSCALED] *= K_CAP / k
            X[:, -1] = np.log10(K_CAP)
        F.append(X); y.append(z["y"][ok]); g.append(np.full(ok.sum(), i))
        meta.append((i, str(z["title"]).split(", ")[-1], f"k={k:.0f}"))
    return np.vstack(F), np.concatenate(y), np.concatenate(g), {m[0]: m[1:] for m in meta}


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    import joblib
    F, y, g, meta = load()
    lab = y > DANGER
    print(f"{len(y)} lines from {len(meta)} runs: {lab.sum()} above 4 nN, {(y > 8e-9).sum()} above 8 nN "
          f"in {len(np.unique(g[y > 8e-9]))} runs")
    mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                                class_weight={0: 1, 1: 10}, l2_regularization=1.0)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(6, len(meta))).split(F, lab, g):
        p[te] = mk().fit(F[tr], lab[tr]).predict_proba(F[te])[:, 1]
    d8, safe = y > 8e-9, y < 2e-9
    print("held-out runs:")
    for thr in (0.5, 0.3, 0.2, 0.1, 0.05):
        hit = p >= thr
        print(f"  threshold {thr:4.2f}: catches {(hit & d8).sum()}/{d8.sum()} lines > 8 nN, "
              f"{(hit & lab & ~d8).sum()}/{(lab & ~d8).sum()} in 4-8 nN; false alarms {(hit & safe).sum()}/{safe.sum()} "
              f"safe lines ({(hit & safe).mean() / max(safe.mean(), 1e-9):.1%})")
    thr = THRESHOLD
    hit = p >= thr
    print(f"chosen threshold {thr:.3f}: catches {(hit & d8).mean() / max(d8.mean(), 1e-9):.0%} of lines > 8 nN")
    by = collections.defaultdict(lambda: [0, 0, 0, 0])
    for gi, h, dd, s in zip(g, hit, d8, safe):
        b = by[meta[gi]]
        if dd:
            b[2] += 1; b[3] += h
        elif s:
            b[0] += 1; b[1] += h
    for key, (ns, fa, nd, ca) in sorted(by.items()):
        print(f"  {key[0]:11s} {key[1]:5s}: false alarms {fa}/{ns} safe lines ({fa / max(ns, 1):.0%}); caught {ca}/{nd} dangerous")
    m = mk().fit(F, lab)
    joblib.dump(dict(model=m, threshold=thr, kind="line", danger=DANGER), "force_model.joblib")
    print("saved force_model.joblib (line model)")


if __name__ == "__main__":
    main()
