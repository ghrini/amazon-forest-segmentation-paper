"""Check the scores on the original masks (<run>/evalo), from the label maps saved there:

1. the same maps scored on the REPAIRED masks must give the earlier results (<run>/eval);
2. the same maps scored on the original masks with predict_and_score.score (numpy/scipy, written
   separately from evaluate.py), reading the masks straight from the extracted Zenodo archive
   (argv[1]), must give the new results.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from predict_and_score import GROUPS, lp, read_gray, score   # noqa: E402

orig = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(sys.argv[1], "AMAZON", "*", "*", "*.tif"))
        if os.sep + "image" not in p}


def original(stem):
    a = read_gray(orig[stem])
    a = a[..., 0] if a.ndim == 3 else a
    return np.where(a == 1, 0, 1).astype(np.uint8)


def pooled(d):
    s = d.sum(numeric_only=True)
    f = lambda p, q: 200 * p * q / (p + q)
    e = np.abs(d.p0 / d.valid - d.g0 / d.valid).mean() * 100
    return {"mIoU": 50 * (s.i0 / s.u0 + s.i1 / s.u1), "BoundaryF1": f(s.pm / s.pn, s.rm / s.rn),
            "F1_Non-forest": f(s.i1 / s.p1, s.i1 / s.g1),
            "SmallPatchRecall_Non-forest": 100 * s.sh1 / s.st1, "ForestCoverMAE_pp": e,
            "Coverage": 100 * s.covered / s.valid, "SmallPatches_Non-forest": s.st1}


def main():
    n = {"repaired": [], "original": []}
    for g, (runs, folder, splits, _) in GROUPS.items():
        for rd in sorted(glob.glob(os.path.join(WORK, runs, "*", "evalo", "summary.json"))):
            rd = os.path.dirname(os.path.dirname(rd))
            S = {k: json.load(open(os.path.join(rd, d, "summary.json"))) for k, d in
                 (("repaired", "eval"), ("original", "evalo"))}
            for sp in splits:
                mdir = os.path.join(rd, "evalo", "pred_" + sp)
                stems = sorted(f[:-4] for f in os.listdir(lp(mdir)))
                want = S["original"][sp]["semantic"]["n_images"]
                assert len(stems) == want == len(os.listdir(os.path.join(WORK, "data", folder, sp, "masks"))), mdir
                pr = {s: read_gray(os.path.join(mdir, s + ".png")) for s in stems}
                gt = {"repaired": lambda s: read_gray(os.path.join(WORK, "data", folder, sp, "masks", s + ".png")),
                      "original": original}
                for k in gt:
                    p = pooled(pd.DataFrame([score(gt[k](s), pr[s]) for s in stems]))
                    for m, v in p.items():
                        scale = 1 if m in ("ForestCoverMAE_pp", "SmallPatches_Non-forest") else 100
                        w = scale * S[k][sp]["semantic"][m]
                        n[k].append((abs(v - w), g, os.path.basename(rd), sp, m, v, w))
            print("checked", g, os.path.basename(rd), flush=True)
    for k, rows in n.items():
        rows.sort(reverse=True)
        print(f"\n{k}: {len(rows)} values; within 0.05: {sum(r[0] <= 0.05 for r in rows)}; "
              f"within 0.3: {sum(r[0] <= 0.3 for r in rows)}; largest differences (fresh vs stored):")
        for r in rows[:10]:
            print("   %.3f  %s %s %s %s  %.3f vs %.3f" % r)
    json.dump({k: [list(map(str, r)) for r in v] for k, v in n.items()}, open(os.path.join(HERE, "rescore_check.json"), "w"))


if __name__ == "__main__":
    main()
