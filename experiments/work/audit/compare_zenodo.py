"""Compare the repaired labels with the original Zenodo masks (argv[1] = extracted folder).
Also re-scores the saved seed-0 prediction maps against the original masks."""
import csv
import glob
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
B = chr(92)
E8 = np.ones((3, 3), bool)


def rd(p):
    p = os.path.abspath(p)
    with open(B * 2 + "?" + B + p, "rb") as f:
        return np.array(Image.open(f))


orig = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(sys.argv[1], "AMAZON", "*", "*", "*.tif"))
        if os.sep + "image" not in p}
print("original masks", len(orig))
vals = Counter()
stats, tot = [], Counter()
conf = np.zeros((2, 3), np.int64)
O = {}
for r in csv.DictReader(open(os.path.join(WORK, "data", "split_assignment.csv"))):
    a = rd(orig[r["stem"]])
    if a.ndim == 3:
        a = a[..., 0]
    vals.update(zip(*[x.tolist() for x in np.unique(a, return_counts=True)]))
    O[r["stem"]] = (a, r)
print("pixel values in the original masks", dict(vals))
pos = sorted(v for v in vals if v != 0)
for flip in (False, True):
    agree = []
    for stem, (a, r) in O.items():
        g = rd(os.path.join(WORK, "data", "official", r["orig_split"], "masks", stem + ".png"))
        forest = (a == 0) if flip else (a != 0)
        lab = np.where(forest, 0, 1)
        agree.append((g == lab)[g != 255].mean())
    print("forest =", "value 0" if flip else "non-zero", "-> mean agreement %.5f  min %.5f" % (np.mean(agree), np.min(agree)))
    if not flip or np.mean(agree) > best[0]:
        best = (np.mean(agree), flip)
flip = best[1]
rows = []
for stem, (a, r) in O.items():
    g = rd(os.path.join(WORK, "data", "official", r["orig_split"], "masks", stem + ".png"))
    lab = np.where((a == 0) if flip else (a != 0), 0, 1)
    for c in (0, 1):
        for j, v in enumerate((0, 1, 255)):
            conf[c, j] += ((lab == c) & (g == v)).sum()
    ok = g != 255
    iou = [((lab == c) & (g == c)).sum() / max((((lab == c) | (g == c)) & ok).sum(), 1) for c in (0, 1)]
    e = lambda m: m & ~ndi.binary_erosion(m, structure=E8, border_value=1)
    x, y = e(lab == 0), e(g == 0)
    far = 0.0
    if x.any() and y.any():
        d = np.concatenate([ndi.distance_transform_edt(~y)[x], ndi.distance_transform_edt(~x)[y]])
        far = (d > 2).mean()
    comp = lambda m: sum(1 for s in np.bincount(ndi.label(m, structure=E8)[0].ravel())[1:] if s < 1024)
    rows.append((stem, r["orig_split"], r["split"], (g == lab)[ok].mean(), (~ok).mean(), iou[0], iou[1], far,
                 comp(lab == 1), comp(g == 1), (lab == 0).mean()))
print("\nconfusion (rows original forest/non-forest; cols repaired forest, non-forest, unlabelled):\n", conf,
      "\npooled agreement on labelled pixels %.5f" % ((conf[0, 0] + conf[1, 1]) / conf[:, :2].sum()),
      "| unlabelled %.3f%%" % (100 * conf[:, 2].sum() / conf.sum()),
      "| pooled IoU forest %.4f non-forest %.4f" % tuple(conf[c, c] / (conf[c, :2].sum() + conf[:, c].sum() - conf[c, c]) for c in (0, 1)))
A = np.array([x[3:] for x in rows], float)
print("per tile agreement mean %.5f median %.5f min %.5f; edge pixels >2 px off: mean %.4f max %.4f" % (
    A[:, 0].mean(), np.median(A[:, 0]), A[:, 0].min(), A[:, 4].mean(), A[:, 4].max()))
print("small non-forest patches original %d repaired %d" % (A[:, 5].sum(), A[:, 6].sum()))
print("worst tiles:")
for x in sorted(rows, key=lambda x: x[3])[:8]:
    print("  ", x[0][-24:], x[1], x[2], "agree %.4f forest(orig) %.3f" % (x[3], x[-1]))
print("cloud tiles:", [(x[0][-5:], x[1], "agree %.4f" % x[3], "original forest share %.4f" % x[-1]) for x in rows
                       if "20200111T142701" in x[0] and x[0][-5:] in ("19_09", "19_08")])
print("single-class in ORIGINAL masks:", Counter((x[1], "all forest" if x[-1] == 1 else "all non-forest") for x in rows if x[-1] in (0, 1)))

print("\nseed-0 maps scored on repaired vs ORIGINAL masks (pooled mIoU, BF):")


def score(prs, gts):
    i, u = np.zeros(2), np.zeros(2)
    pm = pn = rm = rn = 0
    for p, g in zip(prs, gts):
        v = g != 255
        for c in (0, 1):
            i[c] += ((p == c) & (g == c)).sum()
            u[c] += (((p == c) | (g == c)) & v).sum()
        okk = ~ndi.binary_dilation(g == 255, structure=E8)
        bg, bp = e(g == 0) & okk, e(p == 0) & okk
        dg = ndi.distance_transform_edt(~bg) if bg.any() else np.full(g.shape, 1e9)
        dp = ndi.distance_transform_edt(~bp) if bp.any() else np.full(g.shape, 1e9)
        pm += (dg[bp] <= 2).sum(); pn += bp.sum(); rm += (dp[bg] <= 2).sum(); rn += bg.sum()
    P, R = pm / pn, rm / rn
    return 50 * (i / u).sum(), 200 * P * R / (P + R)


for grp, folder, sps in (("runs_768_spatial", "spatial", ("test", "test_geo")), ("runs_768_official", "official", ("val", "test")), ("runs_prelim", "official", ("test",))):
    for sp in sps:
        for v in ("baseline", "full"):
            fs = sorted(glob.glob(os.path.join(WORK, grp, v + "_s0", "eval", "pred_" + sp, "*.png")))
            fs = fs or sorted(os.path.join(WORK, grp, v + "_s0", "eval", "pred_" + sp, f) for f in os.listdir(
                B * 2 + "?" + B + os.path.abspath(os.path.join(WORK, grp, v + "_s0", "eval", "pred_" + sp))))
            prs = [rd(f) for f in fs]
            st = [os.path.basename(f)[:-4] for f in fs]
            g1 = [rd(os.path.join(WORK, "data", folder, sp, "masks", s + ".png")) for s in st]
            g2 = [np.where((O[s][0] == 0) if flip else (O[s][0] != 0), 0, 1) for s in st]
            a1, a2 = score(prs, g1), score(prs, g2)
            print(f"{grp:18s} {sp:8s} {v:8s} n={len(st)} repaired {a1[0]:.2f} {a1[1]:.2f} | original {a2[0]:.2f} {a2[1]:.2f}")
