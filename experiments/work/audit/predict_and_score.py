"""Independent re-scoring: fresh predictions from best.pt, metrics written without evaluate.py.

Uses numpy / scipy / PIL only for the metrics. Writes one CSV per run and split to audit/out/.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(WORK))      # boundary_yolo, needed to unpickle
DATA = os.path.join(WORK, "data")
OUT = os.path.join(HERE, "out")
BS = chr(92)
E8 = np.ones((3, 3), bool)
GROUPS = {"spatial768": ("runs_768_spatial", "spatial", ("val", "test", "test_geo"), 768),
          "official768": ("runs_768_official", "official", ("val", "test"), 768),
          "prelim": ("runs_prelim", "official", ("val", "test"), 768),
          "spatial640": ("runs", "spatial", ("val", "test", "test_geo"), 640)}


def lp(p):
    p = os.path.abspath(p)
    return BS * 2 + "?" + BS + p if os.name == "nt" else p


def read_gray(p):
    with open(lp(p), "rb") as f:
        return np.array(Image.open(f))


def edges(m):
    return m & ~ndi.binary_erosion(m, structure=E8, border_value=1)


def merge(res, shape):
    """Paint instances from least to most confident, so the most confident ends on top."""
    lab = np.full(shape, 254, np.uint8)
    if res.masks is None:
        return lab
    masks, cls, conf = (x.cpu().numpy() for x in (res.masks.data, res.boxes.cls, res.boxes.conf))
    for k in np.argsort(conf, kind="stable"):
        m = masks[k] > 0.5
        assert m.shape == shape, (m.shape, shape)
        lab[m] = int(cls[k])
    return lab


def score(gt, pr):
    v = gt != 255
    r = {"valid": int(v.sum()), "covered": int((v & (pr != 254)).sum())}
    for c in (0, 1):
        r[f"i{c}"] = int(((gt == c) & (pr == c)).sum())
        r[f"u{c}"] = int((((gt == c) | (pr == c)) & v).sum())
        r[f"g{c}"] = int((gt == c).sum())
        r[f"p{c}"] = int(((pr == c) & v).sum())
        lab, n = ndi.label(gt == c, structure=E8)
        hit = tot = 0
        if n:
            size = np.bincount(lab.ravel(), minlength=n + 1)
            good = np.bincount(lab.ravel(), weights=(pr == c).ravel(), minlength=n + 1)
            small = [k for k in range(1, n + 1) if size[k] < 1024]
            tot, hit = len(small), sum(2 * good[k] >= size[k] for k in small)
        r[f"sh{c}"], r[f"st{c}"] = int(hit), int(tot)
    ok = ~ndi.binary_dilation(gt == 255, structure=E8)
    bg, bp = edges(gt == 0) & ok, edges(pr == 0) & ok
    dg = ndi.distance_transform_edt(~bg) if bg.any() else np.full(gt.shape, 1e9)
    dp = ndi.distance_transform_edt(~bp) if bp.any() else np.full(gt.shape, 1e9)
    r.update(pm=int((dg[bp] <= 2).sum()), pn=int(bp.sum()), rm=int((dp[bg] <= 2).sum()), rn=int(bg.sum()))
    return r


def main():
    import torch
    import boundary_yolo  # noqa: F401
    from ultralytics import YOLO
    os.makedirs(OUT, exist_ok=True)
    for g, (runs, folder, splits, imgsz) in GROUPS.items():
        for rd in sorted(glob.glob(os.path.join(WORK, runs, "*", ""))):
            rd = rd.rstrip(os.sep + "/")
            s = json.load(open(os.path.join(rd, "eval", "summary.json")))
            assert s.get("imgsz", s["meta"]["imgsz"]) == imgsz, rd
            todo = [sp for sp in splits if not os.path.exists(os.path.join(OUT, f"{g}__{os.path.basename(rd)}__{sp}.csv"))]
            if not todo:
                continue
            model = YOLO(os.path.join(rd, "weights", "best.pt"))
            for sp in todo:
                rows = []
                for ip in sorted(glob.glob(os.path.join(DATA, folder, sp, "images", "*.png"))):
                    stem = os.path.basename(ip)[:-4]
                    gt = read_gray(os.path.join(DATA, folder, sp, "masks", stem + ".png"))
                    res = model.predict(ip, imgsz=imgsz, conf=0.25, iou=0.7, max_det=1000,
                                        retina_masks=True, verbose=False, device=0)[0]
                    rows.append({"stem": stem, **score(gt, merge(res, gt.shape))})
                pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{g}__{os.path.basename(rd)}__{sp}.csv"), index=False)
            print("done", g, os.path.basename(rd), flush=True)
            del model
            torch.cuda.empty_cache()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
