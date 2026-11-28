"""Evaluate every finished run on val, the spatial test split and the held-out scene
(--splits spatial, the default), or on the original split's val and test (--splits official).

Two families of metrics, computed identically for every model:

Instance (Ultralytics): mask/box mAP50 and mAP50-95 at conf=0.001.

Semantic (against the single-label masks under --data-dir: the repaired ones in work/data, or
the dataset's original rasters in work/orig, see prepare_original.py). Instance masks at conf=0.25 are
merged into one label per pixel: each pixel takes the class of the most confident
instance covering it, and pixels no instance covers count as errors. Unlike the
earlier per-class union, a pixel can no longer be both forest and non-forest.
  - IoU / precision / recall / F1 per class, pooled over the split
  - boundary F1 (Csurka et al., 2013) of the forest edge at a 2-px tolerance
  - small-patch detection: share of ground-truth components under 32x32 px of which
    at least half the pixels are predicted as their class
  - forest-cover error: |predicted - true| forest share per tile, in percentage points

Per-image values are saved so make_paper_assets.py can run paired tests.

Usage:
    python evaluate.py --data-dir data --runs runs [--splits official] [--imgsz 768] [--limit N]
    python evaluate.py --data-dir work/orig --runs runs --eval-dir evalo --save-maps
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NC, IGNORE, NONE = 2, 255, 254
CLASS_NAMES = {0: "Forest", 1: "Non-forest"}
SMALL_AREA = 32 * 32
TINY_AREA = 20          # patches of at least this many pixels are also counted on their own
BF_TOL = 2
# split set -> (folder under --data-dir, {split: (yaml, Ultralytics split)}); the folder holds
# <split>/images and <split>/masks. "official" is the dataset's original tile-random split.
SPLIT_SETS = {
    "spatial": ("spatial", {"val": ("spatial.yaml", "val"), "test": ("spatial.yaml", "test"),
                            "test_geo": ("spatial_geo.yaml", "test")}),
    "official": ("official", {"val": ("official.yaml", "val"), "test": ("official.yaml", "test")}),
}


def _long(path):
    """cv2 silently fails on Windows paths of 260+ characters; the \\\\?\\ prefix lifts that limit."""
    path = os.path.abspath(path)
    return "\\\\?\\" + path if os.name == "nt" and len(path) >= 240 else path


def imwrite(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    assert ok, path
    with open(_long(path), "wb") as f:
        f.write(buf.tobytes())


def imread(path, flags=cv2.IMREAD_COLOR):
    with open(_long(path), "rb") as f:
        return cv2.imdecode(np.frombuffer(f.read(), np.uint8), flags)


# --------------------------------------------------------------- prediction
def label_map(result, h, w):
    """Merge instance masks into one label per pixel (most confident instance wins)."""
    score = np.zeros((NC, h, w), np.float32)
    if result.masks is not None and len(result.masks.data):
        masks = result.masks.data.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        conf = result.boxes.conf.cpu().numpy()
        for m, c, s in zip(masks, cls, conf):
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            np.maximum(score[c], (m > 0.5) * s, out=score[c])
    lab = score.argmax(0).astype(np.uint8)
    lab[score.max(0) == 0] = NONE
    return lab


# ------------------------------------------------------------------ metrics
def boundary(mask):
    m = mask.astype(np.uint8)
    return (m ^ cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def boundary_counts(gt, pred, tol=BF_TOL):
    """Matched/total boundary pixels of the forest edge, ignoring unlabelled GT areas."""
    valid = cv2.dilate((gt == IGNORE).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    bg, bp = boundary(gt == 0) & valid, boundary(pred == 0) & valid
    if not bg.any() and not bp.any():
        return 0, 0, 0, 0
    dg = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 3)
    return int((dg[bp] <= tol).sum()), int(bp.sum()), int((dp[bg] <= tol).sum()), int(bg.sum())


def small_patches(gt, pred, c):
    n, cc, stats, _ = cv2.connectedComponentsWithStats((gt == c).astype(np.uint8), connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    ok = np.bincount(cc.ravel(), weights=(pred == c).ravel(), minlength=n)
    small = (size < SMALL_AREA) & (np.arange(n) > 0)
    found, big = 2 * ok >= size, size >= TINY_AREA
    return (int((small & found).sum()), int(small.sum()),
            int((small & big & found).sum()), int((small & big).sum()))


def per_image(gt, pred):
    valid = gt != IGNORE
    r = {"valid_px": int(valid.sum()), "assigned_px": int((valid & (pred != NONE)).sum())}
    for c in range(NC):
        g, p = (gt == c) & valid, (pred == c) & valid
        r[f"tp{c}"], r[f"fp{c}"], r[f"fn{c}"] = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
        r[f"iou{c}"] = r[f"tp{c}"] / max(r[f"tp{c}"] + r[f"fp{c}"] + r[f"fn{c}"], 1)
        (r[f"small_hit{c}"], r[f"small_tot{c}"], r[f"small20_hit{c}"],
         r[f"small20_tot{c}"]) = small_patches(np.where(valid, gt, IGNORE), pred, c)
    r["miou"] = (r["iou0"] + r["iou1"]) / 2
    r["bf_pm"], r["bf_pn"], r["bf_rm"], r["bf_rn"] = boundary_counts(gt, pred)
    p_ = r["bf_pm"] / max(r["bf_pn"], 1)
    q_ = r["bf_rm"] / max(r["bf_rn"], 1)
    r["bf"] = 2 * p_ * q_ / max(p_ + q_, 1e-9)
    r["forest_true_pct"] = 100 * ((gt == 0) & valid).sum() / max(valid.sum(), 1)
    r["forest_pred_pct"] = 100 * ((pred == 0) & valid).sum() / max(valid.sum(), 1)
    r["forest_abs_err_pp"] = abs(r["forest_pred_pct"] - r["forest_true_pct"])
    return r


def pooled(rows):
    s = lambda k: sum(r[k] for r in rows)
    out = {}
    for c, n in CLASS_NAMES.items():
        tp, fp, fn = s(f"tp{c}"), s(f"fp{c}"), s(f"fn{c}")
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"IoU_{n}"] = tp / max(tp + fp + fn, 1)
        out[f"Precision_{n}"], out[f"Recall_{n}"] = prec, rec
        out[f"F1_{n}"] = 2 * prec * rec / max(prec + rec, 1e-9)
        out[f"SmallPatchRecall_{n}"] = s(f"small_hit{c}") / max(s(f"small_tot{c}"), 1)
        out[f"SmallPatches_{n}"] = s(f"small_tot{c}")
        out[f"SmallPatchRecall20_{n}"] = s(f"small20_hit{c}") / max(s(f"small20_tot{c}"), 1)
        out[f"SmallPatches20_{n}"] = s(f"small20_tot{c}")
    out["mIoU"] = np.mean([out[f"IoU_{n}"] for n in CLASS_NAMES.values()])
    out["PixelAcc"] = (s("tp0") + s("tp1")) / max(s("valid_px"), 1)
    out["Coverage"] = s("assigned_px") / max(s("valid_px"), 1)
    bp, br = s("bf_pm") / max(s("bf_pn"), 1), s("bf_rm") / max(s("bf_rn"), 1)
    out["BoundaryF1"] = 2 * bp * br / max(bp + br, 1e-9)
    out["ForestCoverMAE_pp"] = float(np.mean([r["forest_abs_err_pp"] for r in rows]))
    out["n_images"] = len(rows)
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


# --------------------------------------------------------------------- model
def module_counts(model):
    import torch.nn as nn
    from boundary_yolo import CBAM, BoundaryRefinementModule, _seq
    seq = _seq(model.model)
    n_cbam = sum(isinstance(m, CBAM) for m in model.model.modules())
    n_brm = sum(isinstance(m, BoundaryRefinementModule) for m in model.model.modules())
    return {"cbam": n_cbam, "brm": n_brm, "levels": int(seq[-1].nl),
            "params_M": sum(p.numel() for p in model.model.parameters()) / 1e6}


def efficiency(model, imgsz, device, warm=10, runs=50):
    import torch
    from ultralytics.utils.torch_utils import get_flops
    m = model.model.to(device).eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        for _ in range(warm):
            m(x)
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            m(x)
        if device != "cpu":
            torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / runs
    gpu = torch.cuda.get_device_name(0) if device != "cpu" else "cpu"
    return {"GFLOPs": float(get_flops(m, imgsz)), "latency_ms": dt * 1000, "FPS": 1 / dt, "device": gpu}


def evaluate_run(run_dir, data_dir, splits, imgsz, mask_ratio, device, limit, save_maps, ev="eval"):
    from ultralytics import YOLO
    import boundary_yolo  # noqa: F401  (needed to unpickle CBAM/BRM)

    model = YOLO(os.path.join(run_dir, "weights", "best.pt"))
    os.makedirs(os.path.join(run_dir, ev), exist_ok=True)   # runs without saved maps need it too
    folder, split_map = SPLIT_SETS[splits]
    out = {"run": os.path.basename(run_dir), "splits": splits, "imgsz": imgsz,
           "modules": module_counts(model)}
    for split, (yaml_name, ul_split) in split_map.items():
        yaml_path = os.path.join(data_dir, yaml_name)
        r = model.val(data=yaml_path, split=ul_split, imgsz=imgsz, batch=8, conf=0.001, iou=0.7,
                      max_det=1000, mask_ratio=mask_ratio, overlap_mask=False, plots=False,
                      verbose=False, device=device, project=os.path.join(run_dir, ev),
                      name=f"val_{split}", exist_ok=True)
        inst = {"MaskmAP50": float(r.seg.map50), "MaskmAP50_95": float(r.seg.map),
                "BoxmAP50": float(r.box.map50), "BoxmAP50_95": float(r.box.map)}

        img_dir = os.path.join(data_dir, folder, split, "images")
        imgs = sorted(glob.glob(os.path.join(img_dir, "*.png")))[: limit or None]
        rows, map_dir = [], os.path.join(run_dir, ev, f"pred_{split}")
        if save_maps:
            os.makedirs(map_dir, exist_ok=True)
        for i in range(0, len(imgs), 8):
            chunk = imgs[i:i + 8]
            res = model.predict(chunk, imgsz=imgsz, conf=0.25, iou=0.7, max_det=1000,
                                retina_masks=True, verbose=False, device=device)
            for ip, rr in zip(chunk, res):
                stem = os.path.splitext(os.path.basename(ip))[0]
                gt = imread(os.path.join(data_dir, folder, split, "masks", stem + ".png"),
                            cv2.IMREAD_GRAYSCALE)
                pred = label_map(rr, *gt.shape)
                row = per_image(gt, pred)
                row["stem"] = stem
                rows.append(row)
                if save_maps:
                    imwrite(os.path.join(map_dir, stem + ".png"), pred)
        import pandas as pd
        pd.DataFrame(rows).to_csv(os.path.join(run_dir, ev, f"per_image_{split}.csv"), index=False)
        out[split] = {"instance": inst, "semantic": pooled(rows)}
        print(f"  {split:9s} mask mAP50={inst['MaskmAP50']:.4f}  mIoU={out[split]['semantic']['mIoU']:.4f}  "
              f"BF={out[split]['semantic']['BoundaryF1']:.4f}")
    out["efficiency"] = efficiency(model, imgsz, device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--splits", default="spatial", choices=sorted(SPLIT_SETS))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--mask-ratio", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="max images per split (smoke tests)")
    ap.add_argument("--force", action="store_true", help="re-evaluate runs that have results")
    ap.add_argument("--only", default="", help="comma-separated run names to evaluate (default: all)")
    ap.add_argument("--eval-dir", default="eval", help="sub-folder of each run for the results")
    ap.add_argument("--save-maps", action="store_true", help="save every run's label maps, not only seed 0")
    a = ap.parse_args()

    device = a.device if a.device == "cpu" else int(a.device)
    only = set(filter(None, a.only.split(",")))
    for run_dir in sorted(glob.glob(os.path.join(a.runs, "*"))):
        if not os.path.exists(os.path.join(run_dir, "DONE")):
            continue
        if only and os.path.basename(run_dir) not in only:
            continue
        dst = os.path.join(run_dir, a.eval_dir, "summary.json")
        if os.path.exists(dst) and not a.force:
            print(f"[skip] {os.path.basename(run_dir)} already evaluated")
            continue
        print(f"[eval] {os.path.basename(run_dir)}")
        save_maps = a.save_maps or os.path.basename(run_dir).endswith("_s0")
        res = evaluate_run(run_dir, a.data_dir, a.splits, a.imgsz, a.mask_ratio, device, a.limit, save_maps,
                           a.eval_dir)
        with open(os.path.join(run_dir, "run_meta.json")) as f:
            res["meta"] = json.load(f)
        with open(dst, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
