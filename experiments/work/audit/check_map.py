"""Check mask mAP on the original masks with code written separately from Ultralytics' validator.

Ultralytics is used only to load the weights. Letterbox, NMS, mask assembly, polygon rasterisation,
matching and AP are written here.

A. Same definition as the paper (Ultralytics): polygons of the label files, masks compared on the
   quarter-resolution grid, each prediction takes its best region, each region goes to the most
   confident of those predictions. Compared with <run>/evalo/summary.json.
B. Another definition: EVERY connected region of the original raster (argv[1], the extracted
   Zenodo archive), no polygons, 512x512 pixels, COCO matching and COCO AP. Shows whether the
   ordering of the models depends on the evaluator. B20: the same, but regions under 20 pixels are
   ignored (a prediction that matches only such a region is not counted as wrong).

Writes audit/map_check.json. Usage: python check_map.py ZENODO [run-name-filter]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(WORK))
sys.path.insert(0, HERE)
from predict_and_score import GROUPS, read_gray   # noqa: E402

E8 = np.ones((3, 3), bool)
THR = np.arange(10) * 0.05 + 0.5
DEV = "cuda:0"
TILE = 512
ORIG = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(sys.argv[1], "AMAZON", "*", "*", "*.tif"))
        if os.sep + "image" not in p}
DUP = {}


def lp(p):
    p = os.path.abspath(p)
    return chr(92) * 2 + "?" + chr(92) + p


# ---------------------------------------------------------------- ground truth
def gt_polygons(path, side, pad):
    """Quarter-grid masks and boxes of one label file, on the padded input."""
    full = side + 2 * pad
    cls, masks, boxes, seen = [], [], [], set()
    for line in open(lp(path)):
        v = line.split()
        if not v:
            continue
        p = np.array(v[1:], float).reshape(-1, 2) * side + pad
        box = (*p.min(0), *p.max(0))
        key = (v[0], *np.round(box, 2))
        if key in seen:                       # Ultralytics drops rows with the same class and box
            DUP[path] = DUP.get(path, 0) + 1
            continue
        seen.add(key)
        im = Image.new("L", (full, full))
        ImageDraw.Draw(im).polygon([(int(x), int(y)) for x, y in p], fill=1, outline=1)
        a = np.asarray(im, np.float32)
        mid = (a[1::4, 1::4] + a[1::4, 2::4] + a[2::4, 1::4] + a[2::4, 2::4]) / 4   # centre of each cell
        cls.append(int(v[0]))
        boxes.append(box)
        masks.append(mid >= 0.5)
    m = np.array(masks) if masks else np.zeros((0, full // 4, full // 4), bool)
    return np.array(cls, int), m, np.array(boxes, np.float32).reshape(-1, 4)


def gt_regions(stem):
    """Label image of all regions of the original raster, with the class and size of each."""
    a = read_gray(ORIG[stem])
    a = a[..., 0] if a.ndim == 3 else a
    l0, n0 = ndi.label(a == 1, structure=E8)
    l1, n1 = ndi.label(a != 1, structure=E8)
    lab = (np.where(l0 > 0, l0, l1 + n0) - 1).astype(np.int64)
    return lab, np.r_[np.zeros(n0, int), np.ones(n1, int)], np.bincount(lab.ravel(), minlength=n0 + n1)


# ----------------------------------------------------------------- prediction
def predict(model, path, side, pad):
    im = np.asarray(Image.open(lp(path)).convert("RGB"))
    assert im.shape == (TILE, TILE, 3)
    im = cv2.resize(im, (side, side), interpolation=cv2.INTER_LINEAR)
    x = np.full((side + 2 * pad,) * 2 + (3,), 114, np.uint8)
    x[pad:pad + side, pad:pad + side] = im
    x = torch.from_numpy(x).to(DEV).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        y, proto = model(x)[0]
    y, proto = y[0], proto[0]
    s, k = torch.where(y[4:6] > 0.001)        # class, anchor: one box may give both classes
    conf = y[4 + s, k]
    top = conf.argsort(descending=True)[:30000]
    s, k, conf = s[top], k[top], conf[top]
    cx, cy, w, h = y[:4, k]
    box = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1)
    keep = []
    for c in (0, 1):                          # NMS one class at a time
        i = torch.where(s == c)[0]
        keep.append(i[torchvision.ops.nms(box[i], conf[i], 0.7)])
    keep = torch.cat(keep)
    keep = keep[conf[keep].argsort(descending=True)][:1000]
    logits = (y[6:, k[keep]].T @ proto.flatten(1)).view(-1, *proto.shape[1:])
    return s[keep], conf[keep], box[keep], logits


def inside(box, n, scale):
    """Pixels whose index lies in [x1, x2) and [y1, y2)."""
    r = torch.arange(n, device=box.device)[None]
    b = box * scale
    return (((r >= b[:, 0:1]) & (r < b[:, 2:3]))[:, None, :]
            & ((r >= b[:, 1:2]) & (r < b[:, 3:4]))[:, :, None])


def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    i = (rb - lt).clamp(min=0).prod(2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
    return i / (area_a[:, None] + area_b[None] - i).clamp(min=1e-9)


# ------------------------------------------------------------------- matching
def match_best(iou, pc, gc):
    """A: each prediction proposes to its best region of its class; the most confident one wins."""
    tp = np.zeros((len(pc), 10), bool)
    if not len(gc) or not len(pc):
        return tp
    iou = np.where(pc[:, None] == gc[None], iou, -1)
    best, val = iou.argmax(1), iou.max(1)
    for t in range(10):
        taken = set()
        for d in np.where(val >= THR[t])[0]:        # predictions are sorted by confidence
            if best[d] not in taken:
                taken.add(best[d])
                tp[d, t] = True
    return tp


def match_coco(iou, pc, gc, ignore):
    """B: predictions by confidence; each takes the best region still free. Returns tp and ignored."""
    tp, ig = np.zeros((len(pc), 10), bool), np.zeros((len(pc), 10), bool)
    if not len(gc) or not len(pc):
        return tp, ig
    iou = np.where(pc[:, None] == gc[None], iou, -1)
    cand = []
    for d in np.where(iou.max(1) >= 0.5)[0]:
        gs = np.where(iou[d] >= 0.5)[0]
        cand.append((d, gs[np.argsort(-iou[d, gs], kind="stable")]))
    for t in range(10):
        taken = set()
        for d, gs in cand:
            for want in (False, True):              # counted regions first, then ignored ones
                free = [g for g in gs if iou[d, g] >= THR[t] and g not in taken and ignore[g] == want]
                if free:
                    taken.add(free[0])
                    (ig if want else tp)[d, t] = True
                    break
    return tp, ig


def ap_ultra(tp, conf, n):
    """101-point trapezoid over the interpolated precision envelope."""
    o = np.argsort(-conf, kind="stable")
    c = np.cumsum(tp[o])
    r, p = c / n, c / np.arange(1, len(o) + 1)
    r = np.concatenate(([0], r, [r[-1], 1]))
    p = np.concatenate(([1], p, [0, 0]))
    p = np.maximum.accumulate(p[::-1])[::-1]
    f = np.interp(np.arange(101) / 100, r, p)
    return float(((f[1:] + f[:-1]) / 2).sum() / 100)


def ap_coco(tp, conf, n, ig):
    o = np.argsort(-conf, kind="stable")
    o = o[~ig[o]]
    if not len(o):
        return 0.0
    c = np.cumsum(tp[o])
    r, p = c / n, c / np.arange(1, len(o) + 1)
    p = np.maximum.accumulate(p[::-1])[::-1]
    i = np.searchsorted(r, np.arange(101) / 100, side="left")
    return float(np.append(p, 0)[np.minimum(i, len(p))].mean())


def collect(rows, kind):
    """rows: (tp, ignored, conf, pred class, counted regions per class). mAP50 and mAP50-95 in %."""
    tp, ig, conf, pc = (np.concatenate([r[j] for r in rows]) for j in range(4))
    n = np.sum([r[4] for r in rows], 0)
    out = []
    for c in (0, 1):
        k = pc == c
        if n[c]:
            out.append([(ap_ultra(tp[k, t], conf[k], n[c]) if kind == "ultra" else
                         ap_coco(tp[k, t], conf[k], n[c], ig[k, t])) for t in range(10)] if k.any() else [0.0] * 10)
    out = 100 * np.array(out)
    return {"map50": float(out[:, 0].mean()), "map": float(out.mean()), "n": [int(v) for v in n]}


def main():
    import boundary_yolo  # noqa: F401  (needed to unpickle)
    from ultralytics import YOLO
    want = sys.argv[2] if len(sys.argv) > 2 else ""
    dst = os.path.join(HERE, "map_check.json")
    res = json.load(open(dst)) if os.path.exists(dst) else {}
    cache = {}
    for g, (runs, folder, splits, imgsz) in GROUPS.items():
        pad = 16                                # rectangular validation adds half a stride per side
        for f in sorted(glob.glob(os.path.join(WORK, runs, "*", "evalo", "summary.json"))):
            rd = os.path.dirname(os.path.dirname(f))
            key = f"{g}/{os.path.basename(rd)}"
            if want not in key or key in res:
                continue
            stored = json.load(open(f))
            assert stored["imgsz"] == imgsz
            model = YOLO(os.path.join(rd, "weights", "best.pt")).model.float().fuse(verbose=False).eval().to(DEV)
            out = {}
            for sp in splits:
                root = os.path.join(WORK, "orig", folder, sp)
                rows = {k: [] for k in ("box", "A", "B", "B20")}
                empty = 0
                for ip in sorted(glob.glob(os.path.join(root, "images", "*.png"))):
                    stem = os.path.basename(ip)[:-4]
                    if (stem, imgsz) not in cache:
                        cache[stem, imgsz] = (*gt_polygons(os.path.join(root, "labels", stem + ".txt"), imgsz, pad),
                                              gt_regions(stem))
                    gc, gm, gb, (lab, rc, size) = cache[stem, imgsz]
                    empty += int((~gm.any((1, 2))).sum())
                    s, conf, box, logits = predict(model, ip, imgsz, pad)
                    pc, cf = s.cpu().numpy(), conf.cpu().numpy()
                    cnt = np.bincount(gc, minlength=2)
                    # A and boxes
                    pm = ((logits > 0) & inside(box, logits.shape[1], 0.25)).flatten(1).float()
                    gt = torch.from_numpy(gm).to(DEV).flatten(1).float()
                    inter = pm @ gt.T
                    iou = (inter / (pm.sum(1)[:, None] + gt.sum(1)[None] - inter).clamp(min=1e-7)).cpu().numpy()
                    no = np.zeros((len(pc), 10), bool)
                    rows["A"].append((match_best(iou, pc, gc), no, cf, pc, cnt))
                    bi = box_iou(box, torch.from_numpy(gb).to(DEV)).cpu().numpy()
                    rows["box"].append((match_best(bi, pc, gc), no, cf, pc, cnt))
                    # B
                    full = imgsz + 2 * pad
                    flat = torch.from_numpy(lab.ravel()).to(DEV)
                    b5 = (box - pad) * (TILE / imgsz)
                    inter, area = [torch.zeros(0, len(rc), device=DEV)], [torch.zeros(0, device=DEV)]
                    for j in range(0, len(logits), 200):
                        m = F.interpolate(logits[j:j + 200][None], (full, full), mode="bilinear")[0]
                        m = m[:, pad:pad + imgsz, pad:pad + imgsz]
                        m = F.interpolate(m[None], (TILE, TILE), mode="bilinear")[0]
                        m = ((m > 0) & inside(b5[j:j + 200], TILE, 1)).flatten(1).float()
                        inter.append(torch.zeros(len(m), len(rc), device=DEV).index_add_(1, flat, m))
                        area.append(m.sum(1))
                    inter, area = torch.cat(inter), torch.cat(area)
                    sz = torch.from_numpy(size).to(DEV).float()
                    iou = (inter / (area[:, None] + sz[None] - inter)).cpu().numpy()
                    rows["B"].append((*match_coco(iou, pc, rc, np.zeros(len(rc), bool)), cf, pc,
                                      np.bincount(rc, minlength=2)))
                    rows["B20"].append((*match_coco(iou, pc, rc, size < 20), cf, pc,
                                        np.bincount(rc[size >= 20], minlength=2)))
                d = {k: collect(v, "ultra" if k in ("A", "box") else "coco") for k, v in rows.items()}
                ins = stored[sp]["instance"]
                d["stored"] = {"map50": 100 * ins["MaskmAP50"], "map": 100 * ins["MaskmAP50_95"],
                               "box50": 100 * ins["BoxmAP50"], "box": 100 * ins["BoxmAP50_95"]}
                d["empty_on_grid"] = empty
                out[sp] = d
                print(f"{key:36s} {sp:8s} mask50 {d['stored']['map50']:6.2f} {d['A']['map50']:6.2f} | mask "
                      f"{d['stored']['map']:6.2f} {d['A']['map']:6.2f} | box50 {d['stored']['box50']:6.2f} "
                      f"{d['box']['map50']:6.2f} | box {d['stored']['box']:6.2f} {d['box']['map']:6.2f} | B50 "
                      f"{d['B']['map50']:6.2f} B {d['B']['map']:6.2f} | B20 {d['B20']['map50']:6.2f} "
                      f"| regions {sum(d['A']['n'])} empty {empty} all {sum(d['B']['n'])} >=20 {sum(d['B20']['n'])}",
                      flush=True)
            res[key] = out
            json.dump(res, open(dst, "w"), indent=1)
    print("duplicate rows", sum(DUP.values()), "ALL DONE", flush=True)


if __name__ == "__main__":
    main()
