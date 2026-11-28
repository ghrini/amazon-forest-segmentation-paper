"""Repair the shipped YOLO-seg labels and build a spatially disjoint split.

Labels. The shipped polygons are per-class *external* contours: every hole was filled,
so a forest polygon also covers the non-forest patches inside it (Forest + Non-forest
polygon area averages ~105% of each tile). Because each polygon's smallest enclosing
polygon is always of the other class, painting polygons largest-first restores the
original single-label forest / non-forest map. That map is saved as a mask (used as
evaluation ground truth) and re-exported as hole-preserving YOLO polygons (each hole is
joined to its outer contour by a zero-width cut, which even-odd filling leaves empty).

Split. The original 499/100/20 split is tile-random over five Sentinel-2 scenes, so most
test tiles have a neighbouring tile in train. Here one whole MGRS tile (T21LUH) is held out
as a geographic test set, the remaining scenes are split by square blocks of tiles, and
every train tile adjacent to a val/test tile is removed as a buffer. The same location seen
on two dates (T20LQN) always lands in the same split. The repaired official split is also
written, for comparability with prior work.

Usage:
    python prepare_data.py --src /path/to/YOLO_Seg_Dataset --out /path/to/data
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np

CLASS_NAMES = {0: "Forest", 1: "Non-forest"}
IGNORE = 255
STEM_RE = re.compile(r"^S2[AB]_MSIL2A_(\d{8})T\d+_N\d+_R\d+_(T\w+?)_\d{8}T\d+_(\d+)_(\d+)$")


# ----------------------------------------------------------------- label repair
def read_polygons(path, w, h):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        t = line.split()
        if len(t) < 7 or (len(t) - 1) % 2:
            continue
        xy = np.array(t[1:], np.float64).reshape(-1, 2) * (w, h)
        out.append((int(t[0]), np.round(xy).astype(np.int32)))
    return out


def rasterize_union(polys, h, w, nc=2):
    """Naive per-class rasterisation, i.e. what training on the shipped labels saw."""
    m = np.zeros((nc, h, w), np.uint8)
    for c, p in polys:
        cv2.fillPoly(m[c], [p], 1)
    return m


def reconstruct(polys, h, w):
    """Painter's order: each pixel takes the class of the smallest polygon covering it."""
    sem = np.full((h, w), IGNORE, np.uint8)
    for c, p in sorted(polys, key=lambda cp: -abs(cv2.contourArea(cp[1]))):
        cv2.fillPoly(sem, [p], int(c))
    return sem


def bridge(outer, holes):
    """Join each hole to the polygon with a zero-width cut at the closest vertex pair."""
    poly = outer.astype(np.float64)
    for hole in holes:
        hole = hole.astype(np.float64)
        d = ((poly[:, None, :] - hole[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        poly = np.concatenate([poly[: i + 1], hole[j:], hole[: j + 1], poly[i:]])
    return poly


def mask_to_polygons(mask, eps=0.5):
    """Hole-preserving polygons (pixel coords) for one binary class mask."""
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    simplify = lambda c: cv2.approxPolyDP(c, eps, True).reshape(-1, 2) if eps else c.reshape(-1, 2)
    out = []
    for i, c in enumerate(cnts):
        if hier[i][3] != -1:            # a hole: emitted together with its parent
            continue
        outer = simplify(c)
        if len(outer) < 3:
            continue
        holes, k = [], hier[i][2]       # first child, then walk siblings
        while k != -1:
            hole = simplify(cnts[k])
            if len(hole) >= 3:
                holes.append(hole)
            k = hier[k][0]
        out.append(bridge(outer, holes))
    return out


def write_label(path, polys_by_class, w, h):
    with open(path, "w") as f:
        for c, polys in polys_by_class.items():
            for p in polys:
                xy = np.clip(p / (w, h), 0, 1).reshape(-1)
                f.write(f"{c} " + " ".join(f"{v:.6f}" for v in xy) + "\n")


def rasterize_labels(path, h, w, nc=2):
    """Rasterise a label file exactly like Ultralytics does (cv2.fillPoly per polygon)."""
    m = np.zeros((nc, h, w), np.uint8)
    for c, p in read_polygons(path, w, h):
        cv2.fillPoly(m[c], [p], 1)
    return m


# ---------------------------------------------------------------------- split
def parse_stem(stem):
    m = STEM_RE.match(stem)
    if not m:
        raise ValueError(f"unexpected tile name: {stem}")
    date, tile, r, c = m.groups()
    return {"date": date, "tile": tile, "scene": f"{tile}_{date}", "row": int(r), "col": int(c)}


def spatial_split(tiles, geo_tile, block, frac_val, frac_test, seed):
    """Assign tiles to train/val/test/test_geo by spatial blocks, then buffer train."""
    rng = random.Random(seed)
    for t in tiles:
        t["block"] = f"{t['tile']}_{t['row'] // block}_{t['col'] // block}"
        t["split"] = None
        t["buffer"] = False
        if t["tile"] == geo_tile:
            t["split"] = "test_geo"

    by_fp = defaultdict(lambda: defaultdict(list))   # MGRS tile -> block -> tiles
    for t in tiles:
        if t["split"] is None:
            by_fp[t["tile"]][t["block"]].append(t)

    for fp in sorted(by_fp):
        blocks = sorted(by_fp[fp])
        rng.shuffle(blocks)
        n = sum(len(v) for v in by_fp[fp].values())
        got = Counter()
        for b in blocks:
            if got["test"] < frac_test * n:
                s = "test"
            elif got["val"] < frac_val * n:
                s = "val"
            else:
                s = "train"
            for t in by_fp[fp][b]:
                t["split"] = s
            got[s] += len(by_fp[fp][b])

    held = {(t["tile"], t["row"], t["col"]) for t in tiles if t["split"] in ("val", "test")}
    for t in tiles:
        if t["split"] != "train":
            continue
        if any((t["tile"], t["row"] + dr, t["col"] + dc) in held
               for dr in (-1, 0, 1) for dc in (-1, 0, 1)):
            t["buffer"] = True
            t["split"] = "unused_buffer"
    return tiles


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="YOLO_Seg_Dataset root (train/val/test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--geo-tile", default="T21LUH")
    ap.add_argument("--block", type=int, default=5, help="block side, in tiles")
    ap.add_argument("--frac-val", type=float, default=0.12)
    ap.add_argument("--frac-test", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=0.5, help="polygon simplification, px")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    work = os.path.join(args.out, "_repaired")
    for d in ("images", "labels", "masks"):
        os.makedirs(os.path.join(work, d), exist_ok=True)

    tiles, stats = [], defaultdict(list)
    for orig_split in ("train", "val", "test"):
        for ip in sorted(glob.glob(os.path.join(args.src, orig_split, "images", "*.png"))):
            stem = os.path.splitext(os.path.basename(ip))[0]
            img = cv2.imread(ip)
            h, w = img.shape[:2]
            polys = read_polygons(os.path.join(args.src, orig_split, "labels", stem + ".txt"), w, h)

            naive = rasterize_union(polys, h, w)
            sem = reconstruct(polys, h, w)
            new = {c: mask_to_polygons((sem == c).astype(np.uint8), args.eps) for c in CLASS_NAMES}

            shutil.copy(ip, os.path.join(work, "images", stem + ".png"))
            cv2.imwrite(os.path.join(work, "masks", stem + ".png"), sem)
            lp = os.path.join(work, "labels", stem + ".txt")
            write_label(lp, new, w, h)

            # how faithfully do the re-exported polygons reproduce the repaired mask?
            back = rasterize_labels(lp, h, w)
            for c in CLASS_NAMES:
                g, p = sem == c, back[c].astype(bool)
                stats[f"reexport_iou_{c}"].append((g & p).sum() / max((g | p).sum(), 1))
            stats["double_labelled"].append(float((naive.sum(0) > 1).mean()))
            stats["unlabelled_gap"].append(float((sem == IGNORE).mean()))
            for c in CLASS_NAMES:
                stats[f"share_{c}"].append(float((sem == c).mean()))
            stats["n_old_polys"].append(len(polys))
            stats["n_new_polys"].append(sum(len(v) for v in new.values()))

            t = parse_stem(stem)
            t.update(stem=stem, orig_split=orig_split)
            tiles.append(t)

    spatial_split(tiles, args.geo_tile, args.block, args.frac_val, args.frac_test, args.seed)

    def materialise(name, assign):
        root = os.path.join(args.out, name)
        if os.path.isdir(root):
            shutil.rmtree(root)
        for t in tiles:
            s = assign(t)
            if s is None:
                continue
            for d, ext in (("images", ".png"), ("labels", ".txt"), ("masks", ".png")):
                os.makedirs(os.path.join(root, s, d), exist_ok=True)
                shutil.copy(os.path.join(work, d, t["stem"] + ext), os.path.join(root, s, d, t["stem"] + ext))
        return root

    sp = materialise("spatial", lambda t: t["split"] if t["split"] != "unused_buffer" else None)
    of = materialise("official", lambda t: t["orig_split"])
    shutil.rmtree(work)

    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    yamls = {
        "spatial.yaml": (sp, "test"),
        "spatial_geo.yaml": (sp, "test_geo"),
        "official.yaml": (of, "test"),
    }
    for fn, (root, test_dir) in yamls.items():
        with open(os.path.join(args.out, fn), "w") as f:
            f.write(f"path: {os.path.abspath(root)}\ntrain: train/images\nval: val/images\n"
                    f"test: {test_dir}/images\nnames:\n{names}\n")

    with open(os.path.join(args.out, "split_assignment.csv"), "w", newline="") as f:
        cols = ["stem", "scene", "tile", "date", "row", "col", "block", "orig_split", "split", "buffer"]
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(tiles)

    counts = Counter(t["split"] for t in tiles)
    per_scene = defaultdict(Counter)
    for t in tiles:
        per_scene[t["scene"]][t["split"]] += 1
    summary = {
        "n_tiles": len(tiles),
        "spatial_split": dict(counts),
        "spatial_split_per_scene": {k: dict(v) for k, v in sorted(per_scene.items())},
        "official_split": dict(Counter(t["orig_split"] for t in tiles)),
        "double_labelled_pixels_before_pct": 100 * float(np.mean(stats["double_labelled"])),
        "unlabelled_gap_pixels_pct": 100 * float(np.mean(stats["unlabelled_gap"])),
        "forest_share_pct": 100 * float(np.mean(stats["share_0"])),
        "nonforest_share_pct": 100 * float(np.mean(stats["share_1"])),
        "reexport_iou_forest": float(np.mean(stats["reexport_iou_0"])),
        "reexport_iou_nonforest": float(np.mean(stats["reexport_iou_1"])),
        "polygons_before": int(np.sum(stats["n_old_polys"])),
        "polygons_after": int(np.sum(stats["n_new_polys"])),
        "params": vars(args),
    }
    with open(os.path.join(args.out, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # Guard rails: the repaired labels must reproduce the repaired masks, and no
    # val/test tile may touch a train tile.
    assert summary["reexport_iou_forest"] > 0.97 and summary["reexport_iou_nonforest"] > 0.97, \
        "re-exported polygons do not reproduce the repaired masks"
    train_loc = {(t["tile"], t["row"], t["col"]) for t in tiles if t["split"] == "train"}
    for t in tiles:
        if t["split"] in ("val", "test", "test_geo"):
            assert not any((t["tile"], t["row"] + dr, t["col"] + dc) in train_loc
                           for dr in (-1, 0, 1) for dc in (-1, 0, 1)), t["stem"]


if __name__ == "__main__":
    main()
