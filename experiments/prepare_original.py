"""Build an evaluation copy of the data whose ground truth is the dataset's original raster masks
(Zenodo AMAZON.rar) instead of the masks repaired from the YOLO polygons.

Same tiles, same images, same splits as prepare_data.py; only masks/ and labels/ differ:
    masks   the original raster (0 forest, 1 non-forest; nothing is unlabelled)
    labels  that raster exported with prepare_data.mask_to_polygons, for mask mAP. Regions whose
            contour has fewer than three vertices cannot be written as a polygon and are dropped;
            the number is recorded.
Also measures how far the repaired masks agree with the originals (original_summary.json).

Nothing here is used for training.

Usage:
    python prepare_original.py --zenodo /path/to/extracted --data-dir work/data --out work/orig
"""
import argparse
import csv
import glob
import json
import os
import shutil

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from evaluate import CLASS_NAMES, IGNORE, SMALL_AREA, _long, imwrite
from prepare_data import mask_to_polygons, rasterize_labels, write_label

E8 = np.ones((3, 3), bool)
BINS = [1, 20, SMALL_AREA]      # patch sizes in pixels: under 20, and 20 to 1023


def read_mask(path):
    with open(_long(path), "rb") as f:
        a = np.array(Image.open(f))
    return a[..., 0] if a.ndim == 3 else a


def edge(m):
    return m & ~ndi.binary_erosion(m, structure=E8, border_value=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", required=True, help="folder the archive was extracted to")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"{a.out} exists"

    src = {os.path.splitext(os.path.basename(p))[0]: p
           for p in glob.glob(os.path.join(a.zenodo, "AMAZON", "*", "*", "*.tif")) if os.sep + "image" not in p}
    rows = list(csv.DictReader(open(os.path.join(a.data_dir, "split_assignment.csv"))))
    assert all(r["stem"] in src for r in rows)

    conf = np.zeros((2, 3), np.int64)               # original class x repaired class (+ unlabelled)
    n_orig, n_rep, n_kept = (np.zeros((2, 2), int) for _ in range(3))       # class x size bin
    far, agree, share, single = [], [], [], {"allf": 0, "allnf": 0}
    single_rep = {"allf": 0, "allnf": 0}
    regions = polygons = 0
    reexport = {0: [], 1: []}
    for r in rows:
        stem = r["stem"]
        m = read_mask(src[stem])
        assert m.shape == (512, 512) and set(np.unique(m)) <= {0, 1}, stem
        lab = np.where(m == 1, 0, 1).astype(np.uint8)       # the original stores forest as 1
        rep = read_mask(os.path.join(a.data_dir, "official", r["orig_split"], "masks", stem + ".png"))
        for c in CLASS_NAMES:
            for j, v in enumerate((0, 1, IGNORE)):
                conf[c, j] += int(((lab == c) & (rep == v)).sum())
            l, n = ndi.label(lab == c, structure=E8)
            size = np.bincount(l.ravel())[1:]
            kept = np.bincount(l.ravel(), weights=(rep == c).ravel())[1:] / np.maximum(size, 1)
            n_orig[c] += np.histogram(size[size < SMALL_AREA], BINS)[0]
            n_kept[c] += np.histogram(size[(size < SMALL_AREA) & (kept >= .5)], BINS)[0]
            s2 = np.bincount(ndi.label(rep == c, structure=E8)[0].ravel())[1:]
            n_rep[c] += np.histogram(s2[s2 < SMALL_AREA], BINS)[0]
            regions += n
        ok = rep != IGNORE
        agree.append(float((lab == rep)[ok].mean()))
        share.append(float((lab == 0).mean()))
        x, y = edge(lab == 0), edge(rep == 0)
        if x.any() and y.any():
            d = np.concatenate([ndi.distance_transform_edt(~y)[x], ndi.distance_transform_edt(~x)[y]])
            far.append(float((d > 2).mean()))
        for k, c in (("allf", 0), ("allnf", 1)):
            single[k] += bool((lab == c).all())
            single_rep[k] += bool((rep[ok] == c).all())

        polys = {c: mask_to_polygons((lab == c).astype(np.uint8)) for c in CLASS_NAMES}
        polygons += sum(map(len, polys.values()))
        for folder, sp in (("official", r["orig_split"]), ("spatial", r["split"])):
            if sp == "unused_buffer":
                continue
            root = os.path.join(a.out, folder, sp)
            for d in ("images", "labels", "masks"):
                os.makedirs(os.path.join(root, d), exist_ok=True)
            shutil.copy(_long(os.path.join(a.data_dir, folder, sp, "images", stem + ".png")),
                        _long(os.path.join(root, "images", stem + ".png")))
            imwrite(os.path.join(root, "masks", stem + ".png"), lab)
            lp = os.path.join(root, "labels", stem + ".txt")
            write_label(_long(lp), polys, 512, 512)
        back = rasterize_labels(_long(lp), 512, 512) if r["split"] != "unused_buffer" else None
        if back is not None:
            for c in CLASS_NAMES:
                g, p = lab == c, back[c].astype(bool)
                if (g | p).any():
                    reexport[c].append(float((g & p).sum() / (g | p).sum()))

    shutil.copy(os.path.join(a.data_dir, "split_assignment.csv"), a.out)
    for fn in ("spatial.yaml", "spatial_geo.yaml", "official.yaml"):
        y = open(os.path.join(a.data_dir, fn)).read()
        old = os.path.abspath(a.data_dir)
        assert old in y, (fn, old)
        open(os.path.join(a.out, fn), "w").write(y.replace(old, os.path.abspath(a.out)))

    lab_total = conf[:, :2].sum()
    iou = [float(conf[c, c] / (conf[c, :2].sum() + conf[:, c].sum() - conf[c, c])) for c in (0, 1)]
    summary = {
        "n_tiles": len(rows), "agree_pct": 100 * float((conf[0, 0] + conf[1, 1]) / lab_total),
        "agree_tile_min_pct": 100 * min(agree), "agree_tile_median_pct": 100 * float(np.median(agree)),
        "iou_forest": iou[0], "iou_nonforest": iou[1],
        "edge_gt2px_pct": 100 * float(np.mean(far)), "edge_gt2px_max_pct": 100 * max(far),
        "edge_tiles": len(far), "forest_share_pct": 100 * float(np.mean(share)),
        "single_class_original": single, "single_class_repaired": single_rep,
        "bins_px": BINS, "small_original": n_orig.tolist(), "small_repaired": n_rep.tolist(),
        "small_original_kept": n_kept.tolist(),
        "regions_original": int(regions), "polygons_written": int(polygons),
        "reexport_iou": {CLASS_NAMES[c]: float(np.mean(v)) for c, v in reexport.items()},
    }
    json.dump(summary, open(os.path.join(a.out, "original_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
