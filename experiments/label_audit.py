"""Quantify the two defects of the shipped dataset that the paper reports.

1. Nesting: for every polygon, the class of the smallest polygon enclosing it. If labels
   were exported as per-class external contours (holes filled), the enclosing polygon is
   always of the other class -- the property that makes painter's-order repair exact.
2. Leakage of the original split: test tiles with an 8-neighbour tile in train, and
   locations present in more than one split (same MGRS tile/row/col on another date).

Usage:
    python label_audit.py --src /path/to/YOLO_Seg_Dataset --out data/label_audit.json
"""
import argparse
import glob
import json
import os
from collections import Counter

import cv2
import numpy as np

from prepare_data import parse_stem, read_polygons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    pairs, n_polys, loc = Counter(), 0, {}
    for split in ("train", "val", "test"):
        for lp in sorted(glob.glob(os.path.join(a.src, split, "labels", "*.txt"))):
            stem = os.path.splitext(os.path.basename(lp))[0]
            t = parse_stem(stem)
            loc.setdefault((t["tile"], t["row"], t["col"]), set()).add(split)
            polys = read_polygons(lp, 512, 512)
            areas = [abs(cv2.contourArea(p)) for _, p in polys]
            order = np.argsort(areas)                      # smallest first
            for i, (c, p) in enumerate(polys):
                probe = (float(p[0][0]), float(p[0][1]))
                parent = None
                for j in order:
                    if j == i or areas[j] <= areas[i]:
                        continue
                    if cv2.pointPolygonTest(polys[j][1].reshape(-1, 1, 2), probe, False) > 0:
                        parent = polys[j][0]
                        break
                pairs["top" if parent is None else ("same" if parent == c else "other")] += 1
                n_polys += 1

    test_locs = [k for k, s in loc.items() if "test" in s]
    nb = sum(any("train" in loc.get((t, r + dr, c + dc), ()) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                 if (dr, dc) != (0, 0)) for t, r, c in test_locs)
    out = {
        "polygons": n_polys,
        "nested_in_other_class": pairs["other"],
        "nested_in_same_class": pairs["same"],
        "top_level": pairs["top"],
        "nested_pct": 100 * (pairs["other"] + pairs["same"]) / n_polys,
        "orig_test_tiles": len(test_locs),
        "orig_test_with_train_neighbour": nb,
        "orig_locations_in_multiple_splits": sum(len(s) > 1 for s in loc.values()),
    }
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
