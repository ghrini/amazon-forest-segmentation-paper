"""Check the mask and box mAP of Table 2 (repaired labels) with the separate code of check_map.py.

Same definition as the paper (Ultralytics), written separately: letterbox, NMS, mask assembly,
polygon rasterisation on the quarter-resolution grid, best-region matching, 101-point AP.
Ground truth: the repaired YOLO labels in work/data/<folder>/<split>/labels.
Compared with <run>/eval/summary.json.

Writes audit/map_check_repaired.json. Usage: python check_map_repaired.py ZENODO [run-name-filter]
(ZENODO is only needed because check_map reads it at import.)
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_map as cm  # noqa: E402
from check_map import WORK, DEV, GROUPS, gt_polygons, predict, inside, box_iou, match_best, collect  # noqa: E402


def main():
    import boundary_yolo  # noqa: F401  (needed to unpickle)
    from ultralytics import YOLO
    want = sys.argv[2] if len(sys.argv) > 2 else ""
    dst = os.path.join(HERE, "map_check_repaired.json")
    res = json.load(open(dst)) if os.path.exists(dst) else {}
    cache = {}
    for g, (runs, folder, splits, imgsz) in GROUPS.items():
        pad = 16
        for f in sorted(glob.glob(os.path.join(WORK, runs, "*", "eval", "summary.json"))):
            rd = os.path.dirname(os.path.dirname(f))
            key = f"{g}/{os.path.basename(rd)}"
            if want not in key or key in res:
                continue
            stored = json.load(open(f))
            assert stored.get("imgsz", stored.get("meta", {}).get("imgsz")) == imgsz, rd
            model = YOLO(os.path.join(rd, "weights", "best.pt")).model.float().fuse(verbose=False).eval().to(DEV)
            out = {}
            for sp in splits:
                root = os.path.join(WORK, "data", folder, sp)
                rows = {"A": [], "box": []}
                for ip in sorted(glob.glob(os.path.join(root, "images", "*.png"))):
                    stem = os.path.basename(ip)[:-4]
                    if (folder, sp, stem, imgsz) not in cache:
                        cache[folder, sp, stem, imgsz] = gt_polygons(os.path.join(root, "labels", stem + ".txt"), imgsz, pad)
                    gc, gm, gb = cache[folder, sp, stem, imgsz]
                    s, conf, box, logits = predict(model, ip, imgsz, pad)
                    pc, cf = s.cpu().numpy(), conf.cpu().numpy()
                    cnt = np.bincount(gc, minlength=2)
                    no = np.zeros((len(pc), 10), bool)
                    pm = ((logits > 0) & inside(box, logits.shape[1], 0.25)).flatten(1).float()
                    gt = torch.from_numpy(gm).to(DEV).flatten(1).float()
                    inter = pm @ gt.T
                    iou = (inter / (pm.sum(1)[:, None] + gt.sum(1)[None] - inter).clamp(min=1e-7)).cpu().numpy()
                    rows["A"].append((match_best(iou, pc, gc), no, cf, pc, cnt))
                    bi = box_iou(box, torch.from_numpy(gb).to(DEV)).cpu().numpy()
                    rows["box"].append((match_best(bi, pc, gc), no, cf, pc, cnt))
                d = {k: collect(v, "ultra") for k, v in rows.items()}
                ins = stored[sp]["instance"]
                d["stored"] = {"map50": 100 * ins["MaskmAP50"], "map": 100 * ins["MaskmAP50_95"],
                               "box50": 100 * ins["BoxmAP50"], "box": 100 * ins["BoxmAP50_95"]}
                out[sp] = d
                print(f"{key:36s} {sp:8s} mask50 {d['stored']['map50']:6.2f} {d['A']['map50']:6.2f} | mask "
                      f"{d['stored']['map']:6.2f} {d['A']['map']:6.2f} | box50 {d['stored']['box50']:6.2f} "
                      f"{d['box']['map50']:6.2f} | box {d['stored']['box']:6.2f} {d['box']['map']:6.2f}", flush=True)
            res[key] = out
            json.dump(res, open(dst, "w"), indent=1)
            del model
            torch.cuda.empty_cache()
    diffs = [abs(v[sp]["stored"][a] - v[sp][k][b]) for v in res.values() for sp in v
             for a, k, b in (("map50", "A", "map50"), ("map", "A", "map"), ("box50", "box", "map50"), ("box", "box", "map"))]
    print(f"pairs {sum(len(v) for v in res.values())}  largest difference {max(diffs):.2f}  "
          f"duplicate rows {sum(cm.DUP.values())}  ALL DONE", flush=True)


if __name__ == "__main__":
    main()
