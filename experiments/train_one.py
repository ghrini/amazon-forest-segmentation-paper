"""Train one model variant with one seed. One process per run keeps runs isolated.

Variants form a cumulative ablation from the stock baseline to the full model:
    baseline      YOLO11s-seg
    p2            + P2/4 level (P2-sourced prototypes, COCO weights remapped)
    p2_cbam       + CBAM after backbone C3k2 stages
    p2_cbam_brm   + Boundary Refinement Module on the prototype bank
    full          + Focal-Tversky mask loss + scale-aware label assignment
    full_noscale  full without scale-aware assignment (isolates the assigner)

A finished run writes DONE into its directory and is skipped when re-launched.
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VARIANTS = {
    "baseline":     None,
    "p2":           dict(use_cbam=False, use_brm=False, custom_loss=False, scale=False),
    "p2_cbam":      dict(use_cbam=True,  use_brm=False, custom_loss=False, scale=False),
    "p2_cbam_brm":  dict(use_cbam=True,  use_brm=True,  custom_loss=False, scale=False),
    "full":         dict(use_cbam=True,  use_brm=True,  custom_loss=True,  scale=True),
    "full_noscale": dict(use_cbam=True,  use_brm=True,  custom_loss=True,  scale=False),
}


def common_args(a):
    return dict(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
        workers=a.workers, seed=a.seed, deterministic=True, project=a.project,
        exist_ok=True, plots=False, val=True, pretrained=True, fraction=a.fraction,
        mask_ratio=a.mask_ratio, overlap_mask=False, amp=True, max_det=1000,
        optimizer="AdamW", lr0=1e-3, lrf=0.01, cos_lr=True, weight_decay=5e-4,
        warmup_epochs=min(5.0, a.epochs / 10), patience=a.patience,
        # augmentation: orientation-free nadir imagery, gentle scaling for tiny masks
        degrees=90.0, flipud=0.5, fliplr=0.5, mosaic=0.5,
        close_mosaic=min(30, a.epochs // 5), copy_paste=0.3, copy_paste_mode="flip",
        scale=0.3, translate=0.1, hsv_h=0.015, hsv_s=0.4, hsv_v=0.3,
        shear=0.0, perspective=0.0, mixup=0.0, cutmix=0.0, erasing=0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--mask-ratio", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--weights", default="yolo11s-seg.pt")
    a = ap.parse_args()
    a.project, a.data = os.path.abspath(a.project), os.path.abspath(a.data)

    name = a.name or f"{a.variant}_s{a.seed}"
    run_dir = os.path.join(a.project, name)
    if os.path.exists(os.path.join(run_dir, "DONE")):
        print(f"[skip] {name} already finished")
        return
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)          # an interrupted run restarts from scratch

    import boundary_yolo as B
    from ultralytics import YOLO, __version__ as ul_version

    t0 = time.time()
    cfg = VARIANTS[a.variant]
    model = YOLO(a.weights)
    if cfg is None:
        model.train(**common_args(a), name=name)
    else:
        B.BoundaryAwareSegLoss.scale_ranges = B.SCALE_RANGES if cfg["scale"] else None
        trainer = B.make_trainer(os.path.join(HERE, "yolo11s-seg-p2.yaml"),
                                 use_cbam=cfg["use_cbam"], use_brm=cfg["use_brm"],
                                 custom_loss=cfg["custom_loss"], transfer=a.weights)
        model.train(**common_args(a), name=name, trainer=trainer)

    meta = dict(variant=a.variant, seed=a.seed, name=name, data=a.data, imgsz=a.imgsz,
                epochs=a.epochs, batch=a.batch, mask_ratio=a.mask_ratio,
                train_minutes=(time.time() - t0) / 60, ultralytics=ul_version,
                config=cfg, args=common_args(a))
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    open(os.path.join(run_dir, "DONE"), "w").close()
    print(f"[done] {name} in {meta['train_minutes']:.1f} min")


if __name__ == "__main__":
    main()
