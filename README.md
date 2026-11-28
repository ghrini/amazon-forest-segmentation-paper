# Amazon forest segmentation with YOLO11-seg: label repair, spatial splits and evaluation

Code and results for training and evaluating YOLO11 segmentation models that map **forest and
non-forest** in Sentinel-2 tiles of the Brazilian Amazon. The repository covers:

- **Label repair** for the widely shared YOLO-polygon version of the dataset, whose polygons were
  exported with every hole filled (about 7% of pixels carried both classes).
- **Splits**: the dataset's original tile-random split, a spatially blocked split (5×5-tile
  blocks with a 1-tile buffer), and a fully unseen scene (MGRS tile T21LUH).
- **Models**: a YOLO11s-seg baseline and a boundary-aware variant (P2 level, CBAM, boundary
  refinement module, Focal-Tversky mask loss, scale-aware assignment), with an ablation.
- **Evaluation** on both the repaired labels and the dataset's original raster masks: pixel
  metrics on single-label maps, boundary F1, small-patch recall, mask/box mAP, paired per-tile
  tests with bootstrap confidence intervals.
- **Audit scripts** that recompute the scores with separately written code.

The class called `Deforming_Area` in the YOLO version is the original **non-forest** class
(cleared land, but also water, roads, natural non-forest and cloud), so this is single-date
forest/non-forest mapping, not detection of deforestation events.

## Data

Amazon subset of L. Bragagnolo et al., *Amazon and Atlantic Forest image datasets for semantic
segmentation*, Zenodo, 2021, <https://doi.org/10.5281/zenodo.4498086> (CC BY 4.0).
`experiments/prepare_data.py` reads the YOLO-polygon version (498 / 100 / 20 training, validation
and test tiles; the Zenodo release lists 499 training tiles). `experiments/prepare_original.py`
builds evaluation data from the original Zenodo raster masks.

Images, labels and model weights are not in this repository. `experiments/work/data/` holds the
split assignment of every tile (`split_assignment.csv`) and the dataset summaries.

## Results in this repository

Each run folder under `experiments/work/runs*/<variant>_s<seed>/` has the training arguments
(`args.yaml`), per-epoch metrics (`results.csv`), and two evaluation folders: `eval` (scores on the
repaired labels) and `evalo` (scores on the original Zenodo masks), each with `summary.json` and
per-tile CSVs.

| Folder | Split | Image size | Runs |
|---|---|---|---|
| `runs_768_spatial` | spatially blocked + unseen scene | 768 | baseline and full model × 3 seeds, ablation (seed 0) |
| `runs_768_official` | original tile-random split | 768 | baseline and full model × 3 seeds |
| `runs` | spatially blocked + unseen scene | 640 | baseline and full model × 3 seeds, ablation (seed 0) |

`experiments/work/audit/` holds the separate re-scoring code and its results (for example
`map_check.json` and `map_check_repaired.json`: mask and box mAP recomputed outside Ultralytics'
validator).

## Reproduce

Environment used: Python 3.12, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.155, one 32 GB GPU.

```bash
pip install "torch==2.11.*" torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.155 scipy pandas pypdf
cd experiments
```

Prepare the data (repaired labels, spatial split, YAML files) and audit the original labels:

```bash
python prepare_data.py --src /path/to/YOLO_Seg_Dataset --out work/data
python label_audit.py --src /path/to/YOLO_Seg_Dataset --out work/data/label_audit.json
python prepare_original.py --zenodo /path/to/extracted/zenodo --data-dir work/data --out work/orig
```

Train both splits at 768 px from one priority queue (finished runs are skipped, so the queue can
be stopped and restarted):

```bash
python run_queue.py --plan p768 --keep-awake \
  --group spatial work/data/spatial.yaml work/runs_768_spatial \
  --group official work/data/official.yaml work/runs_768_official \
  --gpus 0,0 --min-free-mb 7500 --budget-hours 100 \
  --extra --imgsz 768 --epochs 250 --patience 60 --batch 4 --weights yolo11s-seg.pt
```

Evaluate on the repaired labels (`eval`) and on the original masks (`evalo`), then build tables,
number macros and figures:

```bash
python evaluate.py --data-dir work/data --runs work/runs_768_spatial --imgsz 768
python evaluate.py --data-dir work/data --runs work/runs_768_official --splits official --imgsz 768
python evaluate.py --data-dir work/orig --eval-dir evalo --save-maps --runs work/runs_768_spatial --imgsz 768
python evaluate.py --data-dir work/orig --eval-dir evalo --save-maps --runs work/runs_768_official --splits official --imgsz 768
python make_paper_assets.py --data-dir work/data --runs work/runs_768_spatial \
  --group p640 work/runs --group official work/runs_768_official --out generated \
  --eval-dir evalo --gt-dir work/orig --compare-eval eval --map-check work/audit/map_check.json
```

`--gpus 0,0` runs two jobs on GPU 0; use `0,1` for two GPUs or `0` for one. On Windows,
prediction maps are written through `\\?\` paths because OpenCV fails silently on paths of 260 or
more characters.

## Files

| File | Purpose |
|---|---|
| `experiments/prepare_data.py` | label repair, spatial split, YAML files, `dataset_summary.json` |
| `experiments/prepare_original.py` | evaluation data with the original raster masks |
| `experiments/label_audit.py` | polygon nesting and split-leakage statistics of the original labels |
| `experiments/boundary_yolo.py` | model: P2 + CBAM + boundary refinement + Focal-Tversky + scale-aware assignment |
| `experiments/yolo11s-seg-p2.yaml` | model configuration with the P2 level |
| `experiments/train_one.py` | one variant × one seed |
| `experiments/run_queue.py` | priority queue of runs over GPU slots |
| `experiments/evaluate.py` | instance and semantic metrics, per-tile CSVs, efficiency |
| `experiments/make_paper_assets.py` | LaTeX tables, `\res{}` number macros, figures |
| `experiments/work/audit/` | separate re-scoring and data checks |

## Licence

AGPL-3.0 (see `LICENSE`), matching Ultralytics YOLO, on which the training code is built. The
dataset keeps its own CC BY 4.0 licence; cite Bragagnolo et al. (2021) when using it.
