"""Turn evaluation outputs into LaTeX tables, number macros and figures.

Every reported number comes from here. results.tex defines \\res{key} values; a LaTeX document
can define \\res to print a red "??" for a missing key, so a draft never carries an invented value.

Outputs (into --out):
    results.tex             \\res{...} values: dataset statistics, metrics, tests
    tab_main.tex            baseline vs proposed, mean +- std over seeds, two test sets
    tab_ablation.tex        cumulative component ablation (seed 0)
    tab_protocol.tex        the same comparison under every evaluation protocol (with --group)
    tab_repaired.tex        the protocol table on the second set of labels (with --compare-eval)
    fig_split.pdf           spatial layout of the train/val/test tiles
    fig_qualitative.pdf     image | ground truth | baseline | proposed
    results_summary.json    everything above in machine-readable form

--runs is the main protocol. Each --group NAME DIR adds another set of runs whose macros are
prefixed "NAME:" (e.g. \\res{official:test/base/miou}); --reported adds the preliminary
single-run comparison's numbers (its evaluation_metrics.csv) to the protocol table.

--eval-dir names the results folder inside each run. "eval" holds the scores on the repaired masks,
"evalo" those on the dataset's original raster masks (work/orig, --gt-dir). --compare-eval eval adds
the first set next to the second, with macros prefixed "rep:".

Usage:
    python make_paper_assets.py --data-dir work/data --runs work/runs --out generated
    python make_paper_assets.py --data-dir work/data --runs work/runs_768_spatial --group p640 work/runs \\
        --group official work/runs_768_official --out generated \\
        --eval-dir evalo --gt-dir work/orig --compare-eval eval \\
        --map-check work/audit/map_check.json
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

SPLITS = ("val", "test", "test_geo")
BASE, PROP = "baseline", "full"
MODEL = "BAF-YOLO11Seg"
ABLATION = [("baseline", "YOLO11s-seg (baseline)"),
            ("p2", "+ P2 level"),
            ("p2_cbam", "+ CBAM"),
            ("p2_cbam_brm", "+ BRM"),
            ("full", "+ FT loss, scale assign. (proposed)"),
            ("full_noscale", "proposed w/o scale assign.")]
# (key in summary, label, higher_is_better, scale)
SEM = [("mIoU", "mIoU", True, 100), ("F1_Non-forest", "F1$_{\\mathrm{NF}}$", True, 100),
       ("BoundaryF1", "BF", True, 100), ("SmallPatchRecall_Non-forest", "SPR$_{\\mathrm{NF}}$", True, 100),
       ("ForestCoverMAE_pp", "Cover err.", False, 1)]
INST = [("MaskmAP50", "mAP$_{50}^{m}$", True, 100), ("MaskmAP50_95", "mAP$^{m}$", True, 100)]


def load_runs(runs_dir, ev="eval"):
    runs = defaultdict(dict)        # variant -> seed -> summary
    for f in glob.glob(os.path.join(runs_dir, "*", ev, "summary.json")):
        s = json.load(open(f))
        runs[s["meta"]["variant"]][int(s["meta"]["seed"])] = s | {"_ev": os.path.dirname(f)}
    return runs


def metric(s, split, key):
    for fam in ("semantic", "instance"):
        if key in s.get(split, {}).get(fam, {}):
            return s[split][fam][key]
    return None


def agg(runs, variant, split, key, scale):
    vals = [metric(s, split, key) for s in runs.get(variant, {}).values()]
    vals = [v * scale for v in vals if v is not None]
    if not vals:
        return None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def fmt(a, digits=1, bold=False):
    if a is None:
        return "--"
    m, sd, _ = a
    s = f"{m:.{digits}f}" + (f"$\\pm${sd:.{digits}f}" if sd is not None else "")
    return f"\\textbf{{{s}}}" if bold else s


# ------------------------------------------------------------------ statistics
def paired(runs, split, col, blocks=None):
    """Per-image metric averaged over seeds, matched by tile, proposed minus baseline."""
    import pandas as pd
    from scipy.stats import wilcoxon

    def mean_over_seeds(variant):
        frames = []
        for s in runs.get(variant, {}).values():
            p = os.path.join(s["_ev"], f"per_image_{split}.csv")
            if os.path.exists(p):
                f = pd.read_csv(p).set_index("stem")
                if col == "miou_present":   # a class absent from label and prediction is left out
                    iou = [f[f"tp{c}"] / (f[f"tp{c}"] + f[f"fp{c}"] + f[f"fn{c}"]).replace(0, np.nan)
                           for c in (0, 1)]
                    f[col] = pd.concat(iou, axis=1).mean(axis=1)
                frames.append(f)
        if not frames:
            return None
        if col == "bf":    # images with no forest edge carry no boundary information
            frames = [f[(f.bf_pn + f.bf_rn) > 0] for f in frames]
        return pd.concat([f[col] for f in frames], axis=1).mean(axis=1)

    b, p = mean_over_seeds(BASE), mean_over_seeds(PROP)
    if b is None or p is None:
        return None
    ds = (p - b).dropna()
    d = ds.to_numpy()
    if len(d) < 6:
        return None
    rng = np.random.default_rng(0)
    boot = rng.choice(d, (10000, len(d))).mean(1)
    pval = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    out = {"n": int(len(d)), "mean_diff": float(d.mean()), "ci_lo": float(np.percentile(boot, 2.5)),
           "ci_hi": float(np.percentile(boot, 97.5)), "p": pval,
           "frac_pos": float((d > 0).mean()), "frac_neg": float((d < 0).mean())}
    return out | (block_stats(ds, blocks) if blocks else {})


def tile_blocks(data_dir):
    """stem -> 5x5-tile spatial block (split_assignment.csv)."""
    with open(os.path.join(data_dir, "split_assignment.csv"), newline="") as f:
        return {r["stem"]: r["block"] for r in csv.DictReader(f)}


def block_stats(d, blocks):
    """Paired differences d (indexed by tile) resampled and tested by spatial block: 95% cluster
    bootstrap CI of the mean over tiles, and a Wilcoxon test on the block means."""
    from scipy.stats import wilcoxon
    g = d.groupby([blocks[s] for s in d.index]).agg(["sum", "count"])
    ix = np.random.default_rng(0).integers(0, len(g), (10000, len(g)))
    boot = g["sum"].to_numpy()[ix].sum(1) / g["count"].to_numpy()[ix].sum(1)
    m = (g["sum"] / g["count"]).to_numpy()
    return {"blocks": len(g), "block_ci_lo": float(np.percentile(boot, 2.5)),
            "block_ci_hi": float(np.percentile(boot, 97.5)),
            "block_p": float(wilcoxon(m).pvalue) if len(g) >= 6 and np.any(m != 0) else None}


def pooled_miou(df):
    """Pooled two-class IoU mean from per-tile confusion counts."""
    i0 = df.tp0.sum() / max(df.tp0.sum() + df.fp0.sum() + df.fn0.sum(), 1)
    i1 = df.tp1.sum() / max(df.tp1.sum() + df.fp1.sum() + df.fn1.sum(), 1)
    return float((i0 + i1) / 2)


def influence(runs, split):
    """Pooled mIoU difference P-B (mean over runs) and the same difference without the single
    tile whose removal changes it most, with how every run labelled that tile."""
    import pandas as pd
    frames = {}
    for v in (BASE, PROP):
        frames[v] = [pd.read_csv(p).set_index("stem") for s in runs.get(v, {}).values()
                     if os.path.exists(p := os.path.join(s["_ev"], f"per_image_{split}.csv"))]
    if not frames[BASE] or not frames[PROP]:
        return None
    stems = list(frames[BASE][0].index)

    def m(v, drop=None):
        return float(np.mean([pooled_miou(f.drop(drop) if drop else f) for f in frames[v]]))

    def delta(drop=None):
        return m(PROP, drop) - m(BASE, drop)

    d_all = delta()
    drops = {t: delta(t) for t in stems}
    tile = max(drops, key=lambda k: abs(drops[k] - d_all))
    truef = float(frames[BASE][0].loc[tile, "forest_true_pct"])
    pred = {v: [float(f.loc[tile, "forest_pred_pct"]) for f in frames[v]] for v in (BASE, PROP)}
    return {"n_tiles": len(stems), "delta": d_all, "delta_drop1": drops[tile], "tile": tile,
            "miou_drop1": {v: m(v, tile) for v in (BASE, PROP)},
            "true_forest_pct": truef, "pred_forest_pct": pred,
            # runs whose majority label on that tile is wrong
            "wrong": {v: sum((p > 50) != (truef > 50) for p in pred[v]) for v in (BASE, PROP)},
            "runs": {v: len(pred[v]) for v in (BASE, PROP)}}


# ---------------------------------------------------------------------- tables
def table_main(runs, gt="repaired single-label masks"):
    cols = SEM + INST[:1]
    head = " & ".join(lab for _, lab, _, _ in cols)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{YOLO11s-seg vs.\ " + MODEL + r" on the "
             r"spatially held-out test tiles and on an unseen Sentinel-2 scene (T21LUH). Mean$\pm$std over "
             r"training seeds; bold marks the better mean. All metrics are scored on the " + gt + r". "
             r"BF: boundary F1 at 2\,px; SPR$_{\mathrm{NF}}$: share of non-forest patches $<$32$\times$32\,px "
             r"recovered; Cover err.: mean absolute error of the per-tile forest share (percentage points, "
             r"lower is better); mAP$_{50}^{m}$: instance mask mAP at IoU 0.5.}",
             r"\label{tab:main}", r"\setlength{\tabcolsep}{2pt}\footnotesize",
             r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Model & " + head + r" \\"]
    for split, title in (("test", "Spatial test split"), ("test_geo", "Held-out scene")):
        lines += [r"\midrule", r"\multicolumn{%d}{l}{\emph{%s}} \\" % (len(cols) + 1, title)]
        for v, name in ((BASE, "YOLO11s-seg"), (PROP, MODEL)):
            cells = []
            for key, _, hib, sc in cols:
                a, other = agg(runs, v, split, key, sc), agg(runs, PROP if v == BASE else BASE, split, key, sc)
                best = a is not None and other is not None and ((a[0] > other[0]) == hib) and a[0] != other[0]
                cells.append(fmt(a, 2 if key == "ForestCoverMAE_pp" else 1, best))
            lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_ablation(runs):
    cols = [("test", c) for c in (SEM[0], SEM[2], SEM[3], INST[0])] + [("test_geo", c) for c in (SEM[0], SEM[2])]
    n_test = sum(sp == "test" for sp, _ in cols)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Cumulative ablation (seed 0) on the spatial test split and the held-out scene. "
             r"Each row adds the named components to the row above. Cost: GFLOPs per input tile and parameters "
             r"in millions. Single runs: compare differences with the seed ranges in the text.}",
             r"\label{tab:ablation}", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(cols) + 2) + "}", r"\toprule",
             r" & \multicolumn{%d}{c}{Spatial test split} & \multicolumn{%d}{c}{Held-out scene} & & \\"
             % (n_test, len(cols) - n_test),
             r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (n_test + 1, n_test + 2, len(cols) + 1),
             "Variant & " + " & ".join(c[1] for _, c in cols) + r" & GFLOPs & Params \\", r"\midrule"]
    have = {v for v, _ in ABLATION if runs.get(v, {}).get(0)}
    for v, name in ABLATION:
        s = runs.get(v, {}).get(0)
        if s is None and v != "baseline":     # an unfinished variant is left out, not shown as dashes
            continue
        if v == "full" and "p2_cbam_brm" not in have:   # then the last row adds BRM as well
            name = "+ BRM, FT loss, scale assign. (proposed)"
        cells = []
        for split, (key, _, _, sc) in cols:
            val = metric(s, split, key) if s else None
            cells.append("--" if val is None else f"{val * sc:.{2 if key == 'ForestCoverMAE_pp' else 1}f}")
        # latency is not reported: the GPU was shared with other jobs, so timings were not comparable
        e = (s or {}).get("efficiency", {})
        p = (s or {}).get("modules", {}).get("params_M")
        cells += [f"{e['GFLOPs']:.1f}" if e else "--", f"{p:.2f}" if p else "--"]
        if v == "full_noscale":
            lines.append(r"\midrule")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def load_reported(path):
    """The preliminary comparison's numbers (one run each, hole-filled labels, its own metric code)."""
    rep = {}
    for r in csv.DictReader(open(path)):
        v = BASE if "baseline" in r["Model"].lower() else PROP
        rep[(v, r["Split"])] = {"mIoU": float(r["mIoU"]), "MaskmAP50": float(r["Mask mAP50"])}
    return rep


# (group, split, labels and models, test set); a group of None is the main --runs
PROTOCOL_ROWS = [
    ("reported", "val", "preliminary run, hole-filled labels", "validation"),
    ("reported", "test", "preliminary run, hole-filled labels", "test"),
    ("prelim", "val", "preliminary checkpoints, trained on hole-filled labels", "validation"),
    ("prelim", "test", "preliminary checkpoints, trained on hole-filled labels", "test"),
    ("official", "val", "retrained on repaired labels", "validation"),
    ("official", "test", "retrained on repaired labels", "test"),
    (None, "test", "trained on repaired labels, 768\\,px", "spatial test"),
    (None, "test_geo", "trained on repaired labels, 768\\,px", "unseen scene"),
    ("p640", "test", "trained on repaired labels, 640\\,px", "spatial test"),
    ("p640", "test_geo", "trained on repaired labels, 640\\,px", "unseen scene"),
]


def table_protocol(groups, reported, caption=None, label="tab:protocol", gt="repaired labels"):
    """One row per (protocol, test set): baseline / proposed means and the paired mIoU difference."""
    def pair(a, b, digits=1):
        if a is None or b is None:
            return "--"
        fa, fb = f"{a:.{digits}f}", f"{b:.{digits}f}"
        if a != b:
            fa, fb = (fa, f"\\textbf{{{fb}}}") if b > a else (f"\\textbf{{{fa}}}", fb)
        return f"{fa} / {fb}"

    lines = [r"\begin{table}[t]", r"\centering",
             caption or
             r"\caption{The same comparison under every evaluation protocol: YOLO11s-seg (B) and " + MODEL +
             r" (P), mean over runs, bold marks the better. The first two rows are the numbers of the "
             r"preliminary single-run comparison, computed on the hole-filled labels with its own metric code; "
             r"all other rows are scored on the " + gt + r" with the metrics of Sec.~\ref{sec:metrics}. "
             r"$\Delta_{\mathrm{tile}}$: mean per-tile mIoU difference P$-$B with 95\% bootstrap CI (tiles in "
             r"one scene are spatially correlated, so these intervals are optimistic). $\Delta_{\mathrm{pool}}$: "
             r"difference of the pooled mIoU, and in brackets the same difference after removing the single "
             r"tile whose removal changes it most.}",
             r"\label{%s}" % label, r"\setlength{\tabcolsep}{2.5pt}\scriptsize",
             r"\begin{tabular}{lccccc}", r"\toprule",
             r"Test set (tiles) & mIoU B / P & $\Delta_{\mathrm{tile}}$ [95\% CI] & "
             r"$\Delta_{\mathrm{pool}}$ (w/o 1 tile) & BF B / P & mAP$_{50}^{m}$ B / P \\"]
    last = None
    sgn = lambda x: f"{x:+.1f}".replace("-", "$-$")
    for grp, split, labels, testset in PROTOCOL_ROWS:
        where = "original split" if grp in ("reported", "prelim", "official") else "blocked split and unseen scene"
        if grp == "reported":
            if not reported or (BASE, split) not in reported:
                continue
            b, p = reported[(BASE, split)], reported[(PROP, split)]
            tiles = {"val": 100, "test": 20}[split]
            if labels != last:
                last = labels
                lines += [r"\midrule", r"\multicolumn{6}{l}{\emph{%s; %s (1 run per model)}} \\" % (
                    labels[0].upper() + labels[1:], where)]
            lines.append(f"{testset} ({tiles}) & {pair(100 * b['mIoU'], 100 * p['mIoU'])} & -- & "
                         f"{sgn(100 * (p['mIoU'] - b['mIoU']))} (--) & -- & "
                         f"{pair(100 * b['MaskmAP50'], 100 * p['MaskmAP50'])} \\\\")
            continue
        runs = groups.get(grp)
        if not runs or not runs.get(BASE) or not runs.get(PROP):
            continue
        ab = agg(runs, BASE, split, "mIoU", 100)
        ap_ = agg(runs, PROP, split, "mIoU", 100)
        if ab is None or ap_ is None:
            continue
        bf = (agg(runs, BASE, split, "BoundaryF1", 100), agg(runs, PROP, split, "BoundaryF1", 100))
        mp = (agg(runs, BASE, split, "MaskmAP50", 100), agg(runs, PROP, split, "MaskmAP50", 100))
        r = paired(runs, split, "miou")
        delta = "--" if r is None else \
            f"{100 * r['mean_diff']:+.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]".replace("-", "$-$")
        inf = influence(runs, split)
        pool = "--" if inf is None else f"{sgn(100 * inf['delta'])} ({sgn(100 * inf['delta_drop1'])})"
        tiles = metric(next(iter(runs[BASE].values())), split, "n_images")
        nb, np_ = len(runs[BASE]), len(runs[PROP])
        nruns = nb if nb == np_ else f"{nb}/{np_}"     # baseline/proposed when they differ
        if labels != last:
            last = labels
            lines += [r"\midrule", r"\multicolumn{6}{l}{\emph{%s; %s (%s run%s per model)}} \\" % (
                labels[0].upper() + labels[1:], where, nruns, "" if nruns == 1 else "s")]
        lines.append(f"{testset} ({tiles}) & {pair(ab[0], ap_[0])} & {delta} & {pool} & "
                     f"{pair(bf[0] and bf[0][0], bf[1] and bf[1][0])} & {pair(mp[0] and mp[0][0], mp[1] and mp[1][0])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _device(runs):
    for seeds in runs.values():
        for s in seeds.values():
            if "efficiency" in s:
                return s["efficiency"]["device"].replace("NVIDIA ", "")
    return "GPU"


# --------------------------------------------------------------------- macros
def macros(runs, data_dir):
    out = {}
    ds = json.load(open(os.path.join(data_dir, "dataset_summary.json")))
    sp = ds["spatial_split"]
    out.update({
        "data/tiles": ds["n_tiles"], "data/train": sp.get("train"), "data/val": sp.get("val"),
        "data/test": sp.get("test"), "data/geo": sp.get("test_geo"), "data/buffer": sp.get("unused_buffer"),
        "data/double": f"{ds['double_labelled_pixels_before_pct']:.1f}",
        "data/gap": f"{ds['unlabelled_gap_pixels_pct']:.2f}",
        "data/forestshare": f"{ds['forest_share_pct']:.1f}",
        "data/reexportF": f"{ds['reexport_iou_forest']:.3f}",
        "data/reexportNF": f"{ds['reexport_iou_nonforest']:.3f}",
        "data/polysbefore": f"{ds['polygons_before']:,}".replace(",", "{,}"),
        "data/polysafter": f"{ds['polygons_after']:,}".replace(",", "{,}"),
        "data/block": ds["params"]["block"],
        "data/fracpct": f"{100 * ds['params']['frac_test']:.0f}",
        "data/origtrain": ds["official_split"].get("train"),
        "data/origval": ds["official_split"].get("val"),
        "data/origtest": ds["official_split"].get("test"),
        "data/instpertile": f"{ds['polygons_before'] / ds['n_tiles']:.0f}",
    })
    audit_path = os.path.join(data_dir, "label_audit.json")
    if os.path.exists(audit_path):
        au = json.load(open(audit_path))
        out.update({
            "audit/nestedpct": f"{au['nested_pct']:.1f}",
            "audit/nestedother": f"{au['nested_in_other_class']:,}".replace(",", "{,}"),
            "audit/nestedsame": au["nested_in_same_class"],
            "audit/origtest": au["orig_test_tiles"],
            "audit/orignb": au["orig_test_with_train_neighbour"],
            "audit/origdup": au["orig_locations_in_multiple_splits"],
        })
    short = {"mIoU": "miou", "F1_Non-forest": "fnf", "BoundaryF1": "bf",
             "SmallPatchRecall_Non-forest": "spr", "ForestCoverMAE_pp": "mae",
             "MaskmAP50": "map", "MaskmAP50_95": "mapf", "Recall_Non-forest": "recnf",
             "Precision_Non-forest": "precnf", "Coverage": "cov",
             "SmallPatchRecall20_Non-forest": "sprb"}
    for v, vs in ((BASE, "base"), (PROP, "prop")):
        for split in SPLITS:
            for key, k in short.items():
                a = agg(runs, v, split, key, 1 if key == "ForestCoverMAE_pp" else 100)
                if a:
                    out[f"{split}/{vs}/{k}"] = f"{a[0]:.{2 if key == 'ForestCoverMAE_pp' else 1}f}"
                    if a[1] is not None:
                        out[f"{split}/{vs}/{k}sd"] = f"{a[1]:.{2 if key == 'ForestCoverMAE_pp' else 1}f}"
                    if k in ("miou", "bf"):
                        seeds = [100 * metric(s, split, key) for s in runs.get(v, {}).values()]
                        out[f"{split}/{vs}/{k}min"] = f"{min(seeds):.1f}"
                        out[f"{split}/{vs}/{k}max"] = f"{max(seeds):.1f}"
        out[f"seeds/{vs}"] = len(runs.get(v, {})) or None
        s0 = runs.get(v, {}).get(0)
        if s0 and "efficiency" in s0:
            e = s0["efficiency"]
            out[f"eff/{vs}/gflops"] = f"{e['GFLOPs']:.1f}"
            out[f"eff/{vs}/ms"] = f"{e['latency_ms']:.1f}"
            out[f"eff/{vs}/fps"] = f"{e['FPS']:.0f}"
            out[f"eff/{vs}/params"] = f"{s0['modules']['params_M']:.2f}"
        for k in ("miou", "bf", "spr", "map"):     # drop from spatial test split to held-out scene
            if f"test/{vs}/{k}" in out and f"test_geo/{vs}/{k}" in out:
                out[f"gap/{vs}/{k}"] = f"{float(out[f'test/{vs}/{k}']) - float(out[f'test_geo/{vs}/{k}']):.1f}"
    for v, _ in ABLATION:                           # seed-0 values quoted in the ablation text
        s = runs.get(v, {}).get(0)
        if not s:
            continue
        for split in ("test", "test_geo"):
            for key, k in (("mIoU", "miou"), ("BoundaryF1", "bf"), ("SmallPatchRecall_Non-forest", "spr"),
                           ("MaskmAP50", "map")):
                val = metric(s, split, key)
                if val is not None:
                    out[f"abl/{v}/{split}/{k}"] = f"{100 * val:.1f}"
        if "efficiency" in s:
            out[f"abl/{v}/gflops"] = f"{s['efficiency']['GFLOPs']:.1f}"
    if "eff/base/gflops" in out and "eff/prop/gflops" in out:
        out["eff/flopratio"] = f"{float(out['eff/prop/gflops']) / float(out['eff/base/gflops']):.2f}"
        out["eff/msratio"] = f"{float(out['eff/prop/ms']) / float(out['eff/base/ms']):.2f}"
    tests = {}
    blocks = tile_blocks(data_dir)
    for split in ("val", "test", "test_geo"):
        for col, k, sc, hib in (("miou", "miou", 100, True), ("bf", "bf", 100, True),
                                ("miou_present", "mioup", 100, True),
                                ("forest_abs_err_pp", "mae", 1, False)):
            r = paired(runs, split, col, blocks)
            if r:
                tests[f"{split}/{k}"] = r
                # text mode: a true minus sign, not a hyphen
                sgn = lambda x: f"${'-' if x < 0 else '+'}${abs(x):.2f}"
                out[f"stat/{split}/{k}/diff"] = sgn(r["mean_diff"] * sc)
                out[f"stat/{split}/{k}/ci"] = f"[{sgn(r['ci_lo'] * sc)}, {sgn(r['ci_hi'] * sc)}]"
                # used in math mode as $\res{stat/.../p}$
                out[f"stat/{split}/{k}/p"] = "p<0.001" if r["p"] < 0.001 else f"p={r['p']:.2g}"
                out[f"stat/{split}/{k}/n"] = r["n"]
                out[f"stat/{split}/{k}/blockci"] = f"[{sgn(r['block_ci_lo'] * sc)}, {sgn(r['block_ci_hi'] * sc)}]"
                out[f"stat/{split}/{k}/blocks"] = r["blocks"]
                if r["block_p"] is not None:
                    out[f"stat/{split}/{k}/blockp"] = "p<0.001" if r["block_p"] < 0.001 else f"p={r['block_p']:.2g}"
                # share of tiles on which the proposed model is strictly better, in %
                out[f"stat/{split}/{k}/better"] = f"{100 * r['frac_pos' if hib else 'frac_neg']:.0f}"
        inf = influence(runs, split)        # sensitivity of the pooled comparison to one tile
        if inf:
            tests[f"influence/{split}"] = inf
            sg = lambda x: f"${'-' if x < 0 else '+'}${abs(x):.1f}"
            out[f"infl/{split}/delta"] = sg(100 * inf["delta"])
            out[f"infl/{split}/drop1"] = sg(100 * inf["delta_drop1"])
            out[f"infl/{split}/truef"] = f"{inf['true_forest_pct']:.0f}"
            for v, vs in ((BASE, "base"), (PROP, "prop")):
                out[f"infl/{split}/{vs}/miou"] = f"{100 * inf['miou_drop1'][v]:.1f}"
                out[f"infl/{split}/{vs}/wrong"] = inf["wrong"][v]
                out[f"infl/{split}/{vs}/runs"] = inf["runs"][v]
                out[f"infl/{split}/{vs}/predf"] = f"{np.mean(inf['pred_forest_pct'][v]):.0f}"
    return {k: v for k, v in out.items() if v is not None}, tests


def original_macros(gt_dir):
    """How the repaired masks compare with the dataset's original rasters (prepare_original.py)."""
    p = os.path.join(gt_dir, "original_summary.json")
    if not os.path.exists(p):
        return {}
    s = json.load(open(p))
    num = lambda x: f"{x:,}".replace(",", "{,}")
    o, r, k = (np.array(s[f"small_{w}"]) for w in ("original", "repaired", "original_kept"))
    return {
        "orig/agree": f"{s['agree_pct']:.1f}", "orig/agreemin": f"{s['agree_tile_min_pct']:.1f}",
        "orig/iouF": f"{s['iou_forest']:.3f}", "orig/iouNF": f"{s['iou_nonforest']:.3f}",
        "orig/edgefar": f"{s['edge_gt2px_pct']:.0f}", "orig/forestshare": f"{s['forest_share_pct']:.1f}",
        "orig/smallNF": num(int(o[1].sum())), "orig/smallNFrep": num(int(r[1].sum())),
        "orig/smallNFtinypct": f"{100 * o[1, 0] / o[1].sum():.0f}",
        "orig/tinyNFkept": f"{100 * k[1, 0] / o[1, 0]:.0f}", "orig/bigNFkept": f"{100 * k[1, 1] / o[1, 1]:.0f}",
        "orig/tinyFkept": f"{100 * k[0, 0] / o[0, 0]:.0f}", "orig/bigFkept": f"{100 * k[0, 1] / o[0, 1]:.0f}",
        "orig/regions": num(s["regions_original"]), "orig/polygons": num(s["polygons_written"]),
        "orig/droppedpct": f"{100 * (1 - s['polygons_written'] / s['regions_original']):.0f}",
        "orig/allfrep": s["single_class_repaired"]["allf"],
    }


def map_check_macros(path):
    """Mask mAP50 with other code (work/audit/check_map.py): every region, tile resolution, COCO matching."""
    res = json.load(open(path))
    rows, grid = defaultdict(list), defaultdict(list)
    for key, splits in res.items():
        g, run = key.split("/")
        variant, seed = run.rsplit("_s", 1)
        for sp, s in splits.items():
            rows[g, sp, variant].append(s["B"]["map50"])
            grid[g].append(100 * s["empty_on_grid"] / sum(s["A"]["n"]))
            if seed == "0" and g == "spatial768":
                rows[g, sp, variant + "_seed0"].append(s["B"]["map50"])
    out = {}
    for (g, sp, v), x in rows.items():
        out[f"mapc/{g}/{sp}/{v}"] = f"{np.mean(x):.1f}"
    for name, gs in (("768", ("official768", "spatial768", "prelim")), ("640", ("spatial640",))):
        x = [v for g in gs for v in grid[g]]
        out[f"mapc/gridmin{name}"], out[f"mapc/gridmax{name}"] = f"{min(x):.0f}", f"{max(x):.0f}"
    return out


def write_macros(vals, path):
    with open(path, "w") as f:
        f.write("% generated by make_paper_assets.py -- do not edit by hand\n")
        for k, v in sorted(vals.items()):
            f.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}\n")


# --------------------------------------------------------------------- figures
COLORS = {0: (34, 120, 50), 1: (214, 184, 120), 255: (150, 150, 150), 254: (0, 0, 0)}


def colorize(lab):
    out = np.zeros((*lab.shape, 3), np.uint8)
    for k, c in COLORS.items():
        out[lab == k] = c
    return out


def fig_split(data_dir, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    rows = list(csv.DictReader(open(os.path.join(data_dir, "split_assignment.csv"))))
    tiles = sorted({r["tile"] for r in rows})
    col = {"train": "#4C72B0", "val": "#DD8452", "test": "#C44E52", "unused_buffer": "#D0D0D0",
           "test_geo": "#8172B3"}
    fig, axes = plt.subplots(1, len(tiles), figsize=(7.0, 1.95))
    for ax, t in zip(axes, tiles):
        g = np.ones((22, 22, 3))
        for r in rows:
            if r["tile"] == t:
                g[int(r["row"]), int(r["col"])] = matplotlib.colors.to_rgb(col[r["split"]])
        ax.imshow(g, interpolation="nearest")
        ax.set_title(t, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Patch(color=c, label=l) for l, c in
                        (("train", col["train"]), ("val", col["val"]), ("test", col["test"]),
                         ("buffer (unused)", col["unused_buffer"]), ("held-out scene", col["test_geo"]))],
               loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_qualitative(runs, data_dir, path):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from evaluate import imread
    b, p = runs.get(BASE, {}).get(0), runs.get(PROP, {}).get(0)
    if not (b and p):
        return False
    picks = []
    for split, qs in (("test", (0.25, 0.75)), ("test_geo", (0.5,))):
        f = os.path.join(b["_ev"], f"per_image_{split}.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f).sort_values("miou").reset_index(drop=True)
        for q in qs:
            picks.append((split, df.loc[int(round(q * (len(df) - 1))), "stem"], q))
    if not picks:
        return False
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.0, 1.85 * len(picks)))
    axes = np.atleast_2d(axes)
    titles = ("Input (RGB)", "Ground truth", "YOLO11s-seg", MODEL)
    for i, (split, stem, q) in enumerate(picks):
        img = cv2.cvtColor(imread(os.path.join(data_dir, "spatial", split, "images", stem + ".png")),
                           cv2.COLOR_BGR2RGB)
        gt = imread(os.path.join(data_dir, "spatial", split, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        pb = imread(os.path.join(b["_ev"], f"pred_{split}", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        pp = imread(os.path.join(p["_ev"], f"pred_{split}", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        for j, im in enumerate((img, colorize(gt), colorize(pb), colorize(pp))):
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=8)
        tag = "held-out scene" if split == "test_geo" else "test"
        axes[i, 0].set_ylabel(f"{tag}, q={q:.2f}", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return True


def fig_decisive(groups, data_dir, path):
    """The original-split test tile whose removal changes the comparison most (chosen by
    influence(), not by hand) and its adjacent validation tiles, with each seed-0 prediction."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evaluate import imread
    cols = [(g, v, lab) for g, lab in (("prelim", "preliminary"), ("official", "retrained"))
            for v, lab in ((BASE, f"YOLO11s-seg\n({lab})"), (PROP, f"{MODEL}\n({lab})"))]
    if not all(groups.get(g, {}).get(v, {}).get(0) for g, v, _ in cols):
        return None
    inf = influence(groups["official"], "test")
    if inf is None:
        return None
    tile = inf["tile"]
    prefix, r, c = tile.rsplit("_", 2)
    picks = [("test", tile)]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            stem = f"{prefix}_{int(r) + dr:02d}_{int(c) + dc:02d}"
            if (dr or dc) and os.path.exists(os.path.join(data_dir, "official", "val", "images", stem + ".png")):
                picks.append(("val", stem))
    fig, axes = plt.subplots(len(picks), 2 + len(cols), figsize=(7.0, 1.45 * len(picks) + 0.35))
    axes = np.atleast_2d(axes)
    for i, (split, stem) in enumerate(picks):
        img = cv2.cvtColor(imread(os.path.join(data_dir, "official", split, "images", stem + ".png")),
                           cv2.COLOR_BGR2RGB)
        gt = imread(os.path.join(data_dir, "official", split, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        panels = [(img, "Input (RGB)"), (colorize(gt), "Ground truth")]
        for g, v, lab in cols:
            pred = imread(os.path.join(groups[g][v][0]["_ev"], f"pred_{split}", stem + ".png"),
                          cv2.IMREAD_GRAYSCALE)
            panels.append((colorize(pred), lab))
        for j, (im, title) in enumerate(panels):
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(title, fontsize=6.5)
        axes[i, 0].set_ylabel(f"{split} tile", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return [s for _, s in picks]


def single_class_counts(data_dir):
    """Tiles of the original split whose label is entirely one class."""
    import cv2
    from evaluate import imread
    n = {"allnf": 0, "allf": 0}
    for f in glob.glob(os.path.join(data_dir, "official", "*", "masks", "*.png")):
        m = imread(f, cv2.IMREAD_GRAYSCALE)
        v = m[m != 255]
        if v.size and (v == 1).all():
            n["allnf"] += 1
        elif v.size and (v == 0).all():
            n["allf"] += 1
    return {f"data/{k}": c for k, c in n.items()}


def decisive_counts(groups, stems):
    """How many runs of each model label each decisive tile mostly forest (> 50 % of pixels)."""
    import pandas as pd
    out = {}
    for g in ("prelim", "official"):
        for v, vs in ((BASE, "base"), (PROP, "prop")):
            seeds = groups.get(g, {}).get(v, {})
            out[f"{g}:cloud/{vs}/runs"] = len(seeds)
            for split, stem in zip(("test", "val"), (stems[0], stems[1] if len(stems) > 1 else None)):
                if stem is None:
                    continue
                k = 0
                for s in seeds.values():
                    df = pd.read_csv(os.path.join(s["_ev"], f"per_image_{split}.csv")).set_index("stem")
                    k += int(df.loc[stem, "forest_pred_pct"] > 50)
                out[f"{g}:cloud/{split}/{vs}/forest"] = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--group", nargs=2, action="append", default=[], metavar=("NAME", "DIR"),
                    help="another protocol's runs; its macros are prefixed NAME:")
    ap.add_argument("--reported", default=None,
                    help="evaluation_metrics.csv of the preliminary single-run comparison")
    ap.add_argument("--eval-dir", default="eval", help="results folder inside each run")
    ap.add_argument("--gt-dir", default=None, help="data folder with the ground truth shown and counted "
                    "(default: --data-dir)")
    ap.add_argument("--map-check", default=None, help="work/audit/map_check.json, macros mapc/")
    ap.add_argument("--compare-eval", default=None, help="second results folder, macros prefixed rep:")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gt_dir = a.gt_dir or a.data_dir
    gt_main, gt_prot = (("dataset's original raster masks", "original raster masks") if a.gt_dir else
                        ("repaired single-label masks", "repaired labels"))

    runs = load_runs(a.runs, a.eval_dir)
    vals, tests = macros(runs, a.data_dir)
    groups = {name: load_runs(d, a.eval_dir) for name, d in a.group}
    for name, g in groups.items():
        gv, gt = macros(g, a.data_dir)
        vals.update({f"{name}:{k}": v for k, v in gv.items() if not k.startswith(("data/", "audit/"))})
        tests.update({f"{name}:{k}": v for k, v in gt.items()})
    rep = {}
    if a.compare_eval:
        rep = {None: load_runs(a.runs, a.compare_eval)} | {n: load_runs(d, a.compare_eval) for n, d in a.group}
        for name, g in rep.items():
            rv, rt = macros(g, a.data_dir)
            pre = "rep:" if name is None else f"rep:{name}:"
            vals.update({pre + k: v for k, v in rv.items() if not k.startswith(("data/", "audit/", "eff/"))})
            tests.update({pre + k: v for k, v in rt.items()})
    vals.update(original_macros(gt_dir))
    if a.map_check:
        vals.update(map_check_macros(a.map_check))
    reported = load_reported(a.reported) if a.reported else {}
    for (v, split), m in reported.items():
        vs = "base" if v == BASE else "prop"
        vals[f"reported:{split}/{vs}/miou"] = f"{100 * m['mIoU']:.1f}"
        vals[f"reported:{split}/{vs}/map"] = f"{100 * m['MaskmAP50']:.1f}"
    write_macros(vals, os.path.join(a.out, "results.tex"))
    open(os.path.join(a.out, "tab_main.tex"), "w").write(table_main(runs, gt_main))
    open(os.path.join(a.out, "tab_ablation.tex"), "w").write(table_ablation(runs))
    if groups or reported:
        open(os.path.join(a.out, "tab_protocol.tex"), "w").write(
            table_protocol({None: runs, **groups}, reported, gt=gt_prot))
    if rep:
        open(os.path.join(a.out, "tab_repaired.tex"), "w").write(table_protocol(
            rep, {}, r"\caption{The same checkpoints as in Table~\ref{tab:protocol} scored on the repaired labels "
            r"instead of the original masks. Columns and test sets as in Table~\ref{tab:protocol}.}", "tab:repaired"))
    fig_split(a.data_dir, os.path.join(a.out, "fig_split.pdf"))
    have_q = fig_qualitative(runs, gt_dir, os.path.join(a.out, "fig_qualitative.pdf"))
    if not have_q and os.path.exists(os.path.join(a.out, "fig_qualitative.pdf")):
        os.remove(os.path.join(a.out, "fig_qualitative.pdf"))
    decisive = fig_decisive(groups, gt_dir, os.path.join(a.out, "fig_decisive.pdf"))
    vals.update(single_class_counts(gt_dir))
    if decisive:
        vals.update(decisive_counts(groups, decisive))
    write_macros(vals, os.path.join(a.out, "results.tex"))
    summary = {"runs": {v: sorted(s) for v, s in runs.items()},
               "groups": {n: {v: sorted(s) for v, s in g.items()} for n, g in groups.items()},
               "decisive_tiles": decisive, "values": vals, "paired_tests": tests}
    json.dump(summary, open(os.path.join(a.out, "results_summary.json"), "w"), indent=2)
    print(json.dumps(summary["runs"]), json.dumps(summary["groups"]),
          f"| {len(vals)} values | qualitative figure: {have_q}")


if __name__ == "__main__":
    main()
