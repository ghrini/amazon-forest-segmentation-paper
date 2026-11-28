"""Run a priority-ordered queue of training runs, one process per GPU.

Runs are started in plan order, so if the time budget runs out the most important
comparisons (baseline vs full, then the ablation, then extra seeds) exist first.
Finished runs are skipped, so the queue can be re-launched in a later session; pass
--prior to copy finished runs from an earlier session's output first.

Usage:
    python run_queue.py --data data/spatial.yaml --project runs --gpus 0,1 --budget-hours 11
    python run_queue.py --plan p768 --group spatial data/spatial.yaml runs_768_spatial \
        --group official data/official.yaml runs_768_official --gpus 0 --budget-hours 100 \
        --extra --imgsz 768 --epochs 250 --patience 60 --batch 4
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

PLANS = {
    # (variant, seed) or (group, variant, seed) in priority order; groups are defined
    # with --group, and two-element entries use --data/--project
    "default": [("baseline", 0), ("full", 0), ("p2", 0), ("p2_cbam", 0), ("p2_cbam_brm", 0),
                ("baseline", 1), ("full", 1), ("baseline", 2), ("full", 2), ("full_noscale", 0)],
    "smoke": [("baseline", 0), ("p2", 0), ("full", 0)],
    # 768 px, 250 epochs: seed-0 pairs on both splits first, then the other
    # seeds, then the ablation on the spatial split
    "p768": [("spatial", "baseline", 0), ("spatial", "full", 0),
             ("official", "baseline", 0), ("official", "full", 0),
             ("spatial", "baseline", 1), ("spatial", "full", 1),
             ("spatial", "baseline", 2), ("spatial", "full", 2),
             ("official", "baseline", 1), ("official", "full", 1),
             ("official", "baseline", 2), ("official", "full", 2),
             ("spatial", "p2", 0), ("spatial", "p2_cbam", 0), ("spatial", "p2_cbam_brm", 0),
             ("spatial", "full_noscale", 0)],
    # the last p768 run on its own, for a second queue while the main one is busy; the main queue
    # skips it once it has DONE (do not let both queues run it at the same time)
    "p768_tail": [("spatial", "full_noscale", 0)],
}

# Minutes per run relative to the baseline; used only to decide whether a run still fits.
COST = {"baseline": 1.0, "p2": 1.2, "p2_cbam": 1.25, "p2_cbam_brm": 1.25, "full": 1.3, "full_noscale": 1.3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="default", choices=sorted(PLANS))
    ap.add_argument("--data", default=None)
    ap.add_argument("--project", default=None)
    ap.add_argument("--group", nargs=3, action="append", default=[], metavar=("NAME", "DATA", "PROJECT"),
                    help="a named dataset/output pair used by three-element plan entries")
    ap.add_argument("--gpus", default="0",
                    help="comma-separated GPU ids, one per concurrent run ('0,0' = two runs on GPU 0), or 'cpu'")
    ap.add_argument("--budget-hours", type=float, default=11.0)
    ap.add_argument("--baseline-minutes", type=float, default=100.0,
                    help="expected wall time of one baseline run on one GPU")
    ap.add_argument("--prior", nargs="*", default=[], help="dirs holding finished runs to import")
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: ask the OS not to idle-sleep while the queue runs (released on exit)")
    ap.add_argument("--min-free-mb", type=int, default=0,
                    help="start a run only if the GPU has this much free memory (the GPU may be shared)")
    ap.add_argument("--retries", type=int, default=2, help="re-queue a failed run this many times")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="arguments passed through to train_one.py (put last)")
    a = ap.parse_args()
    if a.keep_awake and os.name == "nt":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: an idle sleep killed an earlier queue mid-run
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    groups = {n: (os.path.abspath(d), os.path.abspath(p)) for n, d, p in a.group}
    if a.data and a.project:
        groups["main"] = (os.path.abspath(a.data), os.path.abspath(a.project))
    jobs = [e if len(e) == 3 else ("main", *e) for e in PLANS[a.plan]]
    missing = {g for g, _, _ in jobs} - set(groups)
    if missing:
        ap.error(f"plan {a.plan} needs {sorted(missing)}: pass --data/--project or --group")

    for prior in a.prior:
        project = groups["main"][1]
        os.makedirs(project, exist_ok=True)
        for name in sorted(os.listdir(prior)):
            src, dst = os.path.join(prior, name), os.path.join(project, name)
            if os.path.exists(os.path.join(src, "DONE")) and not os.path.exists(dst):
                shutil.copytree(src, dst)
                print(f"[prior] imported {name}")

    todo = [(g, v, s) for g, v, s in jobs
            if not os.path.exists(os.path.join(groups[g][1], f"{v}_s{s}", "DONE"))]
    gpus = a.gpus.split(",")
    slots = [None] * len(gpus)
    deadline = time.time() + a.budget_hours * 3600
    failures, last_start = {}, 0.0
    print(f"[queue] {len(todo)} runs to do on {gpus}; budget {a.budget_hours} h", flush=True)

    while todo or any(slots):
        for i, (g, job) in enumerate(zip(gpus, slots)):
            if job is not None and job[0].poll() is not None:
                proc, name, log, project, entry = job
                log.close()
                ok = os.path.exists(os.path.join(project, name, "DONE"))
                print(f"[queue] {entry[0]}/{name} {'finished' if ok else f'FAILED (exit {proc.returncode})'}",
                      flush=True)
                if not ok and failures.get(entry, 0) < a.retries:
                    failures[entry] = failures.get(entry, 0) + 1
                    todo.insert(0, entry)
                    print(f"[queue] re-queued {entry[0]}/{name} (retry {failures[entry]})", flush=True)
                slots[i] = None
            # a new run takes a minute or two to reach its peak memory: never start two at once
            if slots[i] is None and todo and g != "cpu" and a.min_free_mb and \
                    (time.time() - last_start < 180 or free_mb(g) < a.min_free_mb):
                continue
            if slots[i] is None and todo:
                entry = grp, v, s = todo[0]
                need = a.baseline_minutes * COST[v] * 60
                if time.time() + need > deadline:
                    print(f"[queue] not starting {grp}/{v}_s{s}: does not fit the remaining budget")
                    todo.clear()
                    continue
                todo.pop(0)
                data, project = groups[grp]
                name = f"{v}_s{s}"
                os.makedirs(project, exist_ok=True)
                log = open(os.path.join(project, f"{name}.log"), "w")
                env = dict(os.environ)
                device = "cpu" if g == "cpu" else "0"
                if g != "cpu":
                    env["CUDA_VISIBLE_DEVICES"] = g
                cmd = [sys.executable, os.path.join(HERE, "train_one.py"), "--variant", v,
                       "--seed", str(s), "--data", data, "--project", project,
                       "--device", device, *a.extra]
                print(f"[queue] start {grp}/{name} on {g} ({time.strftime('%d %b %H:%M')})", flush=True)
                slots[i] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env),
                            name, log, project, entry)
                last_start = time.time()
        time.sleep(5)
    print("[queue] all done", flush=True)


def free_mb(gpu):
    """Free memory of one GPU in MiB, via nvidia-smi; 0 if it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return 0


if __name__ == "__main__":
    main()
