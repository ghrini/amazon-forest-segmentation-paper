"""Summarise audit/map_check.json: paper against separate code, and the leader under each definition."""
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "map_check.json")))
print(len(R), "runs")
PAIRS = {"mask50": ("map50", "A", "map50"), "mask": ("map", "A", "map"),
         "box50": ("box50", "box", "map50"), "box": ("box", "box", "map")}
for name, (a, k, b) in PAIRS.items():
    d = [(s[k][b] - s["stored"][a], key, sp) for key, o in R.items() for sp, s in o.items()]
    v = np.array([x[0] for x in d])
    print(f"{name:7s} n={len(v)} max |diff| {abs(v).max():.3f} mean {v.mean():+.3f}  within 0.3: {(abs(v) <= .3).sum()}"
          f"  worst {max(d, key=lambda x: abs(x[0]))}")
M = defaultdict(list)
for key, o in R.items():
    g, run = key.split("/")
    var = re.sub(r"_s\d+$", "", run)
    for sp, s in o.items():
        M[g, sp, var].append((s["stored"]["map50"], s["A"]["map50"], s["B"]["map50"], s["B20"]["map50"],
                              s["stored"]["map"], s["A"]["map"], s["B"]["map"], s["B20"]["map"]))
print("\nmean over seeds: mAP50 stored A B B20 | mAP50-95 stored A B B20")
for k, v in sorted(M.items()):
    m = np.mean(v, 0)
    print(f"{k[0]:12s} {k[1]:9s} {k[2]:14s} n={len(v)}  " + " ".join(f"{x:6.2f}" for x in m[:4]) + " | "
          + " ".join(f"{x:6.2f}" for x in m[4:]))
seen = set()
tot = np.zeros(3, int)
for key, o in R.items():
    for sp, s in o.items():
        k = (key.split("/")[0], sp)
        if k not in seen:
            seen.add(k)
            print(k, "polygons", sum(s["A"]["n"]), "empty on grid", s["empty_on_grid"],
                  f"{100 * s['empty_on_grid'] / sum(s['A']['n']):.1f}%", "all", sum(s["B"]["n"]), ">=20", sum(s["B20"]["n"]))
