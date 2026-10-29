import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"greedy": "#4C78A8", "tsp": "#E45756", "sinkhorn": "#54A24B"}
LS = {"geometric": "-", "uniform": "--", "binormal": ":"}

def needed(rows, key, target=0.95):
    """Smallest top-1 where the (top1-sorted) curve reaches target, linear interpolation."""
    rows = sorted(rows, key=lambda r: r["top1"])
    x = [r["top1"] for r in rows]; y = [r[key] for r in rows]
    for i in range(1, len(x)):
        if y[i] >= target > y[i - 1]:
            return x[i - 1] + (target - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return None if y[-1] < target else x[0]

single = json.load(open("runs/global_solve/synth_single.json"))
mixed = json.load(open("runs/global_solve/synth_study.json"))
hubs = json.load(open("runs/global_solve/synth_hubs.json"))
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
summary = []
for a, data, key, title in [(ax[0], single, "sp", "Single page (each page alone): mean accuracy\nvs within-page top-1"),
                            (ax[1], mixed, "nb", "Mixed pile (whole dataset): neighbour accuracy\nvs dataset-wide top-1")]:
    for ds, marker in [("s_isri_ocr", "o"), ("s_cdip", "s")]:
        for tail in ["geometric", "uniform"]:
            for m in COL:
                rs = [r for r in data if r["ds"] == ds and r["tail"] == tail and r["method"] == m]
                if not rs:
                    continue
                rs.sort(key=lambda r: r["top1"])
                a.plot([r["top1"] for r in rs], [r[key] for r in rs], LS[tail], marker=marker, ms=3,
                       color=COL[m], alpha=0.9 if ds == "s_cdip" else 0.45,
                       label=f"{m} {tail} {'D3' if ds == 's_cdip' else 'D2'}")
                summary.append(dict(panel=key, ds=ds, tail=tail, method=m, need95=needed(rs, key)))
    a.axhline(0.95, color="k", lw=0.8); a.plot([0, 1], [0, 1], color="0.7", lw=0.6)
    a.set_xlabel("compatibility top-1 accuracy"); a.set_ylabel("end-to-end accuracy"); a.set_title(title, fontsize=10)
    a.set_xlim(0.25, 1); a.set_ylim(0.2, 1); a.grid(alpha=0.3)
ax[0].legend(fontsize=6, ncol=2)
a = ax[2]
for (tail, hub) in [("binormal", 0.0), ("binormal", 1.0), ("geometric", 1.0)]:
    for m in COL:
        rs = sorted([r for r in hubs if r["tail"] == tail and r["hub"] == hub and r["method"] == m], key=lambda r: r["top1"])
        a.plot([r["top1"] for r in rs], [r["nb"] for r in rs], LS[tail] if hub == 0 else ("-." if tail == "binormal" else "-"),
               marker="o", ms=3, color=COL[m], label=f"{m} {tail} hub_sd={hub}")
        summary.append(dict(panel="hubs_nb", ds="s_isri_ocr", tail=f"{tail}/hub{hub}", method=m, need95=needed(rs, "nb")))
a.axhline(0.95, color="k", lw=0.8); a.plot([0, 1], [0, 1], color="0.7", lw=0.6)
a.set_title("D2-sized mixed: calibrated scores and per-strip bias (hubs)", fontsize=10)
a.set_xlabel("compatibility top-1 accuracy (bias lowers it)"); a.set_ylabel("neighbour accuracy"); a.grid(alpha=0.3)
a.legend(fontsize=6); a.set_xlim(0, 1); a.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("runs/global_solve/accuracy_vs_top1.png", dpi=130)
json.dump(summary, open("runs/global_solve/need95.json", "w"), indent=1)
for s in summary:
    print(s)
