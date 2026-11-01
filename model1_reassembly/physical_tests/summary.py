"""One table from runs/physical/eval_*.json (printed as Markdown, saved as summary.json).

    uv run python model1_reassembly/physical_tests/summary.py
"""
import json

from common import OUT

SETS = ["s_cdip", "s_isri_ocr", "s_marques", "s_marques_gate0.2", "sr_dev_duplex_dev", "shred_sr_dev_damaged_dev",
        "sr_test_4mm", "sr_full_front", "sr_full_duplex", "shred_sr_test", "shred_sr_test_damaged"]


def cell(t, k):
    return f"{100 * t[k][1]:.1f} ({t[k][0]})" if k in t else "-"


def main():
    rows, out = [], {}
    hdr = ("| set | variant | single-page | top-1 all | top-1 text | top-1 sparse | top-1 blank | mixed | "
           "review 99.9% | ECE top5 | paired gain single (p) | paired gain top-1 (p) |")
    rows += [hdr, "|" + "---|" * 12]
    for s in SETS:
        p = OUT / f"eval_{s}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        out[s] = {}
        for v, x in r["variants"].items():
            t = x["top1_by_cut"]
            mx = x.get("mixed", {})
            pv, pt = x.get("paired_vs_edge"), x.get("paired_top1_vs_edge")
            fmt = lambda q: f"{q['gain']:+.2f} ({q['wilcoxon_p']:.2g})" if q and q["wilcoxon_p"] is not None else \
                (f"{q['gain']:+.2f} (n<6)" if q else "")
            rows.append(f"| {s} | {v} | {x['single']['mean']:.2f} | {cell(t, 'all')} | {cell(t, 'text')} | "
                        f"{cell(t, 'sparse')} | {cell(t, 'blank')} | "
                        f"{100 * mx['neighbor_accuracy']:.2f} | " if mx.get("neighbor_accuracy") is not None else
                        f"| {s} | {v} | {x['single']['mean']:.2f} | {cell(t, 'all')} | {cell(t, 'text')} | "
                        f"{cell(t, 'sparse')} | {cell(t, 'blank')} | - | ")
            rows[-1] += (f"{100 * mx['review_999']:.1f} | " if "review_999" in mx else "- | ") + \
                (f"{x['ece_top5']:.4f} | " if "ece_top5" in x else "- | ") + f"{fmt(pv)} | {fmt(pt)} |"
            out[s][v] = {k: x[k] for k in x if k not in ("per_page", "top1_per_page")}
    print("\n".join(rows))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    (OUT / "summary.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
