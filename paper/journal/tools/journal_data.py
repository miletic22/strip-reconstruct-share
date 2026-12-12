"""Tables, macros, figure data and image crops for the journal version of the Model 1 paper.

    DEV_REPO=/path/to/dev/repo uv run python paper/journal/tools/journal_data.py

Reads result files and source lists of this repository (SHARE below, the repository root found
from this file's location; numbers checked at commit f92dc56) and writes into paper/journal/generated/
and paper/journal/figs/. Two inputs are run files of the development repository that are not
shipped here: runs/robust/edgenet/r2_s0/bench_*.json and runs/calibrate_shredder.json. Set
DEV_REPO to the root of a checkout that has them. paper/figs/appendix_recon.json is not in git
either (see paper/full/README.md for how to make it). Nothing is typed in by
hand: every number printed here is read from the file named next to it. The tables of the
blind test reuse the share repo's paper/full/fresh_tables.py, so they cannot drift from the
baseline paper; only the layout changes (rows grouped by role, setting names in small caps).
"""
import csv
import hashlib
import importlib.util
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parents[1]  # paper/journal
SHARE = HERE.parents[1]  # repository root
RES = SHARE / "model1_reassembly/results"
if "DEV_REPO" not in os.environ:
    raise SystemExit("set DEV_REPO to the development repository root (it holds runs/); see the docstring")
DEV = Path(os.environ["DEV_REPO"])
GEN, FIGS = HERE / "generated", HERE / "figs"
GEN.mkdir(exist_ok=True), FIGS.mkdir(exist_ok=True)

spec = importlib.util.spec_from_file_location("fresh_tables", SHARE / "paper/full/fresh_tables.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)
S, R, pct, num = ft.S, ft.R, ft.pct, ft.num

def wilson(k_over_n, n, z=1.96):
    """95% Wilson interval of a proportion (for the error bars of the reliability figures)."""
    if n == 0:
        return 0.0, 1.0
    p = k_over_n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


macros = ["% journal-only macros (journal/tools/journal_data.py); source file named on each line"]


def m(name, value, src):
    macros.append(f"\\newcommand{{\\{name}}}{{{value}}} % source: {src}")


def setn(t: str) -> str:
    """Setting names from \\texttt{x} to \\setn{x} (small caps, defined in paper.tex)."""
    for s in ft.ORDER:
        t = t.replace(f"\\texttt{{{s}}}", f"\\setn{{{s}}}")
    return t


# ---- corpus counts -------------------------------------------------------------------------
rows = list(csv.DictReader(open(SHARE / "data/sr_gov_pdfs/sources.csv")))
train = [r for r in rows if r["split"] == "train"]
docs = Counter(r["file"].rsplit("_p", 1)[0] for r in train)
held = {d: n for d, n in docs.items() if int(hashlib.sha1(d.encode()).hexdigest(), 16) % 1000 / 1000 < 0.12}
src = "data/sr_gov_pdfs/sources.csv, held-out rule sha1(doc)%1000/1000<0.12 (src/strip/deep/train.py)"
m("jTrainDocs", len(docs), src)
m("jHeldDocs", len(held), src)
m("jHeldPages", sum(held.values()), src)
m("jEdgeTrainPages", len(train) - sum(held.values()), src)

fresh = json.load(open(SHARE / "data/sr_fresh_pdfs/sources.json"))
PUBS = [("www.parlament.gov.rs", "National Assembly"), ("www.ni.rs", "City of Ni\\v{s}"),
        ("www.kragujevac.rs", "City of Kragujevac"), ("www.aers.rs", "Energy Agency")]
pages, cyr, lat, dset = Counter(), Counter(), Counter(), defaultdict(set)
for r in fresh:
    d = urlparse(r["source_url"]).netloc
    pages[d] += 1
    dset[d].add(r["doc"])
    (cyr if r["script"] == "cyrillic" else lat)[d] += 1
assert len(fresh) == 895 and sum(len(v) for v in dset.values()) == ft.RES["all_settings"]["documents"]
body = [f"{name} & {len(dset[d])} & {pages[d]} & {cyr[d]} & {lat[d]} \\\\" for d, name in PUBS]
body += ["\\midrule", f"All & {sum(len(v) for v in dset.values())} & {len(fresh)} & {sum(cyr.values())} & {sum(lat.values())} \\\\"]
(GEN / "corpus_table.tex").write_text(
    "% source: data/sr_fresh_pdfs/sources.json (publisher from the source URL's host)\n"
    "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nPublisher & Documents & Pages & Cyrillic & Latin \\\\\n\\midrule\n"
    + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
m("jFreshCyr", sum(cyr.values()), "data/sr_fresh_pdfs/sources.json")
m("jFreshLat", sum(lat.values()), "data/sr_fresh_pdfs/sources.json")
m("jNaLatPages", lat["www.parlament.gov.rs"], "data/sr_fresh_pdfs/sources.json")
m("jNaPages", pages["www.parlament.gov.rs"], "data/sr_fresh_pdfs/sources.json")
m("jFreshPublishers", len(PUBS), "data/sr_fresh_pdfs/sources.json")

# ---- re-run gain and heap spread ------------------------------------------------------------
h2h = json.load(open(RES / "h2h_final.json"))
gain = h2h["s_isri_ocr"]["s0_vs_rerun"]["mean_b"] - h2h["s_isri_ocr"]["s0_vs_published"]["mean_b"]
m("jReRunGainTwo", f"{gain:.1f}", "model1_reassembly/results/h2h_final.json (D2 re-run mean minus published mean)")
spread_f = max(max(h["true_joins_recovered"] for h in S[s]["per_heap"].values())
               - min(h["true_joins_recovered"] for h in S[s]["per_heap"].values()) for s in S)
spread_p = max(max(h["join_precision"] for h in S[s]["per_heap"].values())
               - min(h["join_precision"] for h in S[s]["per_heap"].values()) for s in S)
m("jHeapSpreadFound", pct(spread_f, "en"), "model1_reassembly/results/fresh_docs_model1.json (max over settings of heap range, recall)")
m("jHeapSpreadPrec", pct(spread_p, "en"), "model1_reassembly/results/fresh_docs_model1.json (max over settings of heap range, precision)")
m("jNSettings", len(S), "model1_reassembly/results/fresh_docs_model1.json")
m("jNHeaps", sum(len(S[s]["heaps"]) for s in S), "model1_reassembly/results/fresh_docs_model1.json")
m("jRandProfiles", sum(s[0] in "nm" for s in S), "model1_reassembly/results/fresh_docs_model1.json")

# ---- reliability data -----------------------------------------------------------------------
rev = json.load(open(RES / "fresh_docs_review.json"))["overall"]
for key, tag in (("calibration_inked", "Ink"), ("calibration_blank_edge", "Blank")):
    bins = rev[key]["bins"]
    n = sum(b["n"] for b in bins)
    assert n == rev[key]["n"]
    m(f"jRel{tag}N", f"{n:,}".replace(",", "{,}"), "model1_reassembly/results/fresh_docs_review.json")
    m(f"jRel{tag}TopShare", pct(bins[-1]["n"] / n, "en"), "model1_reassembly/results/fresh_docs_review.json (top of 15 bins)")
    m(f"jRel{tag}TopPrec", pct(bins[-1]["precision"], "en"), "model1_reassembly/results/fresh_docs_review.json (top bin)")
    with open(GEN / f"rel_heap_{tag.lower()}.dat", "w") as f:
        f.write("p prec n lo hi\n")
        for b in bins:
            if b["n"] >= 50:        # the baseline figure's rule (heap_reliability_figure.py)
                lo, hi = wilson(b["precision"], b["n"])
                f.write(f"{b['mean_p']:.4f} {b['precision']:.4f} {b['n']} {b['precision'] - lo:.4f} {hi - b['precision']:.4f}\n")
    with open(GEN / f"rel_heap_{tag.lower()}_counts.dat", "w") as f:
        f.write("p n\n")
        for b in bins:              # every bin, at its mean stated probability
            f.write(f"{b['mean_p']:.4f} {b['n']}\n")
m("jRelHeapMinN", 50, "paper_tools/heap_reliability_figure.py (bins with at least 50 joins)")

post = json.load(open(RES / "posterior_r2.json"))
T = post["T_star"]
for key, tag in (("s_marques", "One"), ("s_isri_ocr", "Two")):
    d = post[key][f"mcmc_T{T}"]
    n = sum(b["n"] for b in d["bins"])
    top = max(d["bins"], key=lambda b: b["conf"])
    m(f"jSpN{tag}", n, "model1_reassembly/results/posterior_r2.json")
    m(f"jSpTopShare{tag}", pct(top["n"] / n, "en"), "model1_reassembly/results/posterior_r2.json (top bin)")
    m(f"jSpEce{tag}", pct(d["ece"], "en"), "model1_reassembly/results/posterior_r2.json")
    src_p = f"model1_reassembly/results/posterior_r2.json ({key}, mcmc_T{T})"
    wrong_all = round(sum(b["n"] * (1 - b["acc"]) for b in d["bins"]))
    wrong_top = round(top["n"] * (1 - top["acc"]))
    m(f"jSpTopConf{tag}", pct(top["conf"], "en"), src_p + " top bin, mean stated probability")
    m(f"jSpTopPrec{tag}", pct(top["acc"], "en"), src_p + " top bin, observed precision")
    m(f"jSpTopWrong{tag}", wrong_top, src_p + " wrong joins in the top bin, n*(1-acc)")
    m(f"jSpWrong{tag}", wrong_all, src_p + " wrong joins over all bins")
    m(f"jSpAuc{tag}", f"{d['auc']:.2f}", src_p + " auc")
    lo_b, hi_b = (float(x) for x in top["bin"].split("-"))
    m(f"jSpEceBins{tag}", round(1 / (hi_b - lo_b)), src_p + " number of equal-width bins, from the bin labels")
    with open(GEN / f"rel_single_{tag.lower()}.dat", "w") as f:
        f.write("p prec n lo hi\n")
        for b in d["bins"]:
            if b["n"] >= 3:         # the baseline figure's rule (paper_figures.py reliability)
                lo, hi = wilson(b["acc"], b["n"])
                f.write(f"{b['conf']:.4f} {b['acc']:.4f} {b['n']} {b['acc'] - lo:.4f} {hi - b['acc']:.4f}\n")
    with open(GEN / f"rel_single_{tag.lower()}_counts.dat", "w") as f:
        f.write("p n\n")
        for b in d["bins"]:
            f.write(f"{b['conf']:.4f} {b['n']}\n")
m("jSpMinN", 3, "paper_tools/paper_figures.py reliability (bins with at least 3 joins)")

# ---- tables of the blind test ---------------------------------------------------------------
GROUPS = [("Central setting", ["tuned"]),
          ("Random profiles, also used to fit the pile stages", ["n1", "n2", "n3", "m0", "m1", "m2"]),
          ("Extremes, never used for fitting", ["low", "high"])]


def share(x, target):
    """Review share, or n.r. when the target is reached only by checking all but the last
    (1 - target) of the joins: then the most confident joins alone already hold too many errors."""
    return "n.r." if x > 1 - 2 * (1 - target) else pct(x, "en")


def main_row(s):
    q = R[s]
    lo, hi = q["precision_ci_two_level"]
    rv = sorted(q["review_99_per_heap"])
    return (f"\\quad\\setn{{{s}}} & {pct(q['precision'], 'en')} & {pct(lo, 'en')}--{pct(hi, 'en')} & {pct(q['found'], 'en')}"
            f" & {pct(q['blank_edge_share_of_joins'], 'en', 0)}"
            f" & {pct(q['calibration_inked']['precision'], 'en')} & {pct(q['calibration_blank_edge']['precision'], 'en')}"
            f" & {pct(q['calibration']['ece'], 'en')}"
            f" & {share_range(rv, 0.99)} \\\\")


def share_range(rv, target):
    """Median of the four piles (range), with n.r. as in share(); one n.r. if no pile reaches it."""
    rv = sorted(rv)
    if all(share(x, target) == "n.r." for x in rv):
        return "n.r."
    return f"{share((rv[1] + rv[2]) / 2, target)} ({share(rv[0], target)}--{share(rv[-1], target)})"



def all_heaps_review():
    """Median over all 36 piles (range), as in share_range (round 2: the cell was empty)."""
    r99 = sorted(x for k in R for x in R[k]["review_99_per_heap"])
    n = len(r99)
    med = (r99[n // 2 - 1] + r99[n // 2]) / 2 if n % 2 == 0 else r99[n // 2]
    return f"{share(med, 0.99)} ({share(r99[0], 0.99)}--{share(r99[-1], 0.99)})"


o = rev
body = []
for g, ss in GROUPS:
    body.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\")
    body += [main_row(s) for s in ss]
body.append("\\midrule")
from statistics import mean  # noqa: E402
body.append(f"\\textbf{{All {len(S)} settings}} & \\textbf{{{pct(o['precision'], 'en')}}} & {pct(o['precision_ci_two_level'][0], 'en')}--{pct(o['precision_ci_two_level'][1], 'en')}"
            f" & \\textbf{{{pct(o['found'], 'en')}}} & {pct(o['calibration_blank_edge']['n'] / o['calibration']['n'], 'en', 0)}"
            f" & {pct(o['calibration_inked']['precision'], 'en')} & {pct(o['calibration_blank_edge']['precision'], 'en')}"
            f" & {pct(o['calibration']['ece'], 'en')} & {all_heaps_review()} \\\\")
head = ("Setting & \\multicolumn{2}{c}{Join precision} & Recall & Blank & \\multicolumn{2}{c}{Precision by edge} & ECE & Review for 99\\% \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){6-7}\n"
        " & mean & 95\\% CI & & share & inked & blank & & median (range) \\\\")
(GEN / "blind_main.tex").write_text(
    "% source: model1_reassembly/results/fresh_docs_review.json (paper/full/fresh_tables.py logic)\n"
    "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(body)
    + "\n\\bottomrule\n\\end{tabular}\n")

def calib_table_nr(lang="en"):
    """ft.calib_table with n.r. for an unreachable 99.9% target (same columns and values otherwise)."""
    rows = []
    for s in ft.ORDER:
        q = R[s]
        rv = sorted(q["review_999_per_heap"])
        rows.append(f"\\texttt{{{s}}} & {pct(q['blank_edge_share_of_joins'], lang, 0)} & {pct(q['calibration']['ece'], lang)}"
                    f" & {pct(q['calibration_inked']['ece'], lang)} & {pct(q['calibration_blank_edge']['ece'], lang)}"
                    f" & {pct(q['calibration']['wrong_at_p99'], lang, 0)}"
                    f" & {share_range(rv, 0.999)} \\\\")
    head = "Setting & Blank & ECE & ECE inked & ECE blank & Wrong $\\ge$0.99 & Review for 99.9\\%, per heap \\\\"
    return ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


for name, f in (("heaps", ft.heap_table), ("breakdown", ft.breakdown_table), ("settings", ft.settings_table),
                ("wrong", ft.wrong_table), ("calib", calib_table_nr), ("controls", ft.controls_table)):
    t = setn(f("en"))
    if name == "breakdown":   # short horizontal headers, grouped by cmidrule (no vertical rule)
        for a, b in (("Cyrillic", "Cyr."), ("Latin", "Lat."), ("City of Kragujevac", "Kragujevac"),
                     ("City of Ni\\v{s}", "Ni\\v{s}"), ("National Assembly", "Nat.\\ Ass."), ("Energy Agency", "Energy Ag.")):
            t = t.replace(f"\\rotatebox{{70}}{{{a}}}", b)
        t = t.replace("{@{}lcc|cccc@{}}", "{@{}lcccccc@{}}").replace(
            "\\toprule\nSetting &", "\\toprule\n & \\multicolumn{2}{c}{Script} & \\multicolumn{4}{c}{Publisher} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-7}\nSetting &")
    # one word for a set of strips: "pile" (the baseline used "heap" for the 36 test piles)
    t = t.replace("Setting & heap 0 & heap 1 & heap 2 & heap 3", "Setting & Pile 0 & Pile 1 & Pile 2 & Pile 3").replace("heap", "pile").replace("Blind run", "Test run").replace("Review for 99.9\\%, per pile", "Review for 99.9\\%").replace("Wrong $\\ge$0.99", "Wrong, $p\\ge$0.99")
    (GEN / f"blind_{name}.tex").write_text(f"% source: share repo paper/full/fresh_tables.py ({name}_table), setting names restyled\n" + t)

# ---- solver table and interval half-widths (final model, seed 0) ------------------------------
# These bench files are in the main repo (runs/robust/edgenet/r2_s0/), not in the share repo; the
# share repo's numbers.tex cites the same files for \finOne etc. (TSP column equals those macros).
BENCH = DEV / "runs/robust/edgenet/r2_s0"
rows_t = []
for ds, name in (("s_marques", "D1, Portuguese (test)"), ("s_isri_ocr", "D2, English (test)"), ("s_cdip", "D3, English (dev.)")):
    b = list(json.load(open(BENCH / f"bench_{ds}.json"))["rows"].values())[0]
    g, t = b["single_greedy"], b["single_tsp"]
    rows_t.append(f"{name} & {100 * b['standalone']['same1']:.1f} & {g['mean']:.1f} ({100 * g['perfect_pages']:.0f}) & {t['mean']:.1f} ({100 * t['perfect_pages']:.0f}) \\\\")
    if ds != "s_cdip":
        hw = 1.96 * t["sd"] / g["n_pages"] ** 0.5
        m(f"jHalfWidth{'One' if ds == 's_marques' else 'Two'}", f"{hw:.1f}", f"runs/robust/edgenet/r2_s0/bench_{ds}.json (1.96 sd / sqrt(pages), main repo)")
(GEN / "solver_table.tex").write_text(
    "% source: runs/robust/edgenet/r2_s0/bench_{s_marques,s_isri_ocr,s_cdip}.json (main repo)\n"
    "\\begin{tabular}{@{}lccc@{}}\n\\toprule\nData set & Top-1 & Greedy & TSP \\\\\n\\midrule\n"
    + "\n".join(rows_t) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- page grouping gain in mixed-pile neighbour accuracy ---------------------------------------
pg = json.load(open(RES / "page_grouping_r2.json"))
for ds, tag in (("s_marques", "One"), ("s_isri_ocr", "Two")):
    base = next(r for r in pg if r["name"] == ds and r["variant"] == "no grouping")
    grp = next(r for r in pg if r["name"] == ds and r["variant"] == "signature grouping")
    m(f"jGroupGain{tag}", f"{100 * (grp['nb'] - base['nb']):.1f}", "model1_reassembly/results/page_grouping_r2.json (nb, grouping minus none)")

# ---- settings table with the plain-language column first --------------------------------------
st = (GEN / "blind_settings.tex").read_text().splitlines()
out = []
for line in st:
    if line.startswith("\\texttt{") and line.count("&") >= 2:
        a, b, rest = line.split(" & ", 2)
        line = f"{b} & {a} & {rest}"
    elif line.startswith("Knob & What it controls & Base"):
        line = line.replace("Knob & What it controls & Base", "What it controls & Code name & Base")
    out.append(line)
(GEN / "blind_settings_swapped.tex").write_text("\n".join(out).replace("{@{}llrcccccc@{}}", "{@{}llrcccccc@{}}") + "\n")

# ---- round 1 review fixes: macros the text needs that fresh_tables.py does not write ------------
FR = "model1_reassembly/results/fresh_docs_model1.json"
strips = [n for s in S for n in S[s]["strips"].values()]
m("jStripsMin", f"{min(strips):,}".replace(",", "{,}"), FR + " (smallest pile, exact)")
m("jStripsMax", f"{max(strips):,}".replace(",", "{,}"), FR + " (largest pile, exact)")
FRV = "model1_reassembly/results/fresh_docs_review.json"
r99_all = sorted(x for k in R for x in R[k]["review_99_per_heap"])
m("jRevHeapMedAll", pct((r99_all[17] + r99_all[18]) / 2, "en"), FRV + " (median of review_99_per_heap over all 36 piles)")
for k, tag in (("low", "Low"), ("m0", "MZero"), ("high", "High")):
    rv = sorted(R[k]["review_99_per_heap"])
    m(f"jRevHeapMed{tag}", pct((rv[1] + rv[2]) / 2, "en"), FRV + f" ({k}, median of the four piles' review_99)")
m("jRelHeapBins", len(rev["calibration_inked"]["bins"]), FRV + " (number of bins)")
rq = json.load(open(RES / "review_queue_r2.json"))
RQ = "model1_reassembly/results/review_queue_r2.json"
m("jRevTieOne", pct(rq["s_marques"]["tiebreak"]["review_999"], "en"), RQ + " (s_marques tiebreak review_999)")
m("jRevTieTwo", pct(rq["s_isri_ocr"]["tiebreak"]["review_999"], "en"), RQ + " (s_isri_ocr tiebreak review_999)")
m("jRevDevJoins", f"{rq['dev_pool']['joins']:,}".replace(",", "{,}"), RQ + " (dev_pool joins; equals s_cdip joins)")
m("jRevDevChosen", rq["chosen_on_dev_pool"].replace("_", " "), RQ + " (chosen_on_dev_pool)")
# simulator realism, main repo file (not yet exported to the share repo)
cal = json.load(open(DEV / "runs/calibrate_shredder.json"))["after"]
CS = "runs/calibrate_shredder.json (main repo), 'after'"
c2 = cal["sim_vs_D2"]["cnn_patches"]
m("jAucSimTwo", f"{c2['auc']:.3f}", CS + " sim_vs_D2 cnn_patches auc")
m("jAucSimTwoLo", f"{c2['ci95'][0]:.3f}", CS + " sim_vs_D2 cnn_patches ci95")
m("jAucSimTwoHi", f"{c2['ci95'][1]:.3f}", CS + " sim_vs_D2 cnn_patches ci95")
m("jAucGbmSimThree", f"{cal['sim_vs_D3']['gbm_all']['auc']:.2f}", CS + " sim_vs_D3 gbm_all auc")
m("jAucCnnRealReal", f"{cal['floor_D2_vs_D3']['cnn_patches']['auc']:.3f}", CS + " floor_D2_vs_D3 cnn_patches auc")
# solver time-limit study on one development pile (replaces the unsourced run-to-run figures)
tl = json.load(open(RES / "pile_time_limit.json"))
TL = "model1_reassembly/results/pile_time_limit.json"
runs = tl["runs"]
precs = [100 * v["run_pile"]["join_precision"] for v in runs.values()]
founds = [100 * v["run_pile"]["true_joins_recovered"] for v in runs.values()]
m("jTlPile", tl["pile"].replace("_", "\\_"), TL + " (pile)")
m("jTlRuns", len(runs), TL + " (frozen run and re-solves with other time limits)")
m("jTlLimits", ", ".join(k for k in runs if k != "frozen"), TL + " (TSP time limits in s of the re-solves)")
m("jTlPrecLo", f"{min(precs):.2f}", TL + " (join_precision, min over runs)")
m("jTlPrecHi", f"{max(precs):.2f}", TL + " (join_precision, max over runs)")
m("jTlFoundLo", f"{min(founds):.2f}", TL + " (true_joins_recovered, min over runs)")
m("jTlFoundHi", f"{max(founds):.2f}", TL + " (true_joins_recovered, max over runs)")
# reconstruction figure: how the pages were chosen and the blank-strip errors (share repo paper/figs)
rc = json.load(open(SHARE / "paper/figs/appendix_recon.json"))
RC = "paper/figs/appendix_recon.json"
ou = rc["sets"]["sr_orientation_unknown"]
m("jRcWrong", ou["wrong"], RC + " (sr_orientation_unknown wrong)")
m("jRcWrongBlank", ou["wrong_touching_blank"], RC + " (sr_orientation_unknown wrong_touching_blank)")
m("jRcInkAcc", pct(ou["inked_join_acc"], "en"), RC + " (sr_orientation_unknown inked_join_acc)")
m("jRcUpright", pct(rc["sets"]["sr_upright"]["mean"], "en", 0), RC + " (sr_upright mean)")
m("jRcUnknown", pct(rc["orientation_unknown_acc"], "en"), RC + " (orientation_unknown_acc)")
m("jRcDTwoWorst", pct(rc["d2_worst"][1], "en"), RC + " (d2_worst)")
m("jRcDTwoMean", pct(rc["d2_mean"], "en"), RC + " (d2_mean)")

# ---- round 2 review fixes ----------------------------------------------------------------------
# MCMC convergence: per-page R-hat of the single-page posterior sampler (T = 0.25)
post = json.load(open(RES / "posterior_r2.json"))
PR = "model1_reassembly/results/posterior_r2.json"
for ds, tag in (("s_marques", "One"), ("s_isri_ocr", "Two"), ("D3_dev", "Three")):
    rh = [p["rhat"] for p in post[ds]["pages"]]
    m(f"jRhatPages{tag}", len(rh), PR + f" ({ds} pages)")
    m(f"jRhatOver{tag}", sum(x > 1.1 for x in rh), PR + f" ({ds} pages with rhat > 1.1)")
    m(f"jRhatOverBig{tag}", sum(x > 1.5 for x in rh), PR + f" ({ds} pages with rhat > 1.5)")
    m(f"jRhatMax{tag}", f"{max(rh):.1f}", PR + f" ({ds} max rhat)")
# whole-collection runs of the page-grouping study (break at the 15th percentile, 30 s), literature metric
for ds, tag in (("s_marques", "One"), ("s_isri_ocr", "Two")):
    base = next(r for r in pg if r["name"] == ds and r["variant"] == "no grouping")
    grp = next(r for r in pg if r["name"] == ds and r["variant"] == "signature grouping")
    m(f"jGroupLitNo{tag}", f"{100 * base['lit']:.1f}", "model1_reassembly/results/page_grouping_r2.json (lit, no grouping)")
    m(f"jGroupLit{tag}", f"{100 * grp['lit']:.1f}", "model1_reassembly/results/page_grouping_r2.json (lit, signature grouping)")
    m(f"jGroupNbNo{tag}", f"{100 * base['nb']:.1f}", "model1_reassembly/results/page_grouping_r2.json (nb, no grouping)")
    m(f"jGroupNb{tag}", f"{100 * grp['nb']:.1f}", "model1_reassembly/results/page_grouping_r2.json (nb, signature grouping)")
# D2: all three seeds give the same single-page accuracy (why Table 4 shows +- 0.0)
ev = json.load(open(RES / "edgenet_r2_vs_v1.json"))["s_isri_ocr"]["r2"]["single_tsp_per_seed"]
assert len(set(ev)) == 1
m("jFinTwoPerSeed", f"{ev[0]:.2f}", "model1_reassembly/results/edgenet_r2_vs_v1.json (s_isri_ocr r2 single_tsp_per_seed, all equal)")
# National Assembly script gap (Latin minus Cyrillic), pooled over settings
na = rev["national_assembly_by_script"]
m("jNaGap", f"{100 * (na['latin']['precision'] - na['cyrillic']['precision']):.1f}", FRV + " (overall.national_assembly_by_script, latin minus cyrillic precision)")

# D1 tests that do exclude zero (so "only the D2 difference excludes zero" is stated per test)
hh = json.load(open(RES / "h2h_final.json"))["s_marques"]
HH = "model1_reassembly/results/h2h_final.json (s_marques)"
sp = hh["seedmean_vs_published"]
m("jSeedPubOne", f"{sp['mean_diff']:+.1f}", HH + " seedmean_vs_published mean_diff")
m("jSeedPubOneLo", f"{sp['boot95_ci'][0]:.2f}", HH + " seedmean_vs_published boot95_ci")
m("jSeedPubOneHi", f"{sp['boot95_ci'][1]:.2f}", HH + " seedmean_vs_published boot95_ci")
m("jBcaReOneLo", f"{hh['s0_vs_rerun']['bca95_ci'][0]:.2f}", HH + " s0_vs_rerun bca95_ci")
m("jBcaReOneHi", f"{hh['s0_vs_rerun']['bca95_ci'][1]:.2f}", HH + " s0_vs_rerun bca95_ci")
m("jPrattPubOneP", f"{hh['s0_vs_published']['wilcoxon_pratt_p']:.3f}", HH + " s0_vs_published wilcoxon_pratt_p")
m("jSignPubOneP", f"{hh['s0_vs_published']['sign_test_p']:.3f}", HH + " s0_vs_published sign_test_p")

# three-seed means without the sd, for the abstract (taken from \finOneSeeds etc. in ../full/numbers.tex,
# whose source is model1_reassembly/results/edgenet_r2_vs_v1.json and runs/robust/edgenet/r2_s{0,1,2}/bench_*.json)
import re  # noqa: E402
nt = (HERE.parent / "full/numbers.tex").read_text()
for tag in ("One", "Two", "Three"):
    v = re.search(r"\\newcommand\{\\fin" + tag + r"Seeds\}\{([0-9.]+) \$\\pm\$", nt).group(1)
    m(f"jFin{tag}Mean", v, f"../full/numbers.tex \\fin{tag}Seeds (three-seed mean; edgenet_r2_vs_v1.json, r2_s*/bench_*.json)")

# consistency: the share repo's macros must equal the workspace copy the paper \inputs
share_macros = ft.macros("en")
ws = (HERE.parent / "full/generated/fresh_numbers.tex").read_text()
assert share_macros.strip() == ws.strip(), "workspace fresh_numbers.tex differs from the share repo's results"

(GEN / "journal_numbers.tex").write_text("\n".join(macros) + "\n")

# ---- image crops for the overview figure (simulated Serbian test page) ------------------------
try:
    from PIL import Image
    im = Image.open(SHARE / "docs/img/pipeline.jpg").convert("RGB")
    im.crop((720, 50, 1000, 1015)).save(FIGS / "overview_input.jpg", quality=92)
    im.crop((1030, 50, 1482, 1015)).save(FIGS / "overview_output.jpg", quality=92)
    z = Image.open(SHARE / "docs/img/pipeline_zoom.jpg").convert("RGB")
    z.crop((0, 78, 1136, 305)).save(FIGS / "overview_zoom.jpg", quality=92)
except ImportError:
    print("PIL missing: image crops not written")
print("written:", sorted(p.name for p in GEN.iterdir()))
