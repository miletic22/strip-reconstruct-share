"""Numbers and tables of the fresh-document blind test, for the English and Serbian papers.

    python3 paper/full/fresh_tables.py

Reads model1_reassembly/results/fresh_docs_model1.json (fresh_docs/report.py) and writes, into
generated/, fresh_numbers.tex / fresh_numbers_sr.tex (macros) and fresh_<table>_{en,sr}.tex. The
Serbian files use a decimal comma and a dot as thousands separator, as numbers_sr.tex."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
RES = json.loads((HERE.parents[1] / "model1_reassembly/results/fresh_docs_model1.json").read_text())
S = RES["settings"]
RES_DIR = HERE.parents[1] / "model1_reassembly/results"
REV = json.loads((RES_DIR / "fresh_docs_review.json").read_text())          # fresh_docs/review_analyses.py
R = REV["settings"]
H2H = json.loads((RES_DIR / "h2h_final.json").read_text())                  # single_page/h2h_final.py
DUP = json.loads((RES_DIR / "fresh_docs_near_dups.json").read_text())       # fresh_docs/near_dups.py
CTL_PATH = RES_DIR / "fresh_docs_heap1_controls.json"                       # fresh_docs/heap1_controls.py
CTL = json.loads(CTL_PATH.read_text()) if CTL_PATH.exists() else None
ORDER = ["tuned", "n1", "n2", "n3", "m0", "m1", "m2", "low", "high"]
MAC = {"low": "Low", "tuned": "Tuned", "high": "High", "n1": "NOne", "n2": "NTwo", "n3": "NThree",
       "m0": "MZero", "m1": "MOne", "m2": "MTwo"}
TYPICAL = ["tuned", "n1", "n2", "n3", "m1"]
PUB = {"en": {"National Assembly": "National Assembly", "City of Niš": "City of Ni\\v{s}",
              "City of Kragujevac": "City of Kragujevac", "Energy Agency (AERS)": "Energy Agency"},
       "sr": {"National Assembly": "Narodna skup\\v{s}tina", "City of Niš": "Grad Ni\\v{s}",
              "City of Kragujevac": "Grad Kragujevac", "Energy Agency (AERS)": "Agencija za energetiku"}}
PUB_ORDER = ["National Assembly", "City of Niš", "City of Kragujevac", "Energy Agency (AERS)"]
# knob groups and short descriptions (units: px at 300 dpi)
KNOBS = [
    ("cut", "width_jitter", "strip width jitter (share of pitch)", "odstupanje širine trake (deo koraka)"),
    ("cut", "feed_skew_deg", "page fed at an angle ($^\\circ$)", "list uvučen pod uglom ($^\\circ$)"),
    ("cut", "wander_px", "slow wander of the cut line", "sporo vijuganje linije reza"),
    ("cut", "stretch_sd", "stretch along the strip", "istezanje duž trake"),
    ("cut", "bow_px", "bow over the strip length", "luk duž trake"),
    ("cut", "wave_px", "slow waviness", "talasavost"),
    ("cut", "end_ragged_px", "ragged strip ends", "neravni krajevi trake"),
    ("cut", "skew_deg", "strip skew on the scanner ($^\\circ$)", "nagib trake na skeneru ($^\\circ$)"),
    ("tear", "fray_shared_px", "tear line shared by both sides", "linija cepanja zajednička za obe strane"),
    ("tear", "fray_loss_px", "fibre loss per side", "gubitak vlakana po strani"),
    ("tear", "fray_mid_px", "torn-fibre roughness", "hrapavost pocepanih vlakana"),
    ("tear", "fray_hf_px", "pixel-scale jaggedness", "nazubljenost na nivou piksela"),
    ("tear", "notch_rate", "torn-out bites per 100 mm", "izgrizine na 100 mm ivice"),
    ("tear", "notch_depth_px", "bite depth", "dubina izgrizine"),
    ("tear", "whisker_px", "protruding fibres", "vlakna koja vire"),
    ("ink", "ink_band_px", "ink-loss band at the cut", "pojas gubitka mastila uz rez"),
    ("ink", "ink_loss", "ink lost in that band", "izgubljeno mastilo u pojasu"),
    ("ink", "smear_px", "ink smear across the cut", "razmazivanje mastila preko reza"),
    ("ink", "crush_dark", "darkening of crushed fibres", "tamnjenje zgnječenih vlakana"),
    ("ink", "edge_yellow", "yellowish cut fibres", "žućkasta vlakna na rezu"),
    ("scan", "curl_shade", "shade of lifted edges", "senka podignutih ivica"),
    ("scan", "edge_shadow", "shadow of the edge on the backing", "senka ivice na podlozi"),
    ("scan", "light_gain_sd", "lighting gain (sd)", "pojačanje osvetljenja (sd)"),
    ("scan", "light_offset_sd", "lighting offset (sd)", "pomak osvetljenja (sd)"),
    ("scan", "light_grad", "brightness gradient", "gradijent osvetljenosti"),
    ("scan", "colour_shift_sd", "colour shift (sd)", "pomak boje (sd)"),
    ("scan", "chroma_shift_px", "colour fringes", "obojene ivice (hromatski pomak)"),
    ("scan", "blur_min", "blur, least", "zamućenje, najmanje"),
    ("scan", "blur_max", "blur, most", "zamućenje, najviše"),
    ("scan", "noise_sigma", "sensor noise (sd)", "šum senzora (sd)"),
]
GROUP = {"en": {"cut": "Cut geometry", "tear": "Tear line", "ink": "Ink at the cut", "scan": "Paper and scan"},
         "sr": {"cut": "Geometrija reza", "tear": "Linija cepanja", "ink": "Mastilo uz rez", "scan": "Papir i skeniranje"}}


def num(x: float, d: int, lang: str) -> str:
    s = f"{x:,.{d}f}".replace(",", "{,}")
    if lang == "sr":
        s = s.replace("{,}", "\x00").replace(".", "{,}").replace("\x00", ".")
    return s


def pct(x: float, lang: str, d: int = 1) -> str:
    return num(100 * x, d, lang)


def macros(lang: str) -> str:
    out = ["% fresh-document blind test (paper/full/fresh_tables.py from model1_reassembly/results/fresh_docs_model1.json)"]
    m = lambda name, v: out.append(f"\\newcommand{{\\{name}}}{{{v}}}")
    a = RES["all_settings"]
    joins = sum(S[s]["all"]["joins"] for s in S)
    strips = [n for s in S for n in S[s]["strips"].values()]
    m("bDocs", num(a["documents"], 0, lang))
    m("bPages", "895")
    m("bJoins", num(joins, 0, lang))
    m("bStripsLo", num(round(min(strips), -2), 0, lang))
    m("bStripsHi", num(round(max(strips), -2), 0, lang))
    m("bPrec", pct(a["precision"], lang))
    m("bPrecLo", pct(a["precision_ci"][0], lang))
    m("bPrecHi", pct(a["precision_ci"][1], lang))
    m("bFound", pct(a["found"], lang))
    m("bFoundLo", pct(a["found_ci"][0], lang))
    m("bFoundHi", pct(a["found_ci"][1], lang))
    typ = [S[s]["all"] for s in TYPICAL]
    m("bTypPrecLo", pct(min(t["precision"] for t in typ), lang))
    m("bTypPrecHi", pct(max(t["precision"] for t in typ), lang))
    m("bTypFoundLo", pct(min(t["found"] for t in typ), lang))
    m("bTypFoundHi", pct(max(t["found"] for t in typ), lang))
    m("bTypRevNineLo", pct(min(t["review_99"] for t in typ), lang))
    m("bTypRevNineHi", pct(max(t["review_99"] for t in typ), lang))
    side = [x for s in S for x in S[s]["sideways_share"]]
    m("bSideLo", pct(min(side), lang))
    m("bSideHi", pct(max(side), lang))
    for s, r in S.items():
        k = MAC[s]
        m(f"b{k}Prec", pct(r["all"]["precision"], lang))
        m(f"b{k}Found", pct(r["all"]["found"], lang))
        m(f"b{k}RevNine", pct(r["all"]["review_99"], lang))
        m(f"b{k}RevTriple", pct(r["all"]["review_999"], lang))
        cw = r["confident_wrong"]
        m(f"b{k}CwBlank", str(cw["a_blank_edge"]))
        m(f"b{k}CwConf", num(cw["min_conf"], 4, lang))
    sc = [abs(S[s]["script"]["cyrillic"]["precision"] - S[s]["script"]["latin"]["precision"]) for s in S]
    m("bScriptGap", pct(max(sc), lang))
    # review analyses: two-level intervals, calibration of the heap probabilities, inked vs blank edges
    o = REV["overall"]
    m("bPrecTwoLo", pct(o["precision_ci_two_level"][0], lang)), m("bPrecTwoHi", pct(o["precision_ci_two_level"][1], lang))
    m("bFoundTwoLo", pct(o["found_ci_two_level"][0], lang)), m("bFoundTwoHi", pct(o["found_ci_two_level"][1], lang))
    prec = [r["precision"] for r in R.values()]
    m("bSetPrecLo", pct(min(prec), lang)), m("bSetPrecHi", pct(max(prec), lang))
    m("bRandPrec", pct(o["random_profiles_mean_precision"], lang))
    m("bRandPrecLo", pct(o["random_profiles_ci"][0], lang)), m("bRandPrecHi", pct(o["random_profiles_ci"][1], lang))
    ci, cb, ca = o["calibration_inked"], o["calibration_blank_edge"], o["calibration"]
    m("bInkPrec", pct(ci["precision"], lang)), m("bInkEce", pct(ci["ece"], lang))
    m("bBlankPrec", pct(cb["precision"], lang)), m("bBlankEce", pct(cb["ece"], lang))
    m("bAllEce", pct(ca["ece"], lang)), m("bBlankShare", pct(cb["n"] / ca["n"], lang, 0))
    ink = [r["calibration_inked"]["precision"] for k, r in R.items() if k != "high"]
    m("bInkPrecLo", pct(min(ink), lang)), m("bInkPrecHi", pct(max(ink), lang))
    m("bHighInkPrec", pct(R["high"]["calibration_inked"]["precision"], lang))
    eces = [R[k]["calibration"]["ece"] for k in R if k not in ("high", "m0")]
    m("bEceLo", pct(min(eces), lang)), m("bEceHi", pct(max(eces), lang))
    m("bMZeroEce", pct(R["m0"]["calibration"]["ece"], lang)), m("bHighEce", pct(R["high"]["calibration"]["ece"], lang))
    m("bWrongNinetyNine", pct(ca["wrong_at_p99"], lang, 0))
    six = [k for k in R if k not in ("low", "high", "m0")]
    r99 = [x for k in six for x in R[k]["review_99_per_heap"]]
    m("bRevHeapLo", pct(min(r99), lang)), m("bRevHeapHi", pct(max(r99), lang))
    r99 = sorted(r99)
    m("bRevHeapMed", pct((r99[len(r99) // 2 - 1] + r99[len(r99) // 2]) / 2, lang))
    strict = max(abs(r["strict_precision"] - r["precision"]) for r in R.values())
    m("bStrictGap", pct(strict, lang, 2))
    na = o["national_assembly_by_script"]
    for k, n in (("cyrillic", "Cyr"), ("latin", "Lat")):
        m(f"bNa{n}", pct(na[k]["precision"], lang))
        m(f"bNa{n}Lo", pct(na[k]["precision_ci"][0], lang)), m(f"bNa{n}Hi", pct(na[k]["precision_ci"][1], lang))
    # paired single-page comparisons, final model seed 0 (single_page/h2h_final.py)
    for name, k in (("s_marques", "One"), ("s_isri_ocr", "Two")):
        for which, w in (("s0_vs_published", "Pub"), ("s0_vs_rerun", "Re")):
            c = H2H[name][which]
            m(f"pair{w}{k}", ("+" if c["mean_diff"] >= 0 else "$-$") + num(abs(c["mean_diff"]), 1, lang))
            lo, hi = c["boot95_ci"]
            m(f"pair{w}{k}CI", f"{'$-$' if lo < 0 else ''}{num(abs(lo), 1, lang)}, {num(hi, 1, lang)}")
            m(f"pair{w}{k}P", num(c["wilcoxon_p"], 3, lang))
    # near-duplicates of earlier corpora (fresh_docs/near_dups.py)
    m("bDupPages", str(DUP["pages_at_or_over"]))
    m("bDupPrecWithout", pct(DUP["precision_without"], lang, 2)), m("bDupPrecAll", pct(DUP["precision_all"], lang, 2))
    # heap 1: lowest of the four heaps in precision / found (settings), and the control runs
    low_p = sum(min(S[s]["per_heap"], key=lambda h: S[s]["per_heap"][h]["join_precision"]) == "heap1" for s in S)
    low_f = sum(min(S[s]["per_heap"], key=lambda h: S[s]["per_heap"][h]["true_joins_recovered"]) == "heap1" for s in S)
    m("bHeapOneLowPrec", str(low_p)), m("bHeapOneLowFound", str(low_f))
    m("HeapOneControls", heap1_sentence(lang))
    if CTL:
        for key, c in CTL.items():
            for f in ("base_precision", "precision", "base_found", "found"):
                m("ctl" + key + f.replace("_", "").title().replace("Base", "Base"), pct(c[f], lang))
    return "\n".join(out) + "\n"


def heap1_sentence(lang: str) -> str:
    """The heap-1 diagnostic and its size control on the same heap, as main-text sentences (empty until they ran)."""
    if not CTL or not all(k in CTL for k in ("MOneNoTall", "MOneRand")):
        return ""
    c = lambda k, f: pct(CTL[k][f], lang)
    high, high_rand = "HighNoTall" in CTL, "HighRand" in CTL
    if lang == "en":
        out = (f"Solved again after the test without the large sheet's strips, chosen by length alone, the rest of heap~1 in \\texttt{{m1}} "
               f"rises from {c('MOneNoTall', 'base_found')}\\% to {c('MOneNoTall', 'found')}\\% found on the same strips"
               + (f" (\\texttt{{high}}: from {c('HighNoTall', 'base_found')}\\% to {c('HighNoTall', 'found')}\\%)" if high else "")
               + f", while removing as many random strips of normal length instead leaves it at {c('MOneRand', 'found')}\\%"
               + (f" ({c('HighRand', 'found')}\\%)" if high_rand else "")
               + "; in \\texttt{m1} the loss comes from the large sheet, not from the size of the heap (Appendix, Section~G).")
        return out
    return (f"Kada se gomila~1 podešavanja \\texttt{{m1}} posle testa ponovo složi bez traka velikog lista, izdvojenih samo po dužini, "
            f"nađeno u ostatku raste sa {c('MOneNoTall', 'base_found')}\\% na {c('MOneNoTall', 'found')}\\% na istim trakama"
            + (f" (\\texttt{{high}}: sa {c('HighNoTall', 'base_found')}\\% na {c('HighNoTall', 'found')}\\%)" if high else "")
            + f", a ako se umesto njih izbaci isto toliko nasumičnih traka uobičajene dužine, ostaje {c('MOneRand', 'found')}\\%"
            + (f" ({c('HighRand', 'found')}\\%)" if high_rand else "")
            + "; u \\texttt{m1} gubitak dolazi od velikog lista, a ne od veličine gomile (Dodatak, odeljak G).")


def controls_table(lang: str) -> str:
    """Heap-1 diagnostic runs (fresh_docs/heap1_controls.py): blind run vs run with strips removed."""
    names = {"en": {"MOneNoTall": "\\texttt{m1} heap 1, large sheet removed", "HighNoTall": "\\texttt{high} heap 1, large sheet removed",
                    "MOneRand": "\\texttt{m1} heap 1, 303 random strips removed", "HighRand": "\\texttt{high} heap 1, 303 random strips removed",
                    "MOneRandZero": "\\texttt{m1} heap 0, 303 random strips removed"},
             "sr": {"MOneNoTall": "\\texttt{m1} gomila 1, bez velikog lista", "HighNoTall": "\\texttt{high} gomila 1, bez velikog lista",
                    "MOneRand": "\\texttt{m1} gomila 1, bez 303 nasumične trake", "HighRand": "\\texttt{high} gomila 1, bez 303 nasumične trake",
                    "MOneRandZero": "\\texttt{m1} gomila 0, bez 303 nasumične trake"}}[lang]
    head = {"en": "Run & Blind run & Diagnostic run", "sr": "Pokretanje & Slepo & Dijagnostičko"}[lang]
    rows = [f"{names[k]} & {pct(c['base_precision'], lang)} / {pct(c['base_found'], lang)} & {pct(c['precision'], lang)} / {pct(c['found'], lang)} \\\\"
            for k, c in (CTL or {}).items()]
    return ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def main_table(lang: str) -> str:
    """Per setting: precision [two-level CI], found, precision on inked / blank-edge joins, ECE of the
    join probabilities, 99% review per heap (median, range)."""
    rows = []
    for s in ORDER:
        r, q = S[s]["all"], R[s]
        lo, hi = q["precision_ci_two_level"]
        rv = sorted(q["review_99_per_heap"])
        rows.append(f"\\texttt{{{s}}} & {pct(q['precision'], lang)} & {pct(lo, lang)}--{pct(hi, lang)} & {pct(q['found'], lang)}"
                    f" & {pct(q['calibration_inked']['precision'], lang)} & {pct(q['calibration_blank_edge']['precision'], lang)}"
                    f" & {pct(q['calibration']['ece'], lang)}"
                    f" & {pct((rv[1] + rv[2]) / 2, lang)} ({pct(rv[0], lang)}--{pct(rv[-1], lang)}) \\\\")
    o = REV["overall"]
    head = {"en": "Setting & Prec. & 95\\% CI & Found & Inked & Blank & ECE & Review for 99\\%, per heap \\\\",
            "sr": "Podešavanje & Prec. & 95\\% IP & Nađeno & S mastilom & Prazna & ECE & Provera za 99\\%, po gomili \\\\"}[lang]
    last = {"en": "All", "sr": "Sve"}[lang]
    rows.append("\\midrule")
    rows.append(f"{last} & {pct(o['precision'], lang)} & {pct(o['precision_ci_two_level'][0], lang)}--{pct(o['precision_ci_two_level'][1], lang)}"
                f" & {pct(o['found'], lang)} & {pct(o['calibration_inked']['precision'], lang)}"
                f" & {pct(o['calibration_blank_edge']['precision'], lang)} & {pct(o['calibration']['ece'], lang)} & \\\\")
    return ("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def calib_table(lang: str) -> str:
    """Calibration of the heap join probabilities per setting: ECE over all joins, inked and blank-edge
    joins; share of wrong joins given probability >= 0.99; 99.9% review per heap."""
    rows = []
    for s in ORDER:
        q = R[s]
        rv = sorted(q["review_999_per_heap"])
        rows.append(f"\\texttt{{{s}}} & {pct(q['blank_edge_share_of_joins'], lang, 0)} & {pct(q['calibration']['ece'], lang)}"
                    f" & {pct(q['calibration_inked']['ece'], lang)} & {pct(q['calibration_blank_edge']['ece'], lang)}"
                    f" & {pct(q['calibration']['wrong_at_p99'], lang, 0)}"
                    f" & {pct((rv[1] + rv[2]) / 2, lang)} ({pct(rv[0], lang)}--{pct(rv[-1], lang)}) \\\\")
    head = {"en": "Setting & Blank & ECE & ECE inked & ECE blank & Wrong $\\ge$0.99 & Review for 99.9\\%, per heap \\\\",
            "sr": "Podešavanje & Prazna & ECE & ECE s mast. & ECE prazna & Pogr. $\\ge$0{,}99 & Provera za 99{,}9\\%, po gomili \\\\"}[lang]
    return ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def heap_table(lang: str) -> str:
    rows = []
    for s in ORDER:
        cells = [f"{pct(S[s]['per_heap'][h]['join_precision'], lang)} / {pct(S[s]['per_heap'][h]['true_joins_recovered'], lang)}"
                 for h in S[s]["heaps"]]
        rows.append(f"\\texttt{{{s}}} & " + " & ".join(cells) + " \\\\")
    st = [f"{num(round(sum(S[s]['strips'][h] for s in S) / len(S), -1), 0, lang)}" for h in S["tuned"]["heaps"]]
    head = {"en": "Setting & heap 0 & heap 1 & heap 2 & heap 3", "sr": "Podešavanje & gomila 0 & gomila 1 & gomila 2 & gomila 3"}[lang]
    strips = {"en": "Strips", "sr": "Traka"}[lang]
    return ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n" + head + " \\\\\n" + f"{strips} & " + " & ".join(st)
            + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def breakdown_table(lang: str) -> str:
    """Precision / found per script and per publisher."""
    head = {"en": ["Cyrillic", "Latin"], "sr": ["ćirilica", "latinica"]}[lang]
    pubs = [PUB[lang][p] for p in PUB_ORDER]
    cols = "lcc|cccc"
    h = {"en": "Setting", "sr": "Podešavanje"}[lang]
    rows = []
    for s in ORDER:
        r = S[s]
        cells = [pct(r["script"][k]["precision"], lang) for k in ("cyrillic", "latin")]
        cells += [pct(r["publisher"][p]["precision"], lang) for p in PUB_ORDER]
        rows.append(f"\\texttt{{{s}}} & " + " & ".join(cells) + " \\\\")
    rot = lambda x: f"\\rotatebox{{70}}{{{x}}}"
    return (f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{h} & " + " & ".join(rot(x) for x in head + pubs)
            + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def wrong_table(lang: str) -> str:
    """The 50 most confident wrong joins of each setting."""
    head = {"en": "Setting & Lowest probability & Edge without text & Within one page",
            "sr": "Podešavanje & \\begin{tabular}{@{}c@{}}Najmanja\\\\verovatnoća\\end{tabular} & \\begin{tabular}{@{}c@{}}Ivica bez\\\\teksta\\end{tabular} & \\begin{tabular}{@{}c@{}}Ista\\\\stranica\\end{tabular}"}[lang]
    rows = [f"\\texttt{{{s}}} & {num(S[s]['confident_wrong']['min_conf'], 4, lang)} & {S[s]['confident_wrong']['a_blank_edge']}"
            f" & {S[s]['confident_wrong']['same_page_neighbour_skipped']} \\\\" for s in ORDER]
    return "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def settings_table(lang: str) -> str:
    prof = ["n1", "n2", "n3", "m0", "m1", "m2"]
    base = RES["base_params"]
    head = {"en": "Knob & What it controls & Base", "sr": "Parametar & Šta određuje & Osnova"}[lang]
    rows, g0 = [], None
    for g, k, en, sr in KNOBS:
        if g != g0:
            if g0 is not None:
                rows.append("\\midrule")
            rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{GROUP[lang][g]}}}}} \\\\")
            g0 = g
        b = base[k]
        bd = 3 if b < 0.1 else 2
        cells = [num(S[s]["profile_factors"][k], 2, lang) for s in prof]
        desc = en if lang == "en" else sr
        rows.append(f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & {desc} & {num(b, bd, lang)} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{tabular}{@{}llrcccccc@{}}\n\\toprule\n" + head + " & " + " & ".join(f"\\texttt{{{p}}}" for p in prof)
            + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "fresh_numbers.tex").write_text(macros("en"))
    (OUT / "fresh_numbers_sr.tex").write_text(macros("sr"))
    for name, f in (("main", main_table), ("heaps", heap_table), ("breakdown", breakdown_table),
                    ("settings", settings_table), ("wrong", wrong_table), ("calib", calib_table), ("controls", controls_table)):
        for lang in ("en", "sr"):
            (OUT / f"fresh_{name}_{lang}.tex").write_text(f(lang))
    print("written:", sorted(p.name for p in OUT.glob("fresh_*.tex")))


if __name__ == "__main__":
    main()
