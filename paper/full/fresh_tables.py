"""Numbers and tables of the fresh-document blind test, for the English and Serbian papers.

    python3 paper/full/fresh_tables.py

Reads model1_reassembly/results/fresh_docs_model1.json (fresh_docs/report.py) and writes, next to
this file, fresh_numbers.tex / fresh_numbers_sr.tex (macros) and fresh_<table>_{en,sr}.tex. The
Serbian files use a decimal comma and a dot as thousands separator, as numbers_sr.tex."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE.parents[1] / "model1_reassembly/results/fresh_docs_model1.json").read_text())
S = RES["settings"]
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
    # heap1 diagnostic (fresh_docs_results.md): m1/heap1 without its long strips, the other pages
    m("bDiagPrecFrom", num(95.2, 1, lang)), m("bDiagPrecTo", num(97.6, 1, lang))
    m("bDiagFoundFrom", num(87.9, 1, lang)), m("bDiagFoundTo", num(95.3, 1, lang))
    return "\n".join(out) + "\n"


def main_table(lang: str) -> str:
    """Per setting: precision [CI], found [CI], review 99 / 99.9, routed sideways."""
    rows = []
    for s in ORDER:
        r, c = S[s]["all"], S[s]["ci"]
        side = sum(S[s]["sideways_share"]) / len(S[s]["sideways_share"])
        rows.append(f"\\texttt{{{s}}} & {pct(r['precision'], lang)} & {pct(c['precision_ci'][0], lang)}--{pct(c['precision_ci'][1], lang)}"
                    f" & {pct(r['found'], lang)} & {pct(r['review_99'], lang)} & {pct(r['review_999'], lang)} & {pct(side, lang)} \\\\")
    a = RES["all_settings"]
    head = {"en": "Setting & Prec. & 95\\% CI & Found & 99\\% & 99.9\\% & Side \\\\",
            "sr": "Podešavanje & Tačni & 95\\% IP & Nađeno & 99\\% & 99{,}9\\% & Bočno \\\\"}[lang]
    last = {"en": "All", "sr": "Sve"}[lang]
    rows.append("\\midrule")
    rows.append(f"{last} & {pct(a['precision'], lang)} & {pct(a['precision_ci'][0], lang)}--{pct(a['precision_ci'][1], lang)}"
                f" & {pct(a['found'], lang)} & & & \\\\")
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
    head = {"en": "Setting & Lowest probability & Blank edge & Within one page",
            "sr": "Podešavanje & \\begin{tabular}{@{}c@{}}Najmanja\\\\verovatnoća\\end{tabular} & \\begin{tabular}{@{}c@{}}Prazna\\\\ivica\\end{tabular} & \\begin{tabular}{@{}c@{}}Ista\\\\stranica\\end{tabular}"}[lang]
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
    (HERE / "fresh_numbers.tex").write_text(macros("en"))
    (HERE / "fresh_numbers_sr.tex").write_text(macros("sr"))
    for name, f in (("main", main_table), ("heaps", heap_table), ("breakdown", breakdown_table),
                    ("settings", settings_table), ("wrong", wrong_table)):
        for lang in ("en", "sr"):
            (HERE / f"fresh_{name}_{lang}.tex").write_text(f(lang))
    print("written:", sorted(p.name for p in HERE.glob("fresh_*.tex")))


if __name__ == "__main__":
    main()
