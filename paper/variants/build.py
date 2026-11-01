"""The English paper (paper/full/en.tex) rewrapped in other venues' templates, to compare looks.

    python3 paper/variants/build.py [neurips tmlr acl elsevier]

Only the preamble, title block and figure widths change; the body, numbers and figures
are shared with paper/full. Style files are the venues' own, in _styles/ (downloaded
from neurips.cc, github.com/JmlrOrg/tmlr-style-file, github.com/acl-org/acl-style-files;
elsarticle comes from CTAN through tectonic)."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = (HERE.parent / "full" / "en.tex").read_text(encoding="utf-8")
TITLE = r"Reassembling Strip-Shredded Documents\\ with Calibrated Confidence"
NAME = r"Goran Mileti\'c"
DRAFT = r"\textcolor{draftgray}{Draft, 28 October 2026. Not peer reviewed.}"
COMMON = r"""\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\graphicspath{{../../figs/}}
\input{../../full/numbers}
\definecolor{draftgray}{HTML}{6B7684}
\usepackage{adjustbox}
"""
NUMBERS = r"\PassOptionsToPackage{numbers,sort&compress}{natbib}" + "\n"

abstract = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", SRC, re.S).group(1)
body = SRC.split(r"\end{abstract}", 1)[1].split(r"\end{document}")[0]
body = body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}").replace(
    "\\end{tabular}", "\\end{tabular}\\end{adjustbox}")
body = body.replace(r"width=\columnwidth", r"width=\figcol").replace(r"width=0.66\columnwidth", r"width=0.66\figcol")

VARIANTS = {
    # ML conference: single column, 9 pages + references
    "neurips": dict(styles=["neurips/Styles/neurips_2025.sty"], single=True, pre=NUMBERS + r"""\documentclass{article}
\usepackage[preprint]{neurips_2025}
""" + COMMON + r"""\usepackage[hidelinks]{hyperref}
\newlength{\figcol}\setlength{\figcol}{0.62\textwidth}
""", front=rf"""\title{{{TITLE}}}
\author{{{NAME}\\{DRAFT}}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{abstract}
\end{{abstract}}
"""),
    # ML journal (Transactions on Machine Learning Research): single column, no page limit
    "tmlr": dict(styles=["tmlr/tmlr.sty", "tmlr/fancyhdr.sty"], single=True, pre=NUMBERS + r"""\documentclass[10pt]{article}
\usepackage[preprint]{tmlr}
\setcitestyle{numbers,square,citesep={,}}
""" + COMMON + r"""\usepackage[hidelinks]{hyperref}
\newlength{\figcol}\setlength{\figcol}{0.62\textwidth}
\def\month{10}\def\year{2026}\def\openreview{}
""", front=rf"""\title{{{TITLE}}}
\author{{\name {NAME} \\ \addr {DRAFT}}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{abstract}
\end{{abstract}}
"""),
    # NLP (ACL Rolling Review / *ACL venues): two columns, 8 pages + references
    "acl": dict(styles=["acl/acl.sty"], single=False, pre=NUMBERS + r"""\documentclass[11pt]{article}
\usepackage[final]{acl}
\usepackage{times}
\usepackage{latexsym}
""" + COMMON + r"""\newlength{\figcol}\AtBeginDocument{\setlength{\figcol}{\columnwidth}}
""", front=rf"""\title{{{TITLE}}}
\author{{{NAME}\\{DRAFT}}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{abstract}
\end{{abstract}}
"""),
    # Forensics (Elsevier, e.g. Forensic Science International: Digital Investigation): journal two-column
    "elsevier": dict(styles=[], single=False, pre=r"""\documentclass[5p,times]{elsarticle}
""" + COMMON + r"""\usepackage[hidelinks]{hyperref}
\newlength{\figcol}\AtBeginDocument{\setlength{\figcol}{\columnwidth}}
\journal{Forensic Science International: Digital Investigation}
""", front=rf"""\begin{{document}}
\begin{{frontmatter}}
\title{{{TITLE.replace(chr(92) * 2, '')}\tnoteref{{t1}}}}
\tnotetext[t1]{{Draft, 28 October 2026. Not peer reviewed.}}
\author{{{NAME}}}
\begin{{abstract}}
{abstract}
\end{{abstract}}
\begin{{keyword}}
document reconstruction \sep strip shredding \sep calibration \sep likelihood ratio \sep Cyrillic
\end{{keyword}}
\end{{frontmatter}}
"""),
}


def build(name: str) -> Path:
    v = VARIANTS[name]
    out = HERE / name
    out.mkdir(exist_ok=True)
    for s in v["styles"]:
        shutil.copy(HERE / "_styles" / s, out)
    b = body.replace("\\onecolumn\n", "") if v["single"] else body
    (out / "paper.tex").write_text(v["pre"] + v["front"] + b + "\\end{document}\n", encoding="utf-8")
    subprocess.run(["tectonic", "paper.tex"], cwd=out, check=True)
    return out / "paper.pdf"


if __name__ == "__main__":
    for n in sys.argv[1:] or VARIANTS:
        print(build(n))
