"""Serbian official documents (laws, decisions, notices, procurement, reports, forms)
as single-page PDFs: the Serbian-only training and test corpus for the showcase.

Sources (see sources.csv for every URL): the National Assembly (parlament.gov.rs), the
Public Procurement Office (ujn.gov.rs), the Ministry of Environmental Protection, the Fiscal
Council, the Government's Social Inclusion and Poverty Reduction Unit (SIPRU, Latin script),
state-owned enterprises (Putevi Srbije, Srbijagas) and the cities/municipalities of Kraljevo,
Čačak, Vranje, Pančevo, Pirot, Kruševac, Kula, Bor and Požarevac. data.gov.rs (uData) was
checked first: its whole catalogue (3,529 datasets) lists no PDF resources.

Only pages with a real Serbian text layer are kept: enough extractable text, mostly letters,
Serbian Cyrillic or Serbian Latin, no full-page scan image, no legacy YU-font encodings. A
document is dropped entirely if any page has a 13-digit personal ID (JMBG) or names a private
person ("<Surname> <Name> из <Place>"). Each page's script is decided by counting Cyrillic vs
Latin letters. At most `--max-pages` pages per source document; the train/test split is by
source document, stratified by script and genre.

Downloads are untrusted: they are only parsed with pymupdf (run under `python -I`), never
executed.

usage:
  # reproduce the corpus from the recorded URLs
  python -I -m strip.datasets.sr_gov fetch data/sr_gov_pdfs/sources.csv data/external/sr_gov/raw
  python -I -m strip.datasets.sr_gov build data/sr_gov_pdfs/sources.csv data/external/sr_gov/raw data/sr_gov_pdfs

  # how sources.csv was made: select pages from a download log (JSON lines with url, landing,
  # publisher, title, genre, file, sha256, status). The first run wrote both splits; later
  # runs use --extend, which keeps every existing row (test/ is frozen) and adds to train.
  python -I -m strip.datasets.sr_gov select data/external/sr_gov/meta/downloads.jsonl \
      data/external/sr_gov/raw data/sr_gov_pdfs/sources.csv [--extend --cap kv=30]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

UA = "strip-reconstruct/0.1 (research; document reconstruction test data)"
MIN_INTERVAL = 1.1  # seconds between requests

FIELDS = ["file", "split", "source_url", "landing_page", "publisher", "title", "genre", "doc_genre",
          "script", "page", "chars", "table_like", "sha256", "license"]

# Article 6 of the Serbian Law on Copyright and Related Rights (Zakon o autorskom i srodnim
# pravima) excludes laws, regulations and other official materials of state bodies and bodies
# exercising public authority from copyright protection.
LICENSE = {
    "parlament.gov.rs": "Site footer: '© 2011 Народна скупштина Републике Србије'; no reuse licence "
                        "stated. Laws/acts are official materials, not copyright-protected "
                        "(Zakon o autorskom i srodnim pravima, čl. 6).",
    "ujn.gov.rs": "No licence or terms stated on site. Official materials of a state body "
                  "(Zakon o autorskom i srodnim pravima, čl. 6).",
    "kraljevo.rs": "No licence or terms stated on site. Official materials of a local "
                   "self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "cacak.org.rs": "No licence or terms stated on site. Official materials of a local "
                    "self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "vranje.org.rs": "Site footer: '© Град Врање, 2026. Сва права задржана.' Official materials "
                     "(Zakon o autorskom i srodnim pravima, čl. 6); research use only.",
    "pancevo.rs": "No licence or terms stated on site. Official materials of a local "
                  "self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "ekologija.gov.rs": "Site footer: '© 2026 Република Србија Министарство заштите животне средине'; "
                        "no reuse licence stated. Official materials (Zakon o autorskom i srodnim "
                        "pravima, čl. 6).",
    "fiskalnisavet.rs": "Site footer: licensed under Creative Commons Autorstvo-Nekomercijalno-Bez "
                        "prerade 3.0 Srbija (CC BY-NC-ND 3.0 RS).",
    "socijalnoukljucivanje.gov.rs": "Site footer: '© 2026 Copyright Inkluzija'; no reuse licence "
                                    "stated. Publications of a Government of Serbia unit; research "
                                    "use only.",
    "putevi-srbije.rs": "No licence or terms stated on site. Documents of a state-owned public "
                        "enterprise; research use only.",
    "srbijagas.com": "Site footer: '© 2019 - 2026 • Сва права задржана'. Documents of a state-owned "
                     "public enterprise; research use only.",
    "pirot.rs": "No licence or terms stated on site. Official materials of a local self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "krusevac.ls.gov.rs": "No licence or terms stated on site. Official materials of a local self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "kula.rs": "No licence or terms stated on site. Official materials of a local self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "bor.rs": "No licence or terms stated on site. Official materials of a local self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "pozarevac.rs": "No licence or terms stated on site. Official materials of a local self-government (Zakon o autorskom i srodnim pravima, čl. 6).",
    "infrazs.rs": "No licence or terms stated on site. Documents of a state-owned company; "
                  "research use only.",
}
SHORT = {"parlament.gov.rs": "parl", "ujn.gov.rs": "ujn", "kraljevo.rs": "kv",
         "cacak.org.rs": "cac", "vranje.org.rs": "vr", "pancevo.rs": "pa", "ekologija.gov.rs": "eko",
         "fiskalnisavet.rs": "fs", "socijalnoukljucivanje.gov.rs": "sipru",
         "putevi-srbije.rs": "puts", "srbijagas.com": "sgas", "infrazs.rs": "izs",
         "pirot.rs": "pi", "krusevac.ls.gov.rs": "ks", "kula.rs": "ku", "bor.rs": "bor",
         "pozarevac.rs": "po"}

CYR = re.compile(r"[Ѐ-ӿ]")
LAT = re.compile(r"[A-Za-zČĆŽŠĐčćžšđ]")
SR_LAT_WORDS = {"je", "i", "u", "na", "se", "za", "od", "da", "o", "sa", "ili", "su", "koji", "kao",
                "broj", "člana", "član", "godine", "grada", "republike", "srbije", "zakona", "po"}
SR_CYR_WORDS = {"је", "и", "у", "на", "се", "за", "од", "да", "о", "са", "или", "су", "који", "као",
                "број", "члана", "члан", "године", "града", "републике", "србије", "закона", "по"}
EN_WORDS = {"the", "and", "of", "to", "in", "is", "for", "with", "that", "on"}
NON_SR_CYR = re.compile(r"[ыэъёЫЭЪЁіїєґІЇЄҐ]")
YU_FONT = re.compile(r"[\^~{}|`@\[\]\\]")       # legacy YUSCII glyph slots for čćšžđ
JMBG = re.compile(r"(?<!\d)\d{13}(?!\d)")
URL_EMAIL = re.compile(r"\S+@\S+|\b(?:https?://|www\.)\S+", re.I)
YU_IN_WORD = re.compile(r"[A-Za-z][@|{}~^`\[\]\\][A-Za-z]")   # "SLU@BENI", "potvr|ivawe"
NON_SR_LAT = re.compile(r"[wqxyWQXY]")                            # not in the Serbian Latin alphabet
# "Бојовић Љубу из Краљева": two capitalised words followed by "из/iz <Place>" names a person
PERSON_FROM = re.compile(r"\b[A-ZČĆŽŠĐА-ЯЂЈЉЊЋЏ][a-zčćžšđа-яђјљњћџ]+ [A-ZČĆŽŠĐА-ЯЂЈЉЊЋЏ][a-zčćžšđа-яђјљњћџ]+ (?:из|iz) [A-ZČĆŽŠĐА-ЯЂЈЉЊЋЏ]")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


# ---------------------------------------------------------------- page checks

def page_stats(page: pymupdf.Page) -> dict:
    text = page.get_text()
    nonspace = [c for c in text if not c.isspace()]
    letters = [c for c in nonspace if c.isalpha()]
    cyr = sum(bool(CYR.match(c)) for c in letters)
    lat = sum(bool(LAT.match(c)) for c in letters)
    words = [w.lower() for w in WORD.findall(text)]
    wc = Counter(words)
    nw = max(len(words), 1)
    area = abs(page.rect)
    img_cover = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        img_cover = max(img_cover, abs(r) / area if area else 0)
    clean = URL_EMAIL.sub(" ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    digits = sum(c.isdigit() for c in nonspace)
    short_lines = sum(len(ln) < 20 for ln in lines) / max(len(lines), 1)
    return dict(
        chars=len(nonspace),
        letter_frac=len(letters) / max(len(nonspace), 1),
        digit_frac=digits / max(len(nonspace), 1),
        cyr=cyr, lat=lat,
        sr_hits=sum(wc[w] for w in (SR_CYR_WORDS | SR_LAT_WORDS)) / nw,
        en_hits=sum(wc[w] for w in EN_WORDS) / nw,
        non_sr_cyr=len(NON_SR_CYR.findall(text)),
        yu=len(YU_FONT.findall(text)) / max(len(letters), 1),
        bad_glyph=(text.count("�") + sum(0xE000 <= ord(c) <= 0xF8FF for c in text)) / max(len(nonspace), 1),
        img_cover=img_cover,
        jmbg=bool(JMBG.search(text.replace(" ", ""))),
        yu_words=len(YU_IN_WORD.findall(clean)),
        non_sr_lat=len(NON_SR_LAT.findall(clean)) / max(lat, 1),
        person=bool(PERSON_FROM.search(" ".join(text.split()))),
        short_lines=short_lines,
        n_lines=len(lines),
    )


def judge(s: dict, min_chars: int = 500) -> tuple[bool, str]:
    """Is this page usable? Returns (ok, reason or script)."""
    if s["img_cover"] > 0.6:
        return False, "scan image"
    if s["chars"] < min_chars:
        return False, "too little text"
    if s["letter_frac"] < 0.6:
        return False, "not mostly letters"
    if s["bad_glyph"] > 0.01 or s["yu"] > 0.02 or s["yu_words"] >= 2:
        return False, "broken font encoding"
    if s["jmbg"]:
        return False, "personal id number"
    if s["en_hits"] > 0.08:
        return False, "english"
    if s["sr_hits"] < 0.06:
        return False, "not serbian (stopwords)"
    tot = s["cyr"] + s["lat"]
    if s["cyr"] / tot >= 0.75:
        if s["non_sr_cyr"] > 3:
            return False, "non-serbian cyrillic"
        return True, "cyrillic"
    if s["lat"] / tot >= 0.75:
        if s["non_sr_lat"] > 0.015:
            return False, "legacy YU font or foreign latin"
        return True, "latin"
    return False, "mixed script"


def table_like(s: dict) -> bool:
    return s["digit_frac"] > 0.2 or s["short_lines"] > 0.6


# ---------------------------------------------------------------- selection

def raw_name(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:12] + ".pdf"


def host_key(url: str) -> str:
    host = urllib.parse.urlsplit(url).hostname or ""
    return next((k for k in SHORT if host.endswith(k)), host)


GENRE_RULES = [  # first match wins; tried on the link title, then the file name
    ("municipal_decision", r"\b(акти|akti)\b.*\b(седниц|sednic)"),
    ("minutes", r"\b(записник|zapisnik)"),
    ("letter", r"\b(допис|dopis)\b"),
    ("decision", r"^\s*(закључак|zaključak|zakljucak)\b"),
    ("form", r"\b(образац|obrazac|пријава|prijava|захтев за|zahtev za|модел изјаве|model izjave)\b"),
    ("law", r"^\s*(предлог\s+)?(закон|zakon)\b"),
    ("regulation", r"\b(правилник|pravilnik|уредб|uredb|упутств|uputstv|правила|pravila|колективни уговор)"),
    ("procurement", r"набав|nabav|конкурсн[аеу] документациј|konkursn[aeu] dokumentacij|понуд|ponud"),
    ("report", r"\b(извешта|izvešta|izvesta|средњорочни план|srednjoročni plan|стратегиј|strategij)"),
    ("notice", r"\b(обавештењ|obaveštenj|obavestenj|јавни позив|javni poziv|конкурс|konkurs|оглас|oglas|допис|dopis)"),
    ("decision", r"\b(одлук|odluk|решењ|rešenj|resenj|закључак|zaključak|zakljucak)"),
]
FORM_HEAD = re.compile(r"^\s*(ОБРАЗАЦ|OBRAZAC|Образац|Obrazac|ИЗЈАВА|IZJAVA|ЗАХТЕВ|ZAHTEV|ПРИЈАВА|PRIJAVA)\b")


def is_form_page(text: str) -> bool:
    """A page that is a blank form (often inside tender documentation): heading 'ОБРАЗАЦ ...'."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:6]
    return any(FORM_HEAD.match(ln) for ln in lines)


MUNICIPAL = ("kraljevo.rs", "cacak.org.rs", "vranje.org.rs", "pancevo.rs", "pirot.rs",
             "krusevac.ls.gov.rs", "kula.rs", "bor.rs", "pozarevac.rs")


def genre_of(rec: dict) -> str:
    """Genre from the link title or file name; else the default recorded for the listing page."""
    title = rec["title"] if rec["title"] not in ("", "Преузмите", "ПДФ", "ОВДЕ") else ""
    stem = Path(urllib.parse.unquote(rec["url"])).stem.replace("-", " ").replace("_", " ")
    for text in (title, stem):
        t = text.lower()
        for g, pat in GENRE_RULES:
            if re.search(pat, t):
                if g == "decision" and host_key(rec["url"]) in MUNICIPAL:
                    return "municipal_decision"
                return g
    return rec.get("genre") or "other"


# documents kept per host, so no single publisher dominates; Latin-script publishers get more room
MAX_DOCS = {"parl": 12, "ujn": 12, "kv": 20, "cac": 9, "vr": 10, "eko": 8, "pa": 6, "fs": 3,
            "sipru": 15, "puts": 3, "sgas": 5, "izs": 3}


def select(log: Path, raw: Path, out_csv: Path, max_pages: int = 3, test_frac: float = 0.3,
           seed: int = 0, extend: bool = False, max_docs: dict | None = None) -> None:
    """Check text layers, pick pages and split by document into `out_csv`.

    With `extend`, rows already in `out_csv` are kept unchanged (test/ is frozen) and only
    documents not yet in it are added, all to train.
    """
    caps = dict(MAX_DOCS, **(max_docs or {}))
    recs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r.get("status") == "ok"]
    rng = random.Random(seed)
    old = read_rows(out_csv) if extend and out_csv.exists() else []
    docs, reasons, seen_sha = defaultdict(list), Counter(), {r["sha256"] for r in old}
    seen_text = set()
    for r in old:
        path = raw / raw_name(r["source_url"])
        if path.exists():
            seen_text.add(text_key(pymupdf.open(path)[int(r["page"]) - 1].get_text()))
    old_per_host = Counter(r["file"].split("_")[0] for r in {r["sha256"]: r for r in old}.values())
    for r in recs:
        if r["sha256"] in seen_sha:
            continue  # same file linked from two pages
        seen_sha.add(r["sha256"])
        try:
            doc = pymupdf.open(raw / r["file"])
        except Exception:
            reasons["unreadable document"] += 1
            continue
        good, pii = [], False
        for i, page in enumerate(doc):
            if i >= 60:
                break
            s = page_stats(page)
            ok, why = judge(s)
            pii |= s["jmbg"] or s["person"]
            if ok:
                good.append((i, why, s))
            else:
                reasons[why] += 1
        if pii:
            reasons["document dropped: personal data (id number or named person)"] += 1
            continue
        if not good:
            reasons["document dropped: no usable page"] += 1
            continue
        # first good page (letterhead, title), one blank-form page if the document has any,
        # then pages spread over the rest
        keep = [good[0]]
        forms = [g for g in good[1:] if is_form_page(doc[g[0]].get_text())]
        if forms and max_pages > 1:
            keep.append(rng.choice(forms))
        rest = [g for g in good[1:] if g not in keep]
        if rest and max_pages > len(keep):
            idx = sorted(rng.sample(range(len(rest)), min(max_pages - len(keep), len(rest))))
            keep += [rest[k] for k in idx]
        keep.sort(key=lambda g: g[0])
        page_form = {g[0]: is_form_page(doc[g[0]].get_text()) for g in keep}
        hk = host_key(r["url"])
        short = SHORT.get(hk, "x")
        sid = f"{short}_{r['sha256'][:8]}"
        genre = genre_of(r)
        docs[short].append([dict(file=f"{sid}_p{i + 1}.pdf", split="", source_url=r["url"],
                                 landing_page=r["landing"], publisher=r["publisher"],
                                 title=r["title"], genre="form" if page_form[i] else genre,
                                 doc_genre=genre, script=script, page=i + 1,
                                 chars=s["chars"], table_like=int(table_like(s)),
                                 sha256=r["sha256"], license=LICENSE.get(hk, ""))
                            for i, script, s in keep])
    rows = []
    for short, lst in sorted(docs.items()):
        # round-robin over genres so a capped publisher still contributes every genre it has
        by_genre = defaultdict(list)
        for d in lst:
            by_genre[d[0]["doc_genre"]].append(d)
        for g in by_genre.values():
            rng.shuffle(g)
        order = []
        while any(by_genre.values()):
            for g in sorted(by_genre):
                if by_genre[g]:
                    order.append(by_genre[g].pop())
        # Latin-script documents are scarce in official Serbian sources: keep them first
        order.sort(key=lambda d: Counter(r["script"] for r in d).most_common(1)[0][0] != "latin")
        cap = max(caps.get(short, 5) - old_per_host[short], 0)
        taken = 0
        for d in order:
            if taken >= cap:
                reasons[f"document over {short} cap"] += 1
                continue
            # drop pages whose text repeats one already kept (blank templates published twice)
            fresh = []
            for row in d:
                key = text_key(pymupdf.open(raw / raw_name(row["source_url"]))[row["page"] - 1].get_text())
                if key in seen_text:
                    reasons["near-duplicate page"] += 1
                    continue
                seen_text.add(key)
                fresh.append(row)
            if fresh:
                rows += fresh
                taken += 1
    if extend:
        for r in rows:
            r["split"] = "train"
    else:
        split_by_document(rows, test_frac, seed)
    rows = old + rows
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pages from {len({r['sha256'] for r in rows})} documents -> {out_csv}"
          f" ({len(old)} pages kept from before)")
    print("rejected:", dict(reasons))


def text_key(text: str) -> str:
    """Normalised start of a page's text, to spot the same template page in two documents."""
    return " ".join(WORD.findall(text.lower()))[:400]


def split_by_document(rows: list[dict], test_frac: float, seed: int) -> None:
    """Assign whole documents to train/test, stratified by (majority script, genre)."""
    docs = defaultdict(list)
    for r in rows:
        docs[r["sha256"]].append(r)
    strata = defaultdict(list)
    for sha, rs in docs.items():
        script = Counter(r["script"] for r in rs).most_common(1)[0][0]
        strata[(script, rs[0]["doc_genre"])].append(sha)
    rng = random.Random(seed)
    test = set()
    carry = 0.0
    for key in sorted(strata):
        shas = sorted(strata[key])
        rng.shuffle(shas)
        want = len(shas) * test_frac + carry
        n = int(round(want)) if len(shas) > 1 else (1 if want >= 0.5 else 0)
        carry = want - n
        test.update(shas[:n])
    for r in rows:
        r["split"] = "test" if r["sha256"] in test else "train"


# ---------------------------------------------------------------- reproduce

def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fetch(sources: Path, raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    urls = {}
    for r in read_rows(sources):
        urls[r["source_url"]] = r["sha256"]
    for k, (url, sha) in enumerate(sorted(urls.items())):
        path = raw / raw_name(url)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            continue
        req = urllib.request.Request(urllib.parse.quote(url, safe=":/?=&%#+~@!$,;"),
                                     headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read(int(26e6))
        except Exception as e:  # sites move files; report and continue
            print(f"FAIL {url}: {e}")
            continue
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            print(f"WARN content changed since recording: {url}")
        path.write_bytes(data)
        print(f"[{k + 1}/{len(urls)}] {url}")
        time.sleep(MIN_INTERVAL)


def build(sources: Path, raw: Path, out: Path) -> None:
    rows = read_rows(sources)
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for r in rows:
        dest = out / r["split"] / r["file"]
        if dest.exists():
            continue  # never rewrite pages already written (test/ is frozen)
        path = raw / raw_name(r["source_url"])
        if not path.exists():
            print(f"missing raw file for {r['file']}")
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            print(f"WARN {r['file']}: raw file differs from recorded sha256; page may differ")
        src = pymupdf.open(path)
        one = pymupdf.open()
        one.insert_pdf(src, from_page=int(r["page"]) - 1, to_page=int(r["page"]) - 1)
        one.save(dest, garbage=4, deflate=True, clean=True)
        n += 1
    print(f"wrote {n} single-page PDFs under {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch", help="download the source PDFs listed in sources.csv")
    a.add_argument("sources", type=Path)
    a.add_argument("raw", type=Path)
    b = sub.add_parser("build", help="cut recorded pages into single-page PDFs by split")
    b.add_argument("sources", type=Path)
    b.add_argument("raw", type=Path)
    b.add_argument("out", type=Path)
    c = sub.add_parser("select", help="check text layers, pick pages and split into sources.csv")
    c.add_argument("log", type=Path)
    c.add_argument("raw", type=Path)
    c.add_argument("out_csv", type=Path)
    c.add_argument("--max-pages", type=int, default=3)
    c.add_argument("--test-frac", type=float, default=0.3)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--extend", action="store_true",
                   help="keep rows already in out_csv (test frozen); add new documents to train")
    c.add_argument("--cap", action="append", default=[], metavar="HOST=N",
                   help="override documents per host short id, e.g. --cap kv=30")
    args = ap.parse_args()
    if args.cmd == "fetch":
        fetch(args.sources, args.raw)
    elif args.cmd == "build":
        build(args.sources, args.raw, args.out)
    else:
        caps = {k: int(v) for k, v in (c.split("=") for c in args.cap)}
        select(args.log, args.raw, args.out_csv, args.max_pages, args.test_frac, args.seed,
               args.extend, caps)


if __name__ == "__main__":
    main()
