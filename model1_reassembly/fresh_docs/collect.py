"""Fresh Serbian official documents, never used in any training, dev or test set: a new
real-document test of the shredder-robust EdgeNet (docs/fresh_docs_test.md).

    # 1. find PDF links: bounded breadth-first crawl of one site (HTML pages only)
    python -I model1_reassembly/fresh_docs/collect.py crawl <start_url> <links.jsonl> [--max-pages 500] [--prefix /akti/]
    # 2. download them (one PDF per acted document; Cyrillic or Latin version chosen by hash)
    python -I model1_reassembly/fresh_docs/collect.py fetch <links.jsonl> <raw_dir> <downloads.jsonl> [--max 900]
    # 3. pick pages: sr_gov.judge, privacy rules, no overlap with any earlier corpus, ~50/50 script
    python -I model1_reassembly/fresh_docs/collect.py select <downloads.jsonl> <raw_dir> <out_dir> [--docs 500 --pages 2]

Polite: one request per 1.1 s per site, robots.txt honoured, a research User-Agent. Downloads
are untrusted: parsed with pymupdf only (run under python -I), never executed. Overlap with
earlier corpora is checked by URL, by file SHA256 and by page text (sr_gov.text_key) against
data/external/sr_gov/meta/downloads.jsonl and every sources.csv under data/."""
import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import pymupdf  # noqa: E402

from strip.datasets.sr_gov import UA, judge, page_stats, table_like, text_key, is_form_page  # noqa: E402

GAP = 1.1
_last = {}


def get(url: str, timeout: int = 60) -> bytes:
    host = urllib.parse.urlsplit(url).netloc
    wait = GAP - (time.time() - _last.get(host, 0))
    if wait > 0:
        time.sleep(wait)
    _last[host] = time.time()
    s = urllib.parse.urlsplit(url)                       # IRI -> URI (Cyrillic paths)
    url = urllib.parse.urlunsplit((s.scheme, s.netloc, urllib.parse.quote(urllib.parse.unquote(s.path)),
                                   urllib.parse.quote(urllib.parse.unquote(s.query), safe="=&"), ""))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout).read()


def robots(url: str) -> urllib.robotparser.RobotFileParser:
    s = urllib.parse.urlsplit(url)
    rp = urllib.robotparser.RobotFileParser(f"{s.scheme}://{s.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        rp.parse([])
    return rp


HREF = re.compile(r'<a\b[^>]*?href="([^"#]+)"[^>]*>(.*?)</a>', re.I | re.S)
TAG = re.compile(r"<[^>]+>")
# an HTML page: .html/.htm/.php/.aspx (parlament.gov.rs paginates as '.html.10'), or no extension
PAGE = re.compile(r"(\.(html?|php|aspx?)(\.\d+)?|/[^./]*)$", re.I)


def crawl(start: str, out: Path, max_pages: int, prefix: str | None) -> None:
    rp = robots(start)
    host = urllib.parse.urlsplit(start).netloc
    seen, queue, n, pdfs = {start}, deque([start]), 0, {}
    with out.open("a") as f:
        while queue and n < max_pages:
            url = queue.popleft()
            if not rp.can_fetch(UA, url):
                continue
            try:
                html = get(url).decode("utf-8", "replace")
            except Exception as e:
                print("ERR", url, type(e).__name__, flush=True)
                continue
            n += 1
            for href, text in HREF.findall(html):
                u = urllib.parse.urljoin(url, href.strip())
                s = urllib.parse.urlsplit(u)
                if s.netloc != host:
                    continue
                if s.path.lower().endswith(".pdf"):
                    if u not in pdfs:
                        pdfs[u] = 1
                        f.write(json.dumps({"url": u, "title": " ".join(TAG.sub(" ", text).split())[:200],
                                            "landing": url}, ensure_ascii=False) + "\n")
                elif PAGE.search(s.path) and u not in seen \
                        and (prefix is None or s.path.startswith(prefix)):
                    seen.add(u)
                    queue.append(u)
            if n % 25 == 0:
                print(f"{n} pages, {len(pdfs)} pdf links, queue {len(queue)}", flush=True)
    print(f"done: {n} pages, {len(pdfs)} pdf links", flush=True)


def act_key(url: str) -> str:
    """The same act published in both scripts (parlament.gov.rs: files/cir/... and files/lat/...,
    'X - Lat..pdf' / 'X.pdf') maps to one key."""
    p = urllib.parse.unquote(urllib.parse.urlsplit(url).path).lower()
    p = re.sub(r"/files/(cir|lat)/", "/files/", p)
    p = re.sub(r"[\s_-]*(lat|latinica|cir|cirilica)\.*\.pdf$", ".pdf", p)
    return p


def old_corpus() -> tuple[set, set]:
    """URLs and file hashes of every earlier corpus."""
    urls, shas = set(), set()
    log = ROOT / "data/external/sr_gov/meta/downloads.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                urls.add(r.get("url")); shas.add(r.get("sha256"))
    for csv in (ROOT / "data").glob("*/sources.csv"):
        for line in csv.read_text().splitlines()[1:]:
            for tok in line.split(","):
                if tok.startswith("http"):
                    urls.add(tok)
                elif re.fullmatch(r"[0-9a-f]{64}", tok):
                    shas.add(tok)
    return urls, shas


def fetch(links: Path, raw: Path, out: Path, max_n: int, prefer: str | None = None) -> None:
    """prefer "lat" / "cir": take that version of an act when it exists (to balance the scripts);
    otherwise one version by the act's hash. An act already in <out> (any version) is skipped."""
    raw.mkdir(parents=True, exist_ok=True)
    old_urls, old_sha = old_corpus()
    recs = [json.loads(l) for l in links.read_text().splitlines() if l.strip()]
    by_act = {}
    for r in recs:
        by_act.setdefault(act_key(r["url"]), []).append(r)
    old = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
    done, done_acts = {r["url"] for r in old}, {r.get("act") for r in old}
    acts = sorted(by_act)
    random.Random(0).shuffle(acts)
    rps, n = {}, 0
    with out.open("a") as f:
        for a in acts:
            if n >= max_n:
                break
            versions = sorted(by_act[a], key=lambda r: r["url"])
            if any(v["url"] in old_urls for v in versions):
                continue
            # one version per act: Latin or Cyrillic by the act's hash, so scripts split ~50/50
            is_lat = lambda v: "/lat/" in v["url"].lower() or "lat." in v["url"].lower()
            want_lat = prefer == "lat" if prefer else int(hashlib.sha1(a.encode()).hexdigest(), 16) % 2 == 1
            pick = [v for v in versions if is_lat(v) == want_lat]
            if prefer and not pick:
                continue
            r = (pick or versions)[0]
            if a in done_acts:
                if r["url"] in done:
                    n += 1
                continue
            host = urllib.parse.urlsplit(r["url"]).netloc
            rp = rps.setdefault(host, robots(r["url"]))
            if not rp.can_fetch(UA, r["url"]):
                continue
            rec = dict(r, act=a, file=hashlib.sha1(r["url"].encode()).hexdigest()[:12] + ".pdf")
            try:
                data = get(r["url"])
                sha = hashlib.sha256(data).hexdigest()
                if sha in old_sha:
                    rec.update(status="old_corpus", sha256=sha)
                elif not data.startswith(b"%PDF"):
                    rec.update(status="not_pdf")
                else:
                    (raw / rec["file"]).write_bytes(data)
                    rec.update(status="ok", sha256=sha, bytes=len(data))
                    n += 1
            except Exception as e:
                rec.update(status=f"error {type(e).__name__}")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"{n} downloaded", flush=True)
    print(f"done: {n} downloaded", flush=True)


def old_texts() -> set:
    keys = set()
    for d in ("sr_gov_pdfs/train", "sr_gov_pdfs/test", "sr_pile10k_pdfs", "train_pdfs"):
        for p in sorted((ROOT / "data" / d).glob("*.pdf")):
            try:
                with pymupdf.open(p) as doc:
                    keys.add(text_key(doc[0].get_text()))
            except Exception:
                pass
    return keys


def select(log: Path, raw: Path, out: Path, n_docs: int, max_pages: int) -> None:
    recs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r.get("status") == "ok"]
    seen_text, reasons, rows = old_texts(), Counter(), []
    print(f"{len(seen_text)} page texts in earlier corpora", flush=True)
    seen_sha = set()
    for r in recs:
        if r["sha256"] in seen_sha:
            reasons["duplicate file"] += 1
            continue
        seen_sha.add(r["sha256"])
        try:
            doc = pymupdf.open(raw / r["file"])
        except Exception:
            reasons["unreadable"] += 1
            continue
        stats = [page_stats(p) for p in doc]
        if any(s["jmbg"] or s["person"] for s in stats):
            reasons["privacy: personal id or private person"] += 1
            continue
        good = []
        for i, (p, s) in enumerate(zip(doc, stats)):
            ok, why = judge(s)
            text = p.get_text()
            if ok and is_form_page(text):
                ok, why = False, "blank form"
            if ok and text_key(text) in seen_text:
                ok, why = False, "page text seen before"
            if not ok:
                reasons[why] += 1
                continue
            good.append((i, why, s, text))
        if not good:
            continue
        script = Counter(g[1] for g in good).most_common(1)[0][0]
        good = [g for g in good if g[1] == script]
        rows.append({"rec": r, "script": script, "pages": good, "doc": doc})
    # balance the scripts, then cap
    rng = random.Random(0)
    rng.shuffle(rows)
    by = {"cyrillic": [x for x in rows if x["script"] == "cyrillic"], "latin": [x for x in rows if x["script"] == "latin"]}
    half = n_docs // 2
    take = by["cyrillic"][:half] + by["latin"][:half]
    if len(take) < n_docs:                       # one script short: fill from the other, report it
        rest = by["cyrillic"][half:] + by["latin"][half:]
        take += rest[:n_docs - len(take)]
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for x in take:
        r = x["rec"]
        prefix = hashlib.sha1(r["act"].encode()).hexdigest()[:8]
        pages = x["pages"] if len(x["pages"]) <= max_pages else rng.sample(x["pages"], max_pages)
        for i, script, s, text in sorted(pages, key=lambda g: g[0]):
            seen_text.add(text_key(text))
            name = f"fr_{prefix}_p{i + 1}.pdf"
            single = pymupdf.open()
            single.insert_pdf(x["doc"], from_page=i, to_page=i)
            single.save(out / name)
            meta.append({"file": name, "doc": f"fr_{prefix}", "source_url": r["url"], "landing": r.get("landing"),
                         "title": r.get("title"), "script": script, "page": i + 1, "chars": s["chars"],
                         "table_like": int(table_like(s)), "sha256": r["sha256"]})
    (out / "sources.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    c = Counter(m["script"] for m in meta)
    d = Counter(x["script"] for x in take)
    print(json.dumps({"docs": len(take), "docs_by_script": d, "pages": len(meta), "pages_by_script": c,
                      "dropped": reasons.most_common()}, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl"); c.add_argument("start"); c.add_argument("out", type=Path)
    c.add_argument("--max-pages", type=int, default=500); c.add_argument("--prefix")
    f = sub.add_parser("fetch"); f.add_argument("links", type=Path); f.add_argument("raw", type=Path)
    f.add_argument("out", type=Path); f.add_argument("--max", type=int, default=900)
    f.add_argument("--prefer", choices=["lat", "cir"])
    s = sub.add_parser("select"); s.add_argument("log", type=Path); s.add_argument("raw", type=Path)
    s.add_argument("out", type=Path); s.add_argument("--docs", type=int, default=500); s.add_argument("--pages", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "crawl":
        crawl(a.start, a.out, a.max_pages, a.prefix)
    elif a.cmd == "fetch":
        fetch(a.links, a.raw, a.out, a.max, a.prefer)
    else:
        select(a.log, a.raw, a.out, a.docs, a.pages)


if __name__ == "__main__":
    main()
