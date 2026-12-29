"""Discover literature, resolve available article files and record resumable acquisition rounds."""
import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from http.client import HTTPException
import json
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from source_store import Store

CROSSREF = "https://api.crossref.org/works"
UNPAYWALL = "https://api.unpaywall.org/v2/"
USER_AGENT = "MetallurgyDB-SourceResearcher/1.3"
MIB = 1024 * 1024
FAILURES = (ValueError, OSError, HTTPException)
SCHEMA = """
CREATE TABLE IF NOT EXISTS acquisition_runs(
    id INTEGER PRIMARY KEY, provider TEXT NOT NULL, query TEXT NOT NULL,
    requested INTEGER NOT NULL, started_utc TEXT NOT NULL, ended_utc TEXT,
    status TEXT NOT NULL, provider_total INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS acquisition_hits(
    run_id INTEGER NOT NULL REFERENCES acquisition_runs(id), rank INTEGER NOT NULL,
    citekey TEXT REFERENCES sources(citekey), url TEXT NOT NULL,
    metadata_json TEXT NOT NULL, detail TEXT, PRIMARY KEY(run_id,rank));
"""


def utc():
    return datetime.now(timezone.utc).isoformat()


def web_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password:
        raise ValueError("expected an HTTP(S) URL without embedded credentials")
    return url


class WebRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, web_url(newurl))


class Client:
    def __init__(self, timeout=15):
        self.timeout = timeout
        self.opener = build_opener(WebRedirect())
        self.last = {}

    def read(self, url, accept, cap):
        host = urlsplit(web_url(url)).hostname
        req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
        for attempt in range(2):
            time.sleep(max(0, self.last.get(host, 0) + 0.4 - time.monotonic()))
            self.last[host] = time.monotonic()
            try:
                with self.opener.open(req, timeout=self.timeout) as response:
                    advertised = response.headers.get("Content-Length", "")
                    if advertised.isdigit() and int(advertised) > cap:
                        raise ValueError("file exceeds size limit")
                    data = response.read(cap + 1)
                    if len(data) > cap:
                        raise ValueError("file exceeds size limit")
                    return data, web_url(response.geturl()), response.headers.get_content_type()
            except HTTPError as exc:
                with exc:
                    if attempt or exc.code not in (429, 500, 502, 503, 504):
                        raise ValueError(f"HTTP {exc.code}") from exc
                    header = exc.headers.get("Retry-After", "1")
                    if header.isdigit():
                        delay = int(header)
                    else:
                        try:
                            delay = max(0, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
                        except (ValueError, TypeError, OverflowError):
                            delay = 1
                    if delay > 10:
                        raise ValueError(f"HTTP {exc.code}, retry in {delay:.0f}s") from exc
                    time.sleep(delay)
            except (TimeoutError, URLError) as exc:
                if attempt:
                    raise ValueError(f"network error: {getattr(exc, 'reason', exc)}") from exc

    def json(self, url):
        value = json.loads(self.read(url, "application/json", 12 * MIB)[0])
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value


def with_contact(url, email, parameter):
    return url + ("&" if "?" in url else "?") + urlencode({parameter: email}) if email else url


def crossref_doi(doi):
    return CROSSREF + "/" + quote(doi, safe="")


def crossref(client, url, email):
    data = client.json(with_contact(url, email, "mailto"))
    if data.get("status") != "ok" or not isinstance(data.get("message"), dict):
        raise ValueError("unexpected Crossref metadata")
    return data["message"]


def title_text(item):
    title = item.get("title") or [item.get("article-title") or item.get("volume-title") or ""]
    if isinstance(title, list):
        title = title[0]
    return unescape(re.sub(r"<[^>]+>", "", str(title))).strip()


def register_hit(store, item):
    title = title_text(item)
    if not title:
        raise ValueError("reference lacks a usable title; resolve its bibliographic metadata")
    authors = item.get("author", "")
    if isinstance(authors, list):
        authors = "; ".join(" ".join(filter(None, [a.get("given"), a.get("family")])) or a.get("name", "")
                            for a in authors if isinstance(a, dict))
    dates = (item.get("published") or {}).get("date-parts") or [[]]
    year = dates[0][0] if dates and dates[0] else item.get("year", "")
    journal = item.get("container-title") or item.get("journal-title") or ""
    if isinstance(journal, list):
        journal = journal[0]
    doi = item.get("DOI")
    return store.add(title=title, doi=doi, authors=authors, year=str(year or ""), journal=journal,
                     url=item.get("URL") or ("https://doi.org/" + doi if doi else ""), priority="screening")


def search_pages(client, query, limit, page_size, email):
    offset = 0
    while offset < limit:
        size = min(page_size, limit - offset)
        fields = {"query.bibliographic": query, "sort": "relevance", "rows": size, "offset": offset}
        url = CROSSREF + "?" + urlencode(fields)
        page = crossref(client, url, email)
        items = page.get("items")
        if not isinstance(items, list):
            raise ValueError("Crossref response lacks search results")
        yield page.get("total-results"), url, items
        offset += len(items)
        if len(items) < size or offset >= (page.get("total-results") or limit):
            break


def reference_pages(client, source, limit, email):
    if not source["doi"]:
        raise ValueError("source lacks DOI; read its bibliography in the local full text")
    url = crossref_doi(source["doi"])
    items = crossref(client, url, email).get("reference") or []
    if not isinstance(items, list):
        raise ValueError("Crossref references are unavailable")
    yield len(items), url, items[:limit]


def discover(store, client, args):
    is_search = args.cmd == "search"
    query = args.query if is_search else args.key
    provider = "Crossref/search" if is_search else "Crossref/references"
    cur = store.con.execute(
        "INSERT INTO acquisition_runs(provider,query,requested,started_utc,status) VALUES (?,?,?,?,?)",
        (provider, query, args.limit, utc(), "in_progress"))
    run_id = cur.lastrowid
    store.con.commit()
    rank = matched = 0
    total = None
    status, reason = "completed", ""
    try:
        if is_search:
            pages = search_pages(client, query, args.limit, args.page_size, args.email)
        else:
            source = store.con.execute("SELECT * FROM sources WHERE citekey=?", (query,)).fetchone()
            if not source:
                raise ValueError("unknown citekey")
            pages = reference_pages(client, source, args.limit, args.email)
        for total, url, items in pages:
            for item in items:
                rank += 1
                raw = json.dumps(item, ensure_ascii=False)
                citekey, detail = None, ""
                try:
                    if not isinstance(item, dict):
                        raise ValueError("unstructured result")
                    if not is_search and item.get("DOI") and not title_text(item):
                        item = crossref(client, crossref_doi(item["DOI"]), args.email)
                    citekey = register_hit(store, item)
                    matched += 1
                except FAILURES as exc:
                    detail = str(exc)
                with store.con:
                    store.con.execute("INSERT INTO acquisition_hits VALUES (?,?,?,?,?,?)",
                                      (run_id, rank, citekey, url, raw, detail))
    except FAILURES as exc:
        status, reason = "partial", str(exc)
    with store.con:
        store.con.execute("UPDATE acquisition_runs SET status=?,ended_utc=?,provider_total=?,detail=? WHERE id=?",
                          (status, utc(), total, reason, run_id))
    return {"run": run_id, "status": status, "hits": rank, "registered_hits": matched,
            "unresolved_metadata": rank - matched, "provider_total": total, "reason": reason}


class PDFLinks(HTMLParser):
    """Read publisher-declared article file links, including relative HTML URLs."""
    def __init__(self):
        super().__init__()
        self.links = []
        self.base = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        label = (attrs.get("name") or attrs.get("property") or "").lower()
        mime = (attrs.get("type") or "").lower()
        if tag == "base" and not self.base:
            self.base = attrs.get("href")
        elif tag == "meta" and label in ("citation_pdf_url", "wkhealth_pdf_url"):
            self.links.append(attrs.get("content"))
        elif tag == "link" and mime == "application/pdf" and "alternate" in (attrs.get("rel") or "").lower().split():
            self.links.append(attrs.get("href"))
        elif tag == "a":
            href = attrs.get("href") or ""
            if (attrs.get("title") or attrs.get("aria-label") or "").strip().lower() in (
                    "download pdf", "view pdf", "download article pdf", "article pdf"):
                self.links.append(href)


def words(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(text)).casefold()))


def bibliographic_doi(store, client, source, email):
    """Use an exact metadata match to try a route, retaining the originally registered identity."""
    key = source["citekey"]
    title = words(source["title"])
    author = words(source["authors"].split(";")[0])
    year = str(source["year"]).strip()
    params = {"query.bibliographic": " ".join(filter(None, [source["title"], author, year])),
              "rows": 5, "sort": "relevance"}
    url = CROSSREF + "?" + urlencode(params)
    try:
        records = crossref(client, url, email).get("items") or []
        matches = set()
        for rec in records:
            if words(title_text(rec)) != title or not year.isdigit() or not author:
                continue
            first = (rec.get("author") or [{}])[0]
            surname = words(first.get("family", ""))
            dates = [rec.get(field, {}).get("date-parts", [[]])[0] or []
                     for field in ("published", "published-print", "published-online")]
            if (surname and f" {surname} " in f" {author} " and any(str(v[0]) == year for v in dates if v)
                    and rec.get("DOI")):
                matches.add(rec["DOI"].lower().strip())
        if len(matches) == 1:
            doi = matches.pop()
            store.attempt(key, url, "bibliographic_match",
                          f"Exact title, first-author surname and year, one matching DOI: {doi}; route only")
            return doi
        store.attempt(key, url, "identity_unresolved",
                      f"Of {len(records)} ranked results, {len(matches)} distinct DOIs match title, first author and year")
    except FAILURES as exc:
        store.attempt(key, url, "lookup_failed", str(exc))
    return None


def resolve(store, client, source, email):
    key, doi = source["citekey"], source["doi"]
    if not doi:
        doi = bibliographic_doi(store, client, source, email)
    if doi and email:
        provider = UNPAYWALL + quote(doi, safe="")
        try:
            data = client.json(with_contact(provider, email, "email"))
            locations = [data.get("best_oa_location")] + (data.get("oa_locations") or [])
            for entry in locations:
                if isinstance(entry, dict):
                    for field in ("url_for_pdf", "url_for_landing_page", "url"):
                        if entry.get(field):
                            yield entry[field], "Unpaywall"
            store.attempt(key, provider, "lookup", "Unpaywall open-access locations checked")
        except FAILURES as exc:
            store.attempt(key, provider, "lookup_failed", str(exc))
    if doi:
        provider = crossref_doi(doi)
        try:
            data = crossref(client, provider, email)
            for link in data.get("link") or []:
                if isinstance(link, dict) and link.get("URL"):
                    yield link["URL"], "Crossref"
            if data.get("resource", {}).get("primary", {}).get("URL"):
                yield data["resource"]["primary"]["URL"], "Crossref publisher landing"
        except FAILURES as exc:
            store.attempt(key, provider, "lookup_failed", str(exc))
    if source["url"]:
        yield source["url"], "registered URL"
    if doi:
        yield "https://doi.org/" + quote(doi, safe="/"), "DOI"


def inspect(data, mime, landed, can_follow):
    prefix = data[:1024].strip().lower()
    if prefix.startswith(b"%pdf-"):
        return ".pdf", []
    if mime == "text/html" or re.search(br"<(?:!doctype\s+html|html)(?:[\s>])", prefix):
        links = []
        if can_follow:
            html = PDFLinks()
            html.feed(data.decode("utf-8", "replace"))
            base = urljoin(landed, html.base or "")
            links = [urljoin(base, link) for link in html.links if link]
        return ".html", links
    if "xml" in mime or prefix.startswith((b"<?xml", b"<article")):
        return ".xml", []
    raise ValueError(f"unsupported full-text response ({mime})")


def acquire_one(store, client, source, args):
    key = source["citekey"]
    local = store.con.execute(
        "SELECT 1 FROM artifacts WHERE citekey=? AND role='article' AND rejected=0 LIMIT 1", (key,)).fetchone()
    if local and not args.url:
        return "already_local"
    items = ((u, "explicit URL") for u in args.url) if args.url else resolve(store, client, source, args.email)
    seen = set()
    failures = []
    with TemporaryDirectory() as folder:
        for url, via in items:
            if not url or url in seen:
                continue
            seen.add(url)
            try:
                data, landed, mime = client.read(url, "application/pdf,application/xml,text/html,*/*;q=0.2",
                                                 args.max_mib * MIB)
                ext, links = inspect(data, mime, landed, True)
                for child in dict.fromkeys(links):
                    if child in seen:
                        continue
                    seen.add(child)
                    try:
                        pdf, pdf_url, pdf_mime = client.read(child, "application/pdf", args.max_mib * MIB)
                        pdf_ext, _ = inspect(pdf, pdf_mime, pdf_url, False)
                        if pdf_ext != ".pdf":
                            raise ValueError("declared PDF link did not return PDF")
                        save_article(store, folder, key, pdf, pdf_ext, pdf_url, via)
                        return "awaiting_verification"
                    except FAILURES as exc:
                        failures.append((child, str(exc)))
                        store.attempt(key, child, "unavailable", str(exc))
                # Full HTML or JATS remains usable when the publisher's PDF is unavailable.
                save_article(store, folder, key, data, ext, landed, via)
                return "awaiting_verification"
            except FAILURES as exc:
                failures.append((url, str(exc)))
                store.attempt(key, url, "unavailable", str(exc))
    prior = store.con.execute("SELECT url, detail FROM attempts WHERE citekey=? ORDER BY id DESC LIMIT 1", (key,)).fetchone()
    last_url, detail = failures[-1] if failures else ((prior["url"], prior["detail"]) if prior else
                                                       ("", "No available location or bibliographic match"))
    store.attempt(key, last_url, "manual_request", detail)
    return "manual_request"


def save_article(store, folder, key, data, ext, origin, via):
    candidate = Path(folder) / ("article" + ext)
    candidate.write_bytes(data)
    digest = store.attach(key, candidate, role="article", verified=False, origin=origin,
                          note=f"Candidate via {via}; check title, authors, DOI, version and completeness")
    row = store.con.execute("SELECT rejected FROM artifacts WHERE citekey=? AND role='article' AND sha256=?",
                            (key, digest)).fetchone()
    if row is None or row["rejected"]:
        raise ValueError("previously rejected copy")
    store.attempt(key, origin, "downloaded", "Full-text candidate sha256=" + digest)


def fetch(store, client, args):
    if args.url and len(args.keys) != 1:
        raise ValueError("--url requires exactly one citekey")
    if args.run is not None and args.keys:
        raise ValueError("select a discovery run or a list of citekeys")
    if args.run is not None:
        if not store.con.execute("SELECT 1 FROM acquisition_runs WHERE id=?", (args.run,)).fetchone():
            raise ValueError("unknown acquisition run")
        rows = store.con.execute(
            "SELECT DISTINCT s.* FROM sources s JOIN acquisition_hits h USING(citekey) WHERE h.run_id=? ORDER BY s.citekey",
            (args.run,)).fetchall()
    elif args.keys:
        rows = []
        for key in dict.fromkeys(args.keys):
            row = store.con.execute("SELECT * FROM sources WHERE citekey=?", (key,)).fetchone()
            if row is None:
                raise ValueError(f"unknown citekey {key}")
            rows.append(row)
    else:
        rows = store.con.execute("SELECT * FROM sources ORDER BY citekey").fetchall()
    counts = {}
    for row in rows:
        if row["priority"].lower() == "screening" or row["kind"] != "article":
            counts["outside_active_articles"] = counts.get("outside_active_articles", 0) + 1
            if args.keys:
                print(f"{row['citekey']}  outside_active_articles: activate screened articles before fetching",
                      file=sys.stderr)
            continue
        try:
            state = acquire_one(store, client, row, args)
        except FAILURES as exc:
            state = "manual_request"
            store.attempt(row["citekey"], "", "manual_request", str(exc))
        counts[state] = counts.get(state, 0) + 1
        print(f"{row['citekey']}  {state}", file=sys.stderr, flush=True)
    return {"sources": len(rows), "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="MetallurgyDB project directory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    search = sub.add_parser("search", help="register candidates for screening from a bounded Crossref bibliographic query")
    search.add_argument("query")
    search.add_argument("--page-size", type=int, default=50, help="1–100 search results per request")
    references = sub.add_parser("references", help="follow the deposited Crossref bibliography of a registered source")
    references.add_argument("key")
    get = sub.add_parser("fetch", help="attempt available article locations, then record remaining requests")
    get.add_argument("keys", nargs="*", help="active article citekeys (default: all active articles)")
    get.add_argument("--url", action="append", default=[], help="explicit direct or publisher URL for one citekey")
    get.add_argument("--run", type=int, help="select active articles from one search or reference run")
    get.add_argument("--max-mib", type=int, default=64)
    for p in (search, references):
        p.add_argument("--limit", type=int, default=30, help="maximum records to examine (1–1000)")
    for p in (search, references, get):
        p.add_argument("--email", help="contact for Crossref and Unpaywall (omit to skip Unpaywall)")
        p.add_argument("--timeout", type=int, default=15, help="socket timeout in seconds")
    hits = sub.add_parser("hits", help="list ranked metadata, citekeys and screening status for a stored run (JSONL)")
    hits.add_argument("run_id", type=int)
    args = parser.parse_args()
    if not (1 <= getattr(args, "timeout", 1) <= 120 and 1 <= getattr(args, "limit", 1) <= 1000
            and 1 <= getattr(args, "page_size", 1) <= 100 and 1 <= getattr(args, "max_mib", 1) <= 512):
        parser.error("limits out of range; max-mib 1–512, timeout 1–120; see subcommand help")
    try:
        store = Store(args.root)
        store.con.executescript(SCHEMA)
        if args.cmd == "hits":
            run = store.con.execute("SELECT * FROM acquisition_runs WHERE id=?", (args.run_id,)).fetchone()
            if not run:
                raise ValueError("unknown acquisition run")
            print(json.dumps(dict(run), ensure_ascii=False), file=sys.stderr)
            for row in store.con.execute("""SELECT h.rank,h.citekey,s.title,s.authors,s.year,s.journal,s.doi,
                        s.priority,h.metadata_json,h.detail FROM acquisition_hits h
                        LEFT JOIN sources s USING(citekey) WHERE h.run_id=? ORDER BY h.rank""", (args.run_id,)):
                record = dict(row)
                raw = record.pop("metadata_json")
                if record["citekey"] is None:
                    record["unresolved_reference"] = json.loads(raw)
                print(json.dumps(record, ensure_ascii=False))
            store.close()
            return 0
        client = Client(args.timeout)
        result = fetch(store, client, args) if args.cmd == "fetch" else discover(store, client, args)
        store.close()
        print(json.dumps(result, ensure_ascii=False))
        return 1 if result.get("status") == "partial" else 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Acquisition error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
