"""An append-only source archive and its resumable, per-work acquisition queue."""
import argparse
import contextlib
import csv
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import unicodedata
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zipfile


ROLES = ("article", "supplement", "data", "primary_data")
FIELDS = ("citekey", "priority", "required_role", "label", "status", "authors", "year", "title",
          "journal", "doi", "url", "last_url", "local_paths", "reason", "next_action")
SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    citekey TEXT PRIMARY KEY COLLATE NOCASE, doi TEXT UNIQUE COLLATE NOCASE,
    title TEXT NOT NULL, authors TEXT NOT NULL, year TEXT NOT NULL, url TEXT NOT NULL,
    priority TEXT NOT NULL, journal TEXT NOT NULL, identity_key TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'article' CHECK(kind IN ('article','dataset')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_sources_identity ON sources(identity_key);
CREATE TABLE IF NOT EXISTS artifacts (
    citekey TEXT NOT NULL REFERENCES sources(citekey), sha256 TEXT NOT NULL,
    path TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('article','supplement','data','primary_data')),
    verified INTEGER NOT NULL CHECK(verified IN (0,1)), rejected INTEGER NOT NULL DEFAULT 0,
    origin TEXT NOT NULL, note TEXT NOT NULL, filename TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (citekey,sha256,role),
    CHECK(NOT (verified AND rejected))
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, citekey TEXT NOT NULL REFERENCES sources(citekey),
    url TEXT NOT NULL, outcome TEXT NOT NULL, detail TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_attempts_key ON attempts(citekey,id);
CREATE TABLE IF NOT EXISTS needs (
    citekey TEXT NOT NULL REFERENCES sources(citekey), role TEXT NOT NULL,
    note TEXT NOT NULL, label TEXT NOT NULL DEFAULT '', PRIMARY KEY(citekey,role,label)
);
CREATE TABLE IF NOT EXISTS artifact_labels (
    citekey TEXT NOT NULL, sha256 TEXT NOT NULL, role TEXT NOT NULL, label TEXT NOT NULL,
    verified INTEGER NOT NULL CHECK(verified IN (0,1)),
    PRIMARY KEY(citekey,sha256,role,label),
    FOREIGN KEY(citekey,sha256,role) REFERENCES artifacts(citekey,sha256,role)
);
"""


def sha256_file(file):
    digest = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_doi(value):
    if not value or not str(value).strip():
        return None
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "",
                   str(value).strip(), flags=re.I)
    value = unquote(value).strip().lower()
    if not re.fullmatch(r"10\.\d{4,9}/[^\s\x00-\x1f]+", value):
        raise ValueError("Invalid DOI: " + value)
    return value


def norm(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.findall(r"[^\W_]+", value))


def valid_key(key):
    devices = r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)"
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", key)
            or key.endswith(".") or re.match(devices, key, flags=re.I)):
        raise ValueError("citekey must be a portable filename starting with a letter or digit")
    return key


def generate_key(authors, year, title, identity):
    first = authors.split(";")[0].split(",")[0].split()
    first = [x for x in first if len(x.strip(".")) > 1]
    word = first[-1] if first else (title.split()[0] if title.split() else "source")
    clean = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^A-Za-z0-9]", "", clean)[:32] or "source"
    date = re.sub(r"\D", "", year)[:4]
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:12]
    return f"{stem}{date}-{suffix}"


class ArticleHTML(HTMLParser):
    """Find body-level structure. Final identity/full-text confirmation is a human/agent step."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.counts = {"p": 0, "h2": 0, "h3": 0, "article": 0, "main": 0, "section": 0}
        self.paragraph_size = 0
        self.subscription_preview = False
        self.jstage_sections = 0
        self.jstage_paragraphs = 0
        self.in_p = False
        self.doi = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "div" and "section-title-18" in classes:
            self.jstage_sections += 1
        if tag == "p" and "fj-sec-p" in classes:
            self.jstage_paragraphs += 1
        if tag in self.counts:
            self.counts[tag] += 1
        if tag == "p":
            self.in_p = True
        if tag == "meta":
            if (attrs.get("name") or "").lower() == "citation_doi":
                self.doi = attrs.get("content")

    def handle_endtag(self, tag):
        if tag == "p":
            self.in_p = False

    def handle_data(self, data):
        if "this is a preview of subscription content" in " ".join(data.lower().split()):
            self.subscription_preview = True
        if self.in_p:
            self.paragraph_size += len(data.strip())


def match_doi(expected, embedded):
    if expected and embedded and normalize_doi(embedded) != expected:
        raise ValueError("Embedded article DOI differs from the source DOI")


def inspect_file(file, filename, role, doi):
    with file.open("rb") as reader:
        header = reader.read(1024)
        if not header:
            raise ValueError("Empty file")
        if header.startswith(b"%PDF-"):
            reader.seek(max(0, file.stat().st_size - 4096))
            tail = reader.read()
            marker = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", tail)
            if not marker or not 0 < int(marker[1]) < file.stat().st_size:
                raise ValueError("Truncated PDF or invalid cross-reference trailer")
            reader.seek(int(marker[1]))
            if not re.match(rb"\s*(xref\b|\d+\s+\d+\s+obj\b)", reader.read(80)):
                raise ValueError("PDF cross-reference offset is invalid")
            return "pdf"
    prefix = header.lstrip(b"\xef\xbb\xbf\x00 \t\r\n").lower()
    ext = Path(filename).suffix.lower().lstrip(".")
    if re.search(br"<!doctype\s+html|<html(?:\s|>)", prefix):
        html = ArticleHTML()
        html.feed(file.read_text(encoding="utf-8", errors="replace"))
        if html.subscription_preview:
            raise ValueError("Publisher explicitly identifies the response as a subscription preview")
        c = html.counts
        semantic_body = c["h2"] + c["h3"] >= 2 and (c["article"] or c["main"] or c["section"])
        publisher_body = html.doi and html.jstage_sections >= 2 and html.jstage_paragraphs >= 4
        if c["p"] < 4 or html.paragraph_size < 1200 or not (semantic_body or publisher_body):
            raise ValueError("HTML lacks full-text structure; inspect for a landing/access page")
        if role == "article":
            match_doi(doi, html.doi)
        return "html"
    if prefix.startswith(b"<"):
        try:
            root = ET.parse(file).getroot()
        except ET.ParseError as exc:
            raise ValueError(f"Invalid XML: {exc}") from exc
        if role == "article":
            article = root if root.tag.rsplit("}", 1)[-1] == "article" else root.find(".//{*}article")
            body = article.find("{*}body") if article is not None else None
            if body is None or not "".join(body.itertext()).strip():
                raise ValueError("XML contains no full article body")
            node = article.find("./{*}front/{*}article-meta/{*}article-id[@pub-id-type='doi']")
            if node is not None:
                match_doi(doi, node.text)
        return "xml"
    if role == "article":
        raise ValueError("Unsupported article format; use full-text PDF, JATS XML or HTML")
    if zipfile.is_zipfile(file):
        with zipfile.ZipFile(file) as archive:
            names = archive.namelist()
            if not names:
                raise ValueError("Empty supplementary archive")
            for folder, media in (("xl/", "xlsx"), ("word/", "docx"), ("ppt/", "pptx")):
                if "[Content_Types].xml" in names and any(n.startswith(folder) for n in names):
                    return media
        return "zip"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if header.startswith((b"II*\x00", b"MM\x00*")):
        return "tif"
    if header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") and ext in {"xls", "doc"}:
        return ext
    if ext in {"json", "jsonl", "csv", "tsv", "txt", "dat", "cif", "tdb"}:
        with file.open(encoding="utf-8-sig") as stream:
            if ext == "json":
                json.load(stream)
            elif ext == "jsonl":
                for line in stream:
                    if line.strip():
                        json.loads(line)
            else:
                for line in stream:
                    if "\x00" in line:
                        raise ValueError("Unexpected binary data in a text file")
        return ext
    raise ValueError("Unsupported supplementary file format")


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.raw = self.root / "raw_data"
        self.raw.mkdir(exist_ok=True, parents=True)
        if self.raw.is_symlink():
            raise ValueError("raw_data must be a project directory")
        self.con = sqlite3.connect(self.raw / "_registry.sqlite", timeout=60)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(SCHEMA)
        self._upgrade_needs()

    def _upgrade_needs(self):
        # Preserve pending work created before individual supplementary items could be labeled.
        with self._write():
            columns = {r["name"] for r in self.con.execute("PRAGMA table_info(needs)")}
            if "label" not in columns:
                self.con.execute("""CREATE TABLE needs_with_labels (
                    citekey TEXT NOT NULL REFERENCES sources(citekey), role TEXT NOT NULL,
                    note TEXT NOT NULL, label TEXT NOT NULL DEFAULT '', PRIMARY KEY(citekey,role,label))""")
                self.con.execute("""INSERT INTO needs_with_labels(citekey,role,note)
                                    SELECT citekey,role,note FROM needs""")
                self.con.execute("DROP TABLE needs")
                self.con.execute("ALTER TABLE needs_with_labels RENAME TO needs")
            labels = {r["name"] for r in self.con.execute("PRAGMA table_info(artifact_labels)")}
            if "verified" not in labels:
                self.con.execute("""ALTER TABLE artifact_labels ADD COLUMN verified INTEGER NOT NULL
                                    DEFAULT 0 CHECK(verified IN (0,1))""")

    def close(self):
        self.con.close()

    @contextlib.contextmanager
    def _write(self):
        with self.con:
            self.con.execute("BEGIN IMMEDIATE")
            yield

    def _source(self, key):
        valid_key(key)
        row = self.con.execute("SELECT * FROM sources WHERE citekey=?", (key,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown citekey: {key}")
        return row

    def add(self, *, title, doi=None, authors="", year="", url="", citekey=None,
            priority="normal", journal="", kind=None):
        title = str(title or "").strip()
        if not title:
            raise ValueError("Bibliographic title is required")
        if kind not in (None, "article", "dataset"):
            raise ValueError("Source kind must be article or dataset")
        doi = normalize_doi(doi)
        authors = "; ".join(map(str, authors)) if isinstance(authors, (list, tuple)) else str(authors or "")
        year, url, journal = str(year or ""), str(url or ""), str(journal or "")
        identity = "|".join(map(norm, (title, authors, year)))
        if citekey:
            valid_key(citekey)
        with self._write():
            row = self.con.execute("SELECT * FROM sources WHERE doi=?", (doi,)).fetchone() if doi else None
            if citekey:
                named = self.con.execute("SELECT * FROM sources WHERE citekey=?", (citekey,)).fetchone()
                if (named and named["doi"] and doi and named["doi"] != doi
                        or row and row["citekey"].casefold() != citekey.casefold()):
                    raise ValueError("Existing citekey or DOI belongs to a different source")
                if named and not (named["doi"] and doi) and named["identity_key"] != identity:
                    raise ValueError("citekey has different no-DOI metadata; reconcile identity first")
                row = row or named
            if not row:
                candidates = self.con.execute("SELECT * FROM sources WHERE identity_key=?", (identity,)).fetchall()
                compatible = [r for r in candidates if not doi or r["doi"] in (None, doi)]
                if not citekey:
                    if len(compatible) > 1:
                        raise ValueError("Ambiguous bibliographic fingerprint; supply the matching citekey")
                    row = compatible[0] if compatible else None
                elif any(not doi or r["doi"] == doi for r in compatible):
                    raise ValueError("Matching bibliographic identity has a different citekey")
            if row:
                if kind and kind != row["kind"]:
                    raise ValueError("This identifier is already assigned to a different source kind")
                self.con.execute("""UPDATE sources SET doi=COALESCE(doi,?),
                    authors=CASE WHEN authors='' THEN ? ELSE authors END,
                    year=CASE WHEN year='' THEN ? ELSE year END,
                    url=CASE WHEN url='' THEN ? ELSE url END,
                    journal=CASE WHEN journal='' THEN ? ELSE journal END,
                    priority=CASE WHEN ? IN ('normal','screening') THEN priority ELSE ? END WHERE citekey=?""",
                    (doi, authors, year, url, journal, priority, priority, row["citekey"]))
                return row["citekey"]
            key = citekey or generate_key(authors, year, title, doi or identity)
            kind = kind or "article"
            self.con.execute("""INSERT INTO sources(citekey,doi,title,authors,year,url,priority,journal,identity_key,kind)
                                VALUES(?,?,?,?,?,?,?,?,?,?)""", (key, doi, title, authors, year, url,
                                priority, journal, identity, kind))
            self.con.execute("INSERT INTO needs(citekey,role,note) VALUES(?, ?, '')",
                             (key, "primary_data" if kind == "dataset" else "article"))
            return key

    def activate(self, citekey, priority="normal"):
        if not str(priority).strip() or priority == "screening":
            raise ValueError("Provide a collecting priority")
        key = self._source(citekey)["citekey"]
        with self.con:
            self.con.execute("UPDATE sources SET priority=? WHERE citekey=?", (priority, key))

    def need(self, citekey, role, note="", label=""):
        if role not in ROLES:
            raise ValueError("Unknown role")
        source = self._source(citekey)
        if role == "primary_data" and source["kind"] != "dataset":
            raise ValueError("An article cannot substitute a primary dataset for its full text")
        if role in ("article", "primary_data") and label:
            raise ValueError("Use labels for supplementary and data assets")
        with self.con:
            self.con.execute("""INSERT INTO needs(citekey,role,note,label) VALUES(?,?,?,?)
                ON CONFLICT(citekey,role,label) DO UPDATE SET note=excluded.note""",
                (source["citekey"], role, note, str(label or "").strip()))

    def attempt(self, citekey, url, outcome, detail=""):
        key = self._source(citekey)["citekey"]
        with self.con:
            self.con.execute("INSERT INTO attempts(citekey,url,outcome,detail) VALUES(?,?,?,?)",
                             (key, url or "", outcome, detail or ""))

    def attach(self, citekey, file, *, role="article", verified=False, origin="", note="", label=""):
        if role not in ROLES:
            raise ValueError("Unknown role")
        label = str(label or "").strip()
        if label and role in ("article", "primary_data"):
            raise ValueError("Use labels for supplementary and data assets")
        if verified and not str(note).strip():
            raise ValueError("Record the identity/full-text checks in --note to mark verified")
        source = self._source(citekey)
        if role == "primary_data" and source["kind"] != "dataset":
            raise ValueError("Register a standalone primary dataset as its own source with kind=dataset")
        key = source["citekey"]
        folder = self.raw / key
        if folder.is_symlink():
            raise ValueError("Source directory must not be a symlink")
        folder.mkdir(exist_ok=True)
        file = Path(file)
        fd, tmpname = tempfile.mkstemp(prefix=".incoming-", dir=folder)
        tmp = Path(tmpname)
        try:
            with os.fdopen(fd, "wb") as out, file.open("rb") as inp:
                shutil.copyfileobj(inp, out, 1024 * 1024)
                out.flush()
                os.fsync(out.fileno())
            ext = inspect_file(tmp, file.name, role, source["doi"])
            digest = sha256_file(tmp)
            final = folder / f"{digest}.{ext}"
            rel = final.relative_to(self.root).as_posix()
            with self._write():
                if verified and role == "article":
                    shared = self.con.execute("""SELECT DISTINCT citekey FROM artifacts WHERE
                        sha256=? AND role='article' AND verified=1 AND citekey<>?""", (digest, key))
                    other_keys = [r["citekey"] for r in shared if r["citekey"] not in note]
                    if other_keys:
                        raise ValueError("Identical full text already verified for " + ", ".join(other_keys) +
                                         ". Reconcile duplicate sources, or explicitly name each key and reason in the verification note.")
                try:
                    os.link(tmp, final)
                except FileExistsError:
                    if final.is_symlink() or sha256_file(final) != digest:
                        raise ValueError("Archive hash conflict; restore the original file before retrying")
                self.con.execute("""INSERT INTO artifacts
                    (citekey,sha256,path,role,verified,origin,note,filename,size_bytes)
                    VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(citekey,sha256,role) DO UPDATE SET
                    verified=MAX(artifacts.verified,excluded.verified),
                    rejected=CASE WHEN excluded.verified THEN 0 ELSE artifacts.rejected END,
                    note=CASE WHEN excluded.verified THEN excluded.note ELSE artifacts.note END""",
                    (key, digest, rel, role, int(bool(verified)), origin or "", note or "",
                     file.name, tmp.stat().st_size))
                if label:
                    self.con.execute("""INSERT INTO artifact_labels VALUES(?,?,?,?,?)
                        ON CONFLICT(citekey,sha256,role,label) DO UPDATE SET
                        verified=MAX(artifact_labels.verified,excluded.verified)""",
                        (key, digest, role, label, int(bool(verified))))
                self.con.execute("INSERT INTO attempts(citekey,url,outcome,detail) VALUES(?,?,?,?)",
                                 (key, origin or "", "verified" if verified else "attached",
                                  f"{role} {label} {digest} {note}".strip()))
            return digest
        finally:
            tmp.unlink(missing_ok=True)

    def reject(self, citekey, sha256, note, role="article"):
        if not note.strip():
            raise ValueError("Record the reason for rejection")
        key = self._source(citekey)["citekey"]
        with self._write():
            result = self.con.execute("""UPDATE artifacts SET verified=0,rejected=1,note=?
                                    WHERE citekey=? AND sha256=? AND role=?""", (note, key, sha256, role))
            if not result.rowcount:
                raise ValueError("Unknown artifact/role for this source")
            self.con.execute("UPDATE artifact_labels SET verified=0 WHERE citekey=? AND sha256=? AND role=?",
                             (key, sha256, role))
            self.con.execute("INSERT INTO attempts(citekey,url,outcome,detail) VALUES(?,'','rejected',?)",
                             (key, f"{role} {sha256} {note}"))

    def queue(self):
        asset_match = """a.citekey=s.citekey AND a.role=n.role AND NOT a.rejected
            AND (n.label='' OR EXISTS (SELECT 1 FROM artifact_labels l WHERE l.citekey=a.citekey
                 AND l.sha256=a.sha256 AND l.role=a.role AND l.label=n.label))"""
        verified_match = asset_match.replace("AND l.label=n.label", "AND l.label=n.label AND l.verified")
        rows = self.con.execute(f"""SELECT s.*,n.role,n.note,n.label,
            EXISTS(SELECT 1 FROM artifacts a WHERE {asset_match}) AS waiting,
            (SELECT group_concat(a.path, ' | ') FROM artifacts a WHERE {asset_match}) AS local_paths,
            t.url AS last_url,t.outcome,t.detail
            FROM sources s JOIN needs n USING(citekey)
            LEFT JOIN attempts t ON t.id=(SELECT max(id) FROM attempts WHERE citekey=s.citekey)
            WHERE lower(s.priority) <> 'screening' AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE {verified_match} AND a.verified)
            ORDER BY CASE lower(s.priority) WHEN 'high' THEN 0 WHEN 'p0' THEN 0 WHEN 'normal' THEN 1
                     WHEN 'p1' THEN 1 ELSE 2 END, s.citekey,n.role,n.label""")
        queue = []
        for r in rows:
            out = {k: r[k] or "" for k in ("citekey", "priority", "authors", "year", "title", "journal",
                                         "doi", "url", "last_url", "local_paths")}
            out["url"] = out["url"] or ("https://doi.org/" + r["doi"] if r["doi"] else "")
            out.update(required_role=r["role"], label=r["label"], status="awaiting_verification" if r["waiting"] else "missing")
            reason = " — ".join(a for a in (r["outcome"], r["detail"]) if a)
            out["reason"] = " | ".join(s for s in (r["note"], reason) if s) or "Нет зарегистрированной попытки"
            if r["waiting"]:
                out["next_action"] = "Сверить авторов, название, DOI/год и полноту сохранённого файла."
            elif r["role"] == "primary_data":
                out["next_action"] = "Получить оригинальный набор данных и документировать авторство, версию и доступ."
            elif r["role"] == "article":
                out["next_action"] = "Получить полный текст и передать файл с указанным citekey."
            else:
                out["next_action"] = "Получить указанный дополнительный материал и передать с citekey."
            queue.append(out)
        return queue

    def audit(self):
        errors = []
        for r in self.con.execute("SELECT DISTINCT path,sha256,size_bytes FROM artifacts ORDER BY path"):
            p = self.root / r["path"]
            if (not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(self.raw)
                    or p.stat().st_size != r["size_bytes"] or sha256_file(p) != r["sha256"]):
                errors.append(r["path"])
        return errors


def write_queue(rows, destination):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if not destination or destination == "-":
        write(sys.stdout)
        return
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as out:
            write(out)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."), help="Project directory containing raw_data/")
    sub = p.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="Register/find a work and print its stable citekey")
    add.add_argument("--title", required=True)
    for field in ("doi", "authors", "year", "url", "citekey", "journal"):
        add.add_argument("--" + field)
    add.add_argument("--priority", default="normal")
    add.add_argument("--kind", choices=("article", "dataset"), default=None)
    activate = sub.add_parser("activate", help="Move a screened work into active collection")
    activate.add_argument("citekey")
    activate.add_argument("--priority", default="normal")
    attach = sub.add_parser("attach", help="Archive a retrieved or user-supplied file")
    attach.add_argument("citekey")
    attach.add_argument("file", type=Path)
    attach.add_argument("--role", choices=ROLES, default="article")
    attach.add_argument("--verified", action="store_true")
    attach.add_argument("--label", default="", help="Exact supplemental item, e.g. TableS1")
    attach.add_argument("--origin", default="")
    attach.add_argument("--note", default="")
    att = sub.add_parser("attempt")
    for field in ("citekey", "url", "outcome"):
        att.add_argument(field)
    att.add_argument("--detail", default="")
    need = sub.add_parser("need", help="Request an additional artifact role for a work")
    need.add_argument("citekey")
    need.add_argument("role", choices=ROLES)
    need.add_argument("--note", default="")
    need.add_argument("--label", default="", help="Exact supplemental item, e.g. TableS1")
    reject = sub.add_parser("reject")
    reject.add_argument("citekey")
    reject.add_argument("sha256")
    reject.add_argument("--note", required=True)
    reject.add_argument("--role", choices=ROLES, default="article")
    queue = sub.add_parser("queue")
    queue.add_argument("--csv", help="Write a UTF-8 BOM CSV; default is stdout")
    sub.add_parser("audit", help="Check SHA-256 of every registered file")
    args = vars(p.parse_args())
    cmd = args.pop("cmd")
    try:
        store = Store(args.pop("root"))
        try:
            if cmd == "queue":
                write_queue(store.queue(), args["csv"])
            elif cmd == "audit":
                errors = store.audit()
                print(json.dumps({"errors": errors}, ensure_ascii=False))
                return int(bool(errors))
            else:
                result = getattr(store, cmd)(**args)
                if result is not None:
                    print(result)
        finally:
            store.close()
    except (ValueError, OSError, sqlite3.Error, zipfile.BadZipFile) as exc:
        p.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
