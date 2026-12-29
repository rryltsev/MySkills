"""Record screened, directed relationships between already registered sources."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from source_store import Store


RELATIONS = ("cites", "reprints_data_from", "corrects", "is_version_of")
SCHEMA = """
CREATE TABLE IF NOT EXISTS source_relations (
    from_key TEXT NOT NULL COLLATE NOCASE REFERENCES sources(citekey),
    to_key TEXT NOT NULL COLLATE NOCASE REFERENCES sources(citekey),
    relation TEXT NOT NULL CHECK (relation IN ('cites', 'reprints_data_from', 'corrects', 'is_version_of')),
    locator TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (from_key, to_key, relation, locator),
    CHECK (from_key <> to_key)
);
CREATE INDEX IF NOT EXISTS ix_source_relations_to ON source_relations(to_key);
"""


def relate(store, from_key, to_key, relation, locator=""):
    """An operator has screened this link. The locator belongs to the FROM source."""
    if relation not in RELATIONS:
        raise ValueError(f"Unknown relation: {relation}")
    if not isinstance(locator, str) or "\x00" in locator:
        raise ValueError("Expected a text locator")
    locator = locator.strip()
    with store.con:
        first = store._source(from_key)["citekey"]
        second = store._source(to_key)["citekey"]
        if first == second:
            raise ValueError("The two registered sources must differ")
        result = store.con.execute(
            """INSERT INTO source_relations(from_key, to_key, relation, locator)
               VALUES (?, ?, ?, ?) ON CONFLICT(from_key, to_key, relation, locator) DO NOTHING""",
            (first, second, relation, locator),
        )
    return {"from_key": first, "to_key": second, "relation": relation, "locator": locator,
            "result": "recorded" if result.rowcount else "already_recorded"}


def relations(store, key=None):
    query = "SELECT from_key, relation, to_key, locator, created_at FROM source_relations"
    params = ()
    if key is not None:
        key = store._source(key)["citekey"]
        query += " WHERE from_key = ? OR to_key = ?"
        params = (key, key)
    query += " ORDER BY from_key, to_key, relation, locator"
    return [dict(row) for row in store.con.execute(query, params)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="CALPHAD project root")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("relate", help="Record a relationship checked by the researcher")
    add.add_argument("from_key", help="Source that cites, reproduces, corrects or is a version")
    add.add_argument("to_key", help="Target source of the relationship")
    add.add_argument("relation", choices=RELATIONS)
    add.add_argument("--locator", default="", help="Where the link was confirmed in FROM, e.g. Table 3, note b")
    show = sub.add_parser("relations", help="List screened links in both directions, optionally for one source")
    show.add_argument("key", nargs="?")
    args = parser.parse_args(argv)
    try:
        with closing(Store(args.root)) as store:
            store.con.executescript(SCHEMA)
            if args.command == "relate":
                output = relate(store, args.from_key, args.to_key, args.relation, args.locator)
            else:
                output = relations(store, args.key)
            print(json.dumps(output, ensure_ascii=False, indent=2))
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
