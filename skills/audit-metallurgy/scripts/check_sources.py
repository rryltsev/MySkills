"""Сверить SHA-256 источников и адреса наблюдений JSONL без записи в БД."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def check(records, sources):
    available = {digest(path) for path in sources}
    ids, addresses = {}, {}
    errors, shared = [], []
    matched = count = 0
    with records.open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            count += 1
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                errors.append([line, "invalid_json"])
                continue
            if not isinstance(row, dict):
                errors.append([line, "invalid_record"])
                continue
            key = row.get("record_id")
            if not isinstance(key, str) or not key.strip():
                errors.append([line, "missing_id"])
            elif key in ids:
                errors.append([line, "duplicate_id", ids[key]])
            else:
                ids[key] = line
            source = row.get("provenance")
            if not isinstance(source, dict):
                errors.append([line, "missing_provenance"])
                continue
            sha = source.get("artifact_sha256")
            found = isinstance(sha, str) and sha.lower() in available
            if found:
                matched += 1
            else:
                errors.append([line, "unmatched_sha256"])
            locator = source.get("locator")
            if not isinstance(locator, str) or locator.strip().lower() in {
                "", "unknown", "n/a", "tbd", "?", "-"
            }:
                errors.append([line, "missing_locator"])
            elif found:
                address = sha.lower(), locator.strip()
                if address in addresses:
                    shared.append([addresses[address], line])
                else:
                    addresses[address] = line
    if not count:
        errors.append([None, "empty_batch"])
    return dict(records=count, matched_sha256=matched, errors=errors,
                shared_locator_lines=shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Кандидаты JSONL")
    parser.add_argument("sources", type=Path, nargs="+", help="Локальные оригиналы")
    args = parser.parse_args()
    try:
        report = check(args.records, args.sources)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
