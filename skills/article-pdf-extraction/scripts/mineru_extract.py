"""Extract one local PDF using the MinerU v4 batch API (Python 3.11+)."""
import argparse
from contextlib import contextmanager
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import stat
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import build_opener, HTTPSHandler, HTTPRedirectHandler, Request
import zipfile


API = "https://mineru.net/api/v4/"


class ExtractionError(Exception):
    pass


class RequestRejected(ExtractionError):
    """The API explicitly rejected the request."""


class StorageHTTPS(HTTPSHandler):
    def https_request(self, request):
        request = super().https_request(request)
        if request.get_method() == "PUT":
            # urllib otherwise invents a form content type for the signed PUT.
            request.remove_header("Content-type")
        return request


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https" or req.get_method() != "GET":
            raise ExtractionError("Unexpected redirect during transfer.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def transfer(request, action, timeout=60):
    if urlsplit(request.full_url).scheme != "https":
        raise ExtractionError(f"{action}: expected HTTPS.")
    try:
        return build_opener(StorageHTTPS(), SecureRedirect()).open(request, timeout=timeout)
    except HTTPError as exc:
        kind = RequestRejected if exc.code in (400, 401, 403, 404, 405, 413, 415, 422, 429) else ExtractionError
        raise kind(f"{action}: HTTP {exc.code}.") from None
    except (HTTPException, URLError, OSError) as exc:
        raise ExtractionError(f"{action}: {type(exc).__name__}.") from None


def api(token, endpoint, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(API + endpoint, data=body)
    request.add_unredirected_header("Authorization", "Bearer " + token)
    if body:
        request.add_header("Content-Type", "application/json")
    with transfer(request, "MinerU API") as response:
        message = json.load(response)
    code = message.get("code") if isinstance(message, dict) else None
    if isinstance(code, int) and code != 0:
        raise RequestRejected(f"MinerU API error (code {code}).")
    if code != 0 or not isinstance(message.get("data"), dict):
        raise ExtractionError("Unexpected MinerU response.")
    return message["data"]


def credential(env_file):
    token = os.environ.get("MINERU_API_TOKEN", "").strip()
    if not token and env_file:
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "MINERU_API_TOKEN":
                token = value.strip().strip("\"'")
                break
    if not token:
        raise ExtractionError("Set MINERU_API_TOKEN or supply --env-file.")
    return token


def save(path, data):
    # mkstemp restricts permissions on POSIX; the containing folder must be private on Windows.
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def job_lock(folder):
    # Kernel releases the lock if a process is interrupted.
    with (folder / ".mineru.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ExtractionError("Another process is working in this output directory.") from None
        yield


def unpack(archive, stage):
    with zipfile.ZipFile(archive) as zf:
        for entry in zf.infolist():
            parts = entry.filename.rstrip("/").split("/")
            if (any(p in ("", ".", "..") or p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
                    or any(c in '<>:"|?*\\' or ord(c) < 32 for c in p) for p in parts)
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ExtractionError("Unsafe path in the MinerU ZIP.")
            path = stage.joinpath(*parts)
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(entry) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)


def inventory(folder):
    sources = list(folder.rglob("*.md"))
    candidates = [p for p in sources if p.name == "full.md"] or sources
    if len(candidates) != 1 or not candidates[0].read_text(encoding="utf-8-sig").strip():
        raise ExtractionError("Expected one identifiable, nonempty source Markdown.")
    lists = sorted(folder.rglob("*content_list*.json"))
    if not lists:
        print("Archive contains Markdown but no content-list JSON. Structured extraction is incomplete.", file=sys.stderr)
    for item in lists:
        json.loads(item.read_text(encoding="utf-8-sig"))
    def path_in_output(path):
        return (Path("mineru") / path.relative_to(folder)).as_posix()
    return dict(source_markdown=path_in_output(candidates[0]), content_lists=[path_in_output(p) for p in lists])


def extract(pdf, out, env_file, wait):
    state_file = out / "mineru-job.json"
    upload_file = out / ".mineru-upload.json"
    target = out / "mineru"
    with pdf.open("rb") as stream:
        if pdf.suffix.lower() != ".pdf" or b"%PDF-" not in stream.read(1024):
            raise ExtractionError("Expected a PDF file.")
        stream.seek(0)
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    job = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    if job and (job["sha256"] != sha or job["filename"] != pdf.name):
        raise ExtractionError("This output belongs to a different PDF.")
    if target.exists():
        if job.get("state") not in ("publishing", "ready"):
            raise ExtractionError("The mineru output directory already exists.")
        save(state_file, dict(job, **inventory(target), state="ready"))
        return 0
    if job.get("state") == "failed":
        raise ExtractionError("MinerU previously marked this batch as failed.")
    if job.get("state") == "registering":
        raise ExtractionError("The outcome of the earlier registration is unknown. Check MinerU before any new submission.")

    token = credential(env_file)
    if not job or job.get("state") == "registration_rejected":
        job = dict(method="mineru", filename=pdf.name, sha256=sha, state="registering")
        save(state_file, job)
        try:
            registration = api(token, "file-urls/batch", {"files": [{"name": pdf.name}], "model_version": "vlm"})
        except RequestRejected:
            job["state"] = "registration_rejected"
            save(state_file, job)
            raise
        batch = registration.get("batch_id")
        urls = registration.get("file_urls")
        if not isinstance(batch, str) or not batch:
            raise ExtractionError("Unexpected MinerU registration response.")
        job.update(batch_id=batch, state="registered")
        save(state_file, job)
        if not isinstance(urls, list) or len(urls) != 1 or not isinstance(urls[0], str):
            raise ExtractionError("MinerU registered the batch but returned no usable upload URL.")
        save(upload_file, {"url": urls[0]})
    if job["state"] == "registered":
        if not upload_file.exists():
            raise ExtractionError("Registered batch has no upload checkpoint. Inspect the saved batch before retrying.")
        url = json.loads(upload_file.read_text(encoding="utf-8"))["url"]
        with pdf.open("rb") as stream:
            request = Request(url, method="PUT", data=stream, headers={"Content-Length": str(pdf.stat().st_size)})
            with transfer(request, "PDF upload", timeout=600):
                pass
        job["state"] = "uploaded"
        save(state_file, job)
    upload_file.unlink(missing_ok=True)

    deadline = time.monotonic() + wait
    endpoint = "extract-results/batch/" + quote(job["batch_id"], safe="")
    while True:
        results = api(token, endpoint).get("extract_result", [])
        if results and (len(results) != 1 or results[0].get("file_name") != pdf.name):
            raise ExtractionError("MinerU results do not match the requested PDF.")
        result = results[0] if results else {}
        state = result.get("state")
        if state == "failed":
            job["state"] = "failed"
            save(state_file, job)
            raise ExtractionError("MinerU marked this file as failed. Its batch ID is in mineru-job.json.")
        if state == "done":
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print("Pending. Run the same command to check the saved batch.")
            return 3
        time.sleep(min(5, remaining))

    url = result.get("full_zip_url")
    if not url:
        raise ExtractionError("Completed job has no archive URL.")
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        archive = Path(temporary) / "result.zip"
        with transfer(Request(url), "Result download", timeout=600) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        # On Windows the published directory must inherit OUTPUT's ACL. The private
        # temp directory may be readable only by the identity running this process.
        stage = out / (Path(temporary).name + ".staging")
        stage.mkdir()
        try:
            unpack(archive, stage)
            job.update(inventory(stage), state="publishing")
            save(state_file, job)
            stage.rename(target)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    job["state"] = "ready"
    save(state_file, job)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=120, help="poll budget per invocation; 0 checks once")
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be nonnegative")
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with job_lock(args.output):
            status = extract(args.pdf, args.output, args.env_file, args.wait_seconds)
        if status == 0:
            print(args.output / "mineru-job.json")
        return status
    except ExtractionError as exc:
        print(str(exc), file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, HTTPException, zipfile.BadZipFile, RuntimeError) as exc:
        # Transfer exceptions and content from the remote service may contain signed URLs.
        print(f"Extraction error ({type(exc).__name__}). Check the PDF, output and saved job.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
