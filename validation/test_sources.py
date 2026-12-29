"""Run the extraction and source-registry workflows entirely offline on synthetic inputs."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SKILLS = Path(__file__).resolve().parents[1] / "skills"


def load(script):
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mineru = load(SKILLS / "article-pdf-extraction/scripts/mineru_extract.py")
SOURCES = SKILLS / "calphad-source-researcher/scripts"
registry = load(SOURCES / "source_store.py")
with patch.dict(sys.modules, source_store=registry):
    acquire = load(SOURCES / "acquire.py")
    trail = load(SOURCES / "citation_trail.py")


class OfflineTest(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.enterContext(patch.object(acquire, "Client"))
        self.enterContext(patch.object(acquire, "TemporaryDirectory",
                                       side_effect=lambda: TemporaryDirectory(dir=self.root)))
        self.transfer = self.enterContext(patch.object(mineru, "transfer"))
        self.enterContext(patch.object(mineru, "credential", return_value="offline-only"))

    def invoke(self, tool, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        argv = [tool.__file__, *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            try:
                status = tool.main()
            except SystemExit as exc:
                status = exc.code
        self.assertEqual(status, code, err.getvalue())
        return out.getvalue().strip()


def response(**data):
    return io.BytesIO(json.dumps({"code": 0, "data": data}).encode())


class ExtractionTests(OfflineTest):
    def setUp(self):
        super().setUp()
        self.pdf = self.root / "Source 1.PDF"
        self.pdf.write_bytes(b"%PDF-1.4\nSynthetic transport fixture")
        self.output = self.root / "extracted"
        self.job = self.output / "mineru-job.json"

    def extract(self, code):
        self.invoke(mineru, self.pdf, self.output, "--wait-seconds", 0, code=code)
        return json.loads(self.job.read_text(encoding="utf-8"))

    def test_retry_upload_poll_download_and_reuse_same_batch(self):
        archive = io.BytesIO()
        with ZipFile(archive, "w") as result:
            result.writestr("paper/full.md", "![plot](images/plot.png)")
            result.writestr("paper/images/plot.png", b"synthetic")
            result.writestr("paper/a_content_list.json", '[{"page_idx":0}]')
        archive.seek(0)
        complete = dict(file_name=self.pdf.name, state="done", full_zip_url="https://files.invalid/job.zip")
        self.transfer.side_effect = [
            response(batch_id="batch-1", file_urls=["https://files.invalid/upload"]),
            mineru.ExtractionError("temporary upload failure"),
            io.BytesIO(), response(extract_result=[dict(file_name=self.pdf.name, state="running")]),
            response(extract_result=[complete]), mineru.ExtractionError("temporary download failure"),
            response(extract_result=[complete]), archive,
        ]
        self.assertEqual(self.extract(1)["state"], "registered")
        self.assertEqual(self.extract(3)["state"], "uploaded")
        self.assertFalse((self.output / ".mineru-upload.json").exists())
        self.assertEqual(self.extract(1)["batch_id"], "batch-1")
        self.assertFalse((self.output / "mineru").exists())
        manifest = self.extract(0)
        self.assertEqual(manifest["state"], "ready")
        self.assertEqual(manifest["sha256"], hashlib.sha256(self.pdf.read_bytes()).hexdigest())
        source = self.output / manifest["source_markdown"]
        self.assertEqual((source.parent / "images/plot.png").read_bytes(), b"synthetic")
        self.assertEqual(json.loads((self.output / manifest["content_lists"][0]).read_bytes()), [{"page_idx": 0}])
        self.assertNotIn("files.invalid", self.job.read_text(encoding="utf-8"))
        self.assertEqual(self.extract(0), manifest)
        self.pdf.write_bytes(b"%PDF-1.4\nDifferent content")
        self.assertEqual(self.extract(1), manifest)
        methods = [call.args[0].get_method() for call in self.transfer.call_args_list]
        self.assertEqual(methods, ["POST", "PUT", "PUT", "GET", "GET", "GET", "GET", "GET"])

    def test_uncertain_registration_cannot_create_duplicate_batch(self):
        self.transfer.side_effect = mineru.ExtractionError("lost acknowledgement")
        self.assertEqual(self.extract(1)["state"], "registering")
        self.assertEqual(self.extract(1)["state"], "registering")
        self.transfer.assert_called_once()


class SourceWorkflowTests(OfflineTest):
    def command(self, module, *args, code=0):
        return self.invoke(module, "--root", self.root, *args, code=code)

    def queue(self):
        export = self.root / "queue.csv"
        self.command(registry, "queue", "--csv", export)
        with export.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_screen_reference_link_download_verify_and_audit(self):
        self.command(registry, "add", "--title", "Review", "--doi", "10.1234/review", "--citekey", "Review")
        client = acquire.Client.return_value
        client.json.return_value = {"status": "ok", "message": {"reference": [
            {"article-title": "Synthetic measurement", "DOI": "10.1234/Test"},
            {"unstructured": "Unresolved reference"},
        ]}}
        result = json.loads(self.command(acquire, "references", "Review"))
        self.assertEqual((result["registered_hits"], result["unresolved_metadata"]), (1, 1))
        hits = self.command(acquire, "hits", result["run"]).splitlines()
        key = json.loads(hits[0])["citekey"]
        self.assertIsNone(json.loads(hits[1])["citekey"])
        self.assertEqual([r["citekey"] for r in self.queue()], ["Review"])
        self.command(registry, "activate", key, "--priority", "high")
        self.assertEqual(self.queue()[0]["citekey"], key)
        link = ("relate", "Review", key, "reprints_data_from", "--locator", "Table 2")
        self.command(trail, *link)
        self.command(trail, *link)
        links = json.loads(self.command(trail, "relations", key))
        self.assertEqual([(r["from_key"], r["to_key"], r["locator"]) for r in links], [("Review", key, "Table 2")])
        self.command(trail, "relate", key, key, "cites", code=1)

        url = "https://publisher.invalid/paper.xml"
        xml = (b'<article><front><article-meta><article-id pub-id-type="doi">10.1234/test</article-id>'
               b'</article-meta></front><body><p>Synthetic measurement</p></body></article>')
        client.read.return_value = (xml, url, "application/xml")
        self.command(acquire, "fetch", key, "--url", url)
        candidate = self.queue()[0]
        self.assertEqual(candidate["status"], "awaiting_verification")
        file = self.root / candidate["local_paths"]
        self.assertEqual(file.read_bytes(), xml)
        self.command(acquire, "fetch", key)
        client.read.assert_called_once()
        self.command(registry, "attach", key, file, "--verified", code=2)
        digest = self.command(registry, "attach", key, file, "--verified", "--note", "Checked DOI and body")
        self.assertEqual(digest, hashlib.sha256(xml).hexdigest())
        self.assertEqual([r["citekey"] for r in self.queue()], ["Review"])
        self.assertEqual(json.loads(self.command(registry, "audit"))["errors"], [])
        file.write_bytes(xml.replace(b"measurement", b"MEASUREMENT"))
        errors = json.loads(self.command(registry, "audit", code=1))["errors"]
        self.assertEqual(errors, [candidate["local_paths"]])

    def test_supplement_labels_stay_separate_and_bad_article_is_refused(self):
        self.command(registry, "add", "--title", "Trial", "--doi", "10.1234/test", "--citekey", "Trial")
        wrong = self.root / "wrong.xml"
        wrong.write_text('<article><front><article-meta><article-id pub-id-type="doi">10.1234/other</article-id>'
                         '</article-meta></front><body><p>Other work</p></body></article>', encoding="utf-8")
        self.command(registry, "attach", "Trial", wrong, "--verified", "--note", "Wrong DOI", code=2)
        for label in ("S1", "S2"):
            self.command(registry, "need", "Trial", "supplement", "--label", label)
        table = self.root / "S1.csv"
        table.write_text("T,value\n1000,4\n", encoding="utf-8")
        self.command(registry, "attach", "Trial", table, "--role", "supplement", "--label", "S1",
                     "--verified", "--note", "Checked S1")
        self.assertEqual([(r["required_role"], r["label"], r["status"]) for r in self.queue()],
                         [("article", "", "missing"), ("supplement", "S2", "missing")])


if __name__ == "__main__":
    unittest.main()
