"""Keep the human catalog, course and installer's view of the collection in sync."""
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CatalogChecks(unittest.TestCase):
    def test_discoverability(self):
        files = sorted((ROOT / "skills").glob("*/SKILL.md"))
        names = [p.parent.name for p in files]
        listed = subprocess.check_output(
            [sys.executable, str(ROOT / "tools/install.py"), "--list"], text=True
        ).splitlines()
        self.assertEqual(listed, names)
        catalog = (ROOT / "lessons/catalog.md").read_text(encoding="utf-8")
        entries = re.findall(r"^\| \[([^]]+)\]\(\.\./skills/([^/]+)/SKILL\.md\)", catalog, re.M)
        self.assertCountEqual(entries, [(name, name) for name in names])
        course = (ROOT / "lessons/course.md").read_text(encoding="utf-8")
        for p in files:
            name = p.parent.name
            with self.subTest(skill=name):
                meta = p.read_text(encoding="utf-8").split("---", 2)[1]
                self.assertIn("name: " + name, meta.splitlines())
                self.assertIn(f"`{name}`", course)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for text in (course, readme):
            for count in re.findall(r"\b(\d+) навыков\b", text):
                self.assertEqual(int(count), len(names))

    def test_local_links(self):
        docs = [ROOT / "README.md", *(ROOT / "lessons").glob("*.md"),
                *(ROOT / "skills").rglob("*.md"), *(ROOT / "methods/vasp").rglob("*.md")]
        for p in docs:
            for link in re.findall(r"\]\(([^)\n]+)\)", p.read_text(encoding="utf-8")):
                if not link.startswith(("https:", "http:", "#")):
                    target = p.parent / link.partition("#")[0]
                    self.assertTrue(target.exists(), f"Broken link in {p}: {link}")
