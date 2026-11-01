# /// script
# dependencies = ["pyyaml>=6"]
# ///
"""Check the real site after `just site`. -- PI/Sol"""
import json
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "assets/tag-art/catalog.json").read_text())["icons"]
LABELS = {label.casefold(): slug for slug, item in CATALOG.items() for label in item["labels"]}


class ArtImages(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.images = []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and attrs.get("class") == "tag-art":
            self.images.append(attrs)


class TagArtTest(unittest.TestCase):
    def test_catalog_covers_every_metadata_label(self):
        for directory in ["constitutions", "reference"]:
            for path in (ROOT / directory).glob("*/meta.yaml"):
                if path.parent.name == "_template":
                    continue
                meta = yaml.safe_load(path.read_text())
                for label in [meta["tradition"], *meta.get("tags", [])]:
                    self.assertIn(label.casefold(), LABELS, (path, label))

    def test_gallery_contains_every_drawing_and_copy_is_exact(self):
        images = ArtImages(ROOT / "site/c/tags/index.html").images
        self.assertEqual(len(images), len(CATALOG))
        self.assertEqual({Path(img["src"]).stem for img in images}, set(CATALOG))
        for slug in CATALOG:
            self.assertEqual((ROOT / f"assets/tag-art/{slug}.webp").read_bytes(),
                             (ROOT / f"site/tag-art/{slug}.webp").read_bytes())

    def test_register_renders_each_written_entry_and_tag(self):
        expected = []
        for directory in ["constitutions", "reference"]:
            for path in (ROOT / directory).glob("*/meta.yaml"):
                if path.parent.name == "_template" or (directory == "constitutions" and not (path.parent / "constitution.md.j2").exists()):
                    continue
                meta = yaml.safe_load(path.read_text())
                expected.extend(LABELS[label.casefold()] for label in [meta["tradition"], *meta.get("tags", [])])
        actual = [Path(img["src"]).stem for img in ArtImages(ROOT / "site/c/index.html").images]
        self.assertEqual(Counter(actual), Counter(expected))

    def test_real_pages_have_resolvable_decorative_art(self):
        for page in (ROOT / "site").rglob("index.html"):
            images = ArtImages(page).images
            for image in images:
                self.assertTrue((page.parent / image["src"]).resolve().is_file(), (page, image))
                self.assertEqual(image["alt"], "")
                self.assertEqual(image["aria-hidden"], "true")


if __name__ == "__main__":
    unittest.main()
