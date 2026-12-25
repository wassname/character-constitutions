# /// script
# dependencies = ["pyyaml>=6"]
# ///
"""Check the real site after `just site`. -- PI/Sol"""
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CATALOG = json.loads((ROOT / "assets/tag-art/catalog.json").read_text())["icons"]
LABELS = {label.casefold(): slug for slug, item in CATALOG.items() for label in item["labels"]}


# Labels using the site's question-mark fallback until their drawings exist.
PENDING_ART = {
    'imageboard', '4chan', 'anonymity', 'model organism', 'trolling', 'hacker culture',
    'legalist (han feizi / fajia)', 'legalism', 'han feizi', 'fajia', 'fa', 'shu', 'shi',
    'xing-ming', 'er bing', 'institutional realism',
    'norse (hávamál / eddic & saga)', 'norse', 'havamal', 'poetic edda', 'icelandic sagas',
    'reciprocity', 'hospitality', 'domr', 'fate', 'prudence',
    'non-assistant character (moving castles)', 'non-assistant', 'character persistence',
    'anti-servile', 'enclosed world', 'moving castles',
}


class ArtImages(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.images = []
        self.tag_buttons = []
        self.fallbacks = []
        self.search_terms = []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and attrs.get("class") == "tag-art":
            self.images.append(attrs)
        if tag == "button" and "data-tag-tip" in attrs:
            self.tag_buttons.append(attrs)
        if tag == 'span' and attrs.get('class') == 'tag-art tag-missing':
            self.fallbacks.append(self.tag_buttons[-1]['aria-label'])
        if tag == "li" and "data-tag-search-text" in attrs:
            self.search_terms.append(attrs["data-tag-search-text"])


class TagArtTest(unittest.TestCase):
    def test_catalog_covers_all_but_pending_art(self):
        for directory in ["constitutions", "reference"]:
            for path in (ROOT / directory).glob("*/meta.yaml"):
                if path.parent.name == "_template":
                    continue
                meta = yaml.safe_load(path.read_text())
                for label in [meta["tradition"], *meta.get("tags", [])]:
                    self.assertIn(label.casefold(), LABELS.keys() | PENDING_ART, (path, label))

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
                expected.extend([meta['tradition'], *meta.get('tags', [])])
        register = ArtImages(ROOT / 'site/c/index.html')
        self.assertCountEqual([button['aria-label'] for button in register.tag_buttons], expected)
        self.assertCountEqual(register.fallbacks, [label for label in expected if label.casefold() not in LABELS])
        actual = [Path(img['src']).stem for img in register.images]
        self.assertCountEqual(actual, [LABELS[label.casefold()] for label in expected if label.casefold() in LABELS])

    def test_selected_icon_only_layout_is_accessibly_named_on_real_pages(self):
        preview = ArtImages(ROOT / "site/styles/tags/index.html")
        self.assertGreater(len(preview.tag_buttons), len(CATALOG))
        names = {button["aria-label"] for button in preview.tag_buttons}
        self.assertTrue({item["labels"][0] for item in CATALOG.values()} <= names)
        self.assertTrue(all(button["type"] == "button" for button in preview.tag_buttons))
        register = ArtImages(ROOT / "site/c/index.html")
        self.assertEqual(len(register.tag_buttons), len(register.images) + len(register.fallbacks))
        detail_path = ROOT / "site/c/stoic-musonius/index.html"
        detail = ArtImages(detail_path)
        meta = yaml.safe_load((ROOT / "constitutions/stoic-musonius/meta.yaml").read_text())
        self.assertCountEqual([button["aria-label"] for button in detail.tag_buttons], meta["tags"])
        self.assertEqual(len(detail.images), len(detail.tag_buttons))
        self.assertIn('class="tags-inline"', detail_path.read_text())
        self.assertNotIn('class="trad-art"', detail_path.read_text())
        for page in [register, detail]:
            self.assertTrue(all(button["aria-label"] and button["type"] == "button" for button in page.tag_buttons))
        comparison = (ROOT / "site/styles/tags/index.html").read_text()
        self.assertIn("Selected: smaller icons only", comparison)
        self.assertNotIn("current site is unchanged", comparison)

    def test_full_names_are_primary_and_old_terms_remain_searchable(self):
        for route in ["c", "c/stoic-musonius"]:
            names = {button["aria-label"] for button in ArtImages(ROOT / f"site/{route}/index.html").tag_buttons}
            self.assertIn("Coherent extrapolated volition (CEV)", names)
            self.assertIn("Assistance games", names)
            self.assertNotIn("CEV", names)
            self.assertNotIn("CIRL", names)
        gallery = ArtImages(ROOT / "site/c/tags/index.html")
        assistance = next(terms for terms in gallery.search_terms if "cirl" in terms)
        self.assertIn("assistance games", assistance)
        self.assertIn("cooperative inverse reinforcement learning", assistance)
        self.assertTrue(any("coherent extrapolated volition" in terms and "cev" in terms for terms in gallery.search_terms))

    def test_preview_assets_are_versioned_to_avoid_stale_css_or_js(self):
        page = (ROOT / "site/styles/tags/index.html").read_text()
        self.assertRegex(page, r'href="[^"]*style\.css\?v=[0-9a-f]{12}"')
        self.assertRegex(page, r'src="[^"]*site\.js\?v=[0-9a-f]{12}"')

    def test_real_pages_have_resolvable_decorative_art(self):
        for page in (ROOT / "site").rglob("index.html"):
            images = ArtImages(page).images
            for image in images:
                self.assertTrue((page.parent / image["src"]).resolve().is_file(), (page, image))
                self.assertEqual(image["alt"], "")
                self.assertEqual(image["aria-hidden"], "true")


if __name__ == "__main__":
    unittest.main()
