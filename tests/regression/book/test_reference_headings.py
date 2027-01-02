# /// script
# dependencies = ["markdown-it-py>=3", "pyyaml>=6"]
# ///
import re
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/site"))
from build_site import render_doc


class Headings(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.headings = []
        self.current = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if re.fullmatch(r"h[1-6]", tag):
            self.current = [dict(attrs).get("id"), ""]

    def handle_data(self, text):
        if self.current is not None:
            self.current[1] += text

    def handle_endtag(self, tag):
        if re.fullmatch(r"h[1-6]", tag) and self.current is not None:
            self.headings.append(tuple(self.current))
            self.current = None


class ReferenceHeadingsTest(unittest.TestCase):
    def test_explicit_ids_at_every_heading_level(self):
        source = "# Title\n\n" + "\n\n".join(
            f'{"#" * level} Heading {level} {{#explicit_{level} authority=user}}'
            for level in range(1, 7)
        )
        body, toc, _ = render_doc(source, heading_attributes=True)
        self.assertEqual(Headings(body).headings,
                         [(f"explicit_{level}", f"Heading {level}") for level in range(1, 7)])
        self.assertNotIn("{#", toc)
        for level in (2, 3, 4):
            self.assertIn(f'href="#explicit_{level}"', toc)

    def test_constitution_rendering_does_not_parse_reference_attributes(self):
        body, _, _ = render_doc("# Title\n\n## Heading {#explicit_id}")
        self.assertIn("Heading {#explicit_id}", body)

    def test_built_model_spec_preserves_source_ids_without_visible_attributes(self):
        source = (ROOT / "reference/openai-model-spec/constitution.md").read_text()
        page = (ROOT / "site/c/openai-model-spec/full/index.html").read_text()
        headings = dict(Headings(page).headings)
        expected = re.findall(r"^#{1,6} .*?\s+\{#([\w:.-]+)(?:\s+[^{}]*)?\}\s*$", source, re.M)[1:]
        self.assertGreater(len(expected), 20)
        for heading_id in expected:
            self.assertIn(heading_id, headings)
            self.assertNotIn("{#", headings[heading_id])
        for _, text in Headings(page).headings:
            self.assertNotIn("{#", text)
        self.assertIn('href="#chain_of_command"', page)


if __name__ == "__main__":
    unittest.main()
