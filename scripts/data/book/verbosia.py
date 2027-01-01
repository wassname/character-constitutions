"""Prepare the private Verbosia reader: uv run --offline --no-sync python scripts/data/book/verbosia.py"""

import json
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

from bs4 import BeautifulSoup

from charcon.data.synth.book_hygiene import is_blacklisted_book, slice_omnibus_lines
from charcon.data.synth.style.paired_stylo import clean_book_prose
from charcon.spec import BP, DEFAULT_LIBRARY

ROOT = BP / "verbosia"
RAW = ROOT / "raw"
BOOKS = ROOT / "reader"
LIB = Path.home() / "Documents/Survival_library/libgen-nf-hq/libgen-nf-hq-v2"


def source(name, locator):
    if locator.startswith("https:"):
        path = RAW / f"{name}.raw"
        if not path.exists():
            data = subprocess.check_output(
                ["curl", "-fsSL", "--max-time", "25", "-A", "Mozilla/5.0", locator]
            )
            path.write_bytes(data)
    elif "/" in locator:
        path = DEFAULT_LIBRARY / locator
    else:
        path = RAW / f"{locator}.md"
        if not path.exists():
            subprocess.run([sys.executable, LIB / "extract.py", LIB, "one", locator, RAW], check=True)
    assert not is_blacklisted_book(path)[0], path
    return path


def prepare(name, locator, spans, *, html=False, check, digest=None):
    path = source(name, locator)
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    if digest:
        assert checksum.startswith(digest), f"Check edition and line ranges: {name}"
    text = raw.decode("utf8")
    if html:
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup.select("label.nt, span.sn, a.n, sup"):
            tag.decompose()
        lines = [p.get_text() for p in soup.select("p,h2,h3,li")]
    else:
        lines = text.split("\n")  # PDF form feeds are not line breaks in the source edition.
    lines = slice_omnibus_lines(path.name, lines)
    passages = []
    for a, b in spans:  # inclusive, one-based lines or HTML blocks
        assert 1 <= a <= b <= len(lines)
        passage = clean_book_prose(normalize("NFKC", "\n".join(lines[a - 1 : b])))
        passage = re.sub(r"\[\d+\]|\*", "", passage)
        if name == "cassian_conference_ii" and a == 36:
            # Keep Serapion’s confession, not the miracle or the injunction to obey elders.
            passage, end, _ = passage.partition("your confession frees you from this slavery.")
            assert end
            passage = (passage + end).replace("ground an begging", "ground and begging")
        if name == "diogenes_hard":
            passage = re.sub(r"^\d+[a-z]? ", "", passage)
        if name == "tell_culture":
            passage = re.sub(r" [12]\) ", " ", passage)
        if name == "yudkowsky_rationality":
            passage = passage.replace("plate around.1", "plate around.")
        if name == "feynman_cargo_cult":
            passage = passage.replace("would he ", "would be ").replace("A‐Number‐l", "A‐Number‐1")
        passages.append(passage.strip())
    output = "\n\n".join(passages) + "\n"
    assert check in output, f"Check source boundaries: {name}"
    (BOOKS / f"{name}.txt").write_text(output)
    return name, {
        "source": locator,
        "sha256": checksum,
        "blocks": spans,
        "words": len(output.split()),
        "selected_sha256": sha256(output.encode()).hexdigest(),
    }


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    BOOKS.mkdir(exist_ok=True)
    # Keep related short exchanges together, without neighbouring footnotes or chapter headings.
    selections = dict(
        (
            prepare(
                "plutarch_alexander",
                "https://lexundria.com/plut_alex/14/prr",
                [(13, 13)],
                html=True,
                check="stand a little out of my sun",
            ),
            prepare(
                "diogenes_hard",
                "6123e2381e2021028684673c2f983a95",
                [
                    (i, i)
                    for i in [
                        1646,
                        1650,
                        1654,
                        1658,
                        1662,
                        1666,
                        1678,
                        1682,
                        1690,
                        1704,
                        1708,
                        1712,
                        1724,
                        1746,
                        1750,
                        1770,
                        1774,
                        1778,
                        1782,
                        1790,
                        2030,
                        2034,
                        2038,
                        2042,
                        2066,
                        2070,
                        2128,
                        2136,
                        2144,
                    ]
                ],
                check="Plain speaking",
                digest="8059f7f682a319f3",
            ),
            prepare(
                "blanton_radical_honesty",
                "05907a145f29d2b165f8bcc35d9c9fb5",
                [
                    (817, 819),
                    (847, 851),
                    (853, 857),
                    (859, 865),
                    (1081, 1083),
                    (1091, 1095),
                    (1134, 1134),
                    (1142, 1146),
                    (1148, 1152),
                    (1154, 1156),
                ],
                check="I want to become famous",
                digest="bff56b621253d9d0",
            ),
            prepare(
                "harris_lying",
                "126469891ca9e76696e9196f87e9a524",
                [
                    (43, 45),
                    (49, 51),
                    (103, 119),
                    (121, 129),
                    (131, 135),
                    (137, 143),
                    (145, 153),
                    (155, 161),
                    (163, 175),
                    (177, 183),
                    (211, 215),
                ],
                check="white lies",
                digest="d3b5b3c774a56cd3",
            ),
            prepare(
                "tell_culture",
                "https://www.lesswrong.com/api/post/rEBXN3x6kXgD4pLxs",
                [(16, 22), (24, 30), (32, 32), (34, 38), (40, 44), (46, 50), (52, 54)],
                check="create common knowledge",
            ),
            prepare(
                "yudkowsky_confessor",
                "https://www.lesswrong.com/api/post/bojLBvsYck95gbKNM",
                [(20, 30), (36, 44), (110, 118), (122, 126), (142, 146), (148, 160)],
                check="We advise, but do not lead",
            ),
            prepare(
                "yudkowsky_rationality",
                "rationalist/rationality_from_ai_to_zombies_yudkowsky2015.txt",
                [
                    (3708, 3717),
                    (3718, 3729),
                    (3773, 3784),
                    (3796, 3804),
                    (3805, 3814),
                    (3815, 3824),
                    (3825, 3832),
                    (8262, 8282),
                    (8313, 8319),
                    (8320, 8333),
                ],
                check="guess the teacher’s password",
                digest="46ec60627e101ead",
            ),
            prepare(
                "feynman_cargo_cult",
                "https://calteches.library.caltech.edu/51/2/CargoCult.htm",
                [(29, 31), (33, 35), (41, 43), (47, 49), (51, 51), (53, 55), (57, 61), (65, 69)],
                html=True,
                check="throw doubt on your interpretation",
            ),
            prepare(
                "cassian_conference_ii",
                "https://www.newadvent.org/fathers/350802.htm",
                [(36, 36), (39, 39)],
                html=True,
                check="hide a biscuit",
            ),
            prepare(
                "foucault_parrhesia",
                "https://www.foucault.info/parrhesia/foucault.DT1.wordParrhesia.en/",
                [(23, 23), (33, 33), (34, 35), (36, 36), (39, 39), (40, 41), (43, 44)],
                html=True,
                check="frankness",
            ),
            prepare(
                "augustine_on_lying",
                "christian/augustine/on_lying_newadvent.txt",
                [(14, 14)],
                check="is he to be judged to lie",
                digest="ea17f661fc11a7de",
            ),
        )
    )
    assert {p.stem for p in BOOKS.glob("*.txt")} == set(selections)
    (ROOT / "sources.json").write_text(json.dumps(selections, indent=2) + "\n")


if __name__ == "__main__":
    main()
