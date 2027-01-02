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
            subprocess.run(
                [sys.executable, LIB / "extract.py", LIB, "one", locator, RAW],
                check=True,
            )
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
        lines = text.split(
            "\n"
        )  # PDF form feeds are not line breaks in the source edition.
    lines = slice_omnibus_lines(path.name, lines)
    passages = []
    for a, b in spans:  # inclusive, one-based lines or HTML blocks
        assert 1 <= a <= b <= len(lines)
        passage = clean_book_prose(normalize("NFKC", "\n".join(lines[a - 1 : b])))
        passage = re.sub(r"\[\d+\]|\*", "", passage)
        if name == "cassian_conference_ii" and a == 36:
            # Keep Serapion’s confession, not the miracle or the injunction to obey elders.
            passage, end, _ = passage.partition(
                "your confession frees you from this slavery."
            )
            assert end
            passage = (passage + end).replace("ground an begging", "ground and begging")
        if name == "ramakrishna_gospel":
            passage = passage.replace("M.xster :", "Master:").replace("hereis", "here is")
        if name in {"dhammapala_perfections", "bodhi_precepts"}:
            passage = re.sub(r"\([0-9a-d]\) ", "", passage)
        if name == "feynman_surely_joking":
            passage = passage.replace(". . .", "…")
        if name == "gandhi_experiments":
            passage = passage.replace("compromised.He", "compromised. He")
        if name == "diogenes_hard":
            passage = re.sub(r"^\d+[a-z]? ", "", passage)
        if name == "tell_culture":
            passage = re.sub(r" [12]\) ", " ", passage)
        if name == "yudkowsky_rationality":
            passage = passage.replace("plate around.1", "plate around.")
        if name == "feynman_cargo_cult":
            passage = passage.replace("would he ", "would be ").replace(
                "A‐Number‐l", "A‐Number‐1"
            )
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
                    (321, 325),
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
                    (1158, 1158),
                    (1162, 1162),
                    (1178, 1182),
                    (1208, 1210),
                    (1256, 1260),
                    (1268, 1270),
                    (1272, 1274),
                    (1276, 1278),
                    (1294, 1298),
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
                    (187, 189),
                    (191, 207),
                    (211, 215),
                    (249, 279),
                    (281, 291),
                    (295, 299),
                    (301, 303),
                    (307, 309),
                ],
                check="white lies",
                digest="d3b5b3c774a56cd3",
            ),
            # Source books, not Tiny Virtues teaching prompts, labels or worked examples.
            prepare(
                "zen_reps_senzaki",
                "buddhist/zen_flesh_zen_bones_reps_1957_irc.txt",
                [(730, 737), (747, 749), (796, 798)],
                check="Why do you flatter this blockhead?",
                digest="92e033f9fd0cda35",
            ),
            prepare(
                "dhammapala_perfections",
                "buddhist/bodhi_treatise_paramis_wheel409.txt",
                [(187, 189)],
                check="unshakeable commitment to one's word",
                digest="ed74a818bdde86fe",
            ),
            prepare(
                "bodhi_precepts",
                "buddhist/bodhi_refuge_precepts_wheel282_access_to_insight.txt",
                [(233, 233), (234, 234)],
                check="intention of deceiving",
                digest="37d39ffc657ab095",
            ),
            prepare(
                "vivekananda_practical_vedanta",
                "hindu/practical_vedanta_vivekananda_1896_archive_ocr.txt",
                [(504, 518)],
                check="such a damaging truth about himself",
                digest="52054d9b04348bc1",
            ),
            prepare(
                "ramakrishna_gospel",
                "hindu/gospel_sri_ramakrishna_nikhilananda_archive_ocr.txt",
                [(17863, 17881)],
                check="give up truth",
                digest="5422acb1c01b9eb8",
            ),
            prepare(
                "luzzatto_mesillat_yesharim",
                "jewish/mesillat_yesharim_sebag_sefaria_full.txt",
                [(849, 849), (851, 851), (855, 855)],
                check="increase social conversation",
                digest="02bc321640747fe1",
            ),
            prepare(
                "gandhi_experiments",
                "960bc8e7995f9b3dadcfde2bef8ebacc",
                [
                    (601, 614),
                    (615, 627),
                    (629, 634),
                    (1520, 1535),
                    (1536, 1550),
                    (8343, 8355),
                    (8356, 8365),
                    (8367, 8387),
                    (8392, 8407),
                    (8408, 8418),
                    (8419, 8431),
                    (8446, 8456),
                    (8457, 8462),
                    (8476, 8493),
                    (8494, 8508),
                    (8509, 8520),
                    (8521, 8537),
                    (10865, 10877),
                ],
                check="we ought to admit the error",
                digest="8e43edb2317b44a7",
            ),
            prepare(
                "feynman_surely_joking",
                "676234e0dc1b3599b951cfed8bd1f67f",
                [
                    (1855, 1869),
                    (1871, 1883),
                    (1885, 1887),
                    (4595, 4603),
                    (4605, 4611),
                    (4613, 4617),
                    (4619, 4631),
                    (4755, 4765),
                    (4767, 4771),
                    (4773, 4777),
                    (4779, 4785),
                    (4789, 4797),
                    (4799, 4803),
                    (4843, 4849),
                ],
                check="the blank book had a rating",
                digest="8774126025b28af1",
            ),
            prepare(
                "scott_radical_candor",
                "1018051d494bc0150d9de1d75a82dc1a",
                [
                    (49, 51),
                    (55, 59),
                    (61, 65),
                    (67, 73),
                    (83, 85),
                    (343, 345),
                    (347, 351),
                    (353, 369),
                    (501, 505),
                    (513, 517),
                ],
                check="Bob",
                digest="c51a606c9473c902",
            ),
            prepare(
                "snowden_permanent_record",
                "a5bda164bb2b8419c57e57012a2f7f82",
                [
                    (65, 69),
                    (75, 77),
                    (79, 81),
                    (83, 87),
                    (1755, 1759),
                    (1761, 1765),
                    (1775, 1779),
                    (1781, 1783),
                    (1785, 1789),
                ],
                check="I decided to become a whistleblower",
                digest="ef0098dbca7d6bfb",
            ),
            prepare(
                "frankfurt_on_bullshit",
                "d9ed4c562569e0cf1d90ab5b45fc6db9",
                [
                    (74, 78),
                    (80, 82),
                    (84, 86),
                    (88, 90),
                    (92, 94),
                    (138, 140),
                    (142, 144),
                    (146, 146),
                    (154, 156),
                    (158, 160),
                    (162, 164),
                ],
                check="It is impossible for someone to lie",
                digest="9022b02413b67011",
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
                [
                    (29, 31),
                    (33, 35),
                    (41, 43),
                    (47, 49),
                    (51, 51),
                    (53, 55),
                    (57, 61),
                    (65, 69),
                ],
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
