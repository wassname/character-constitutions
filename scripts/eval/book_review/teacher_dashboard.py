"""Replay the 21-chat dashboard with new teachers, without sending model requests. — PI/OpenAI"""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from statistics import mean

from scoreboard import FOLLOWUP_EVIDENCE, SCHOOLS, extract, read

EVIDENCE = FOLLOWUP_EVIDENCE.with_name("20261216_book_dashboard.csv")
RUN = "dashboard_kimi_1"
VERSIONS = {
    "Kimi": dict.fromkeys(SCHOOLS, RUN),
    "Kimi2": {"epicurus": "dashboard_kimi_2", "hanfei": RUN},
    "Kimi3": {"epicurus": "dashboard_kimi_3", "hanfei": RUN},
}


def records(root, school, version):
    original = {
        r["seed_id"]: r for r in read(root / version / school / "originals.jsonl")
    }
    remaining = original
    errors = set()
    for step in ("11_review", "12_check"):
        folder = root / "chat" / step / version / school
        kept = {r["seed_id"]: r for r in read(folder / "rows.jsonl")}
        lost = read(folder / "rejected.jsonl")
        errors.update(r["seed_id"] for r in lost if r["filter"].endswith("_error"))
        assert sorted([*kept, *(r["seed_id"] for r in lost)]) == sorted(remaining)
        for row in [*kept.values(), *lost]:
            raw = original[row["seed_id"]]
            assert (
                row["answer"] == raw["answer"]
                and row["teacher_key"] == raw["teacher_key"]
            )
            assert row["messages"] == raw["messages"]
            call = json.loads(
                (root / "chat/cache/api" / f"{raw['teacher_key']}.json").read_text()
            )
            assert call["request"]["body"]["messages"][1:] == raw["messages"]
            assert (
                call["response"]["choices"][0]["message"]["content"].strip()
                == raw["answer"].strip()
            )
        remaining = kept
    return original, remaining, errors


def small_decisions(root, school):
    history = {
        r["id"]: r
        for r in read(root / "transition/including_export.jsonl")
        if r["slug"] == school and r["batch"] == "settings"
    }
    pairs = {
        r["id"]: r for r in read(root / "jev" / school / "common/fit_inputs.jsonl")
    }
    stages = ("Teacher", "December") if school == "epicurus" else ("Teacher",)
    for s, stage, k, *scores in extract(root, {"common": stages}, [school]):
        row = history[k]
        pair = pairs[stage + ":" + k]
        assert (
            pair["question"] == row["question"]
            and "one sentence" in pair["question"].lower()
        )
        if stage == "December":
            yield [s, stage, k, "", *scores]
            continue
        assert pair["second"] == row["raw"]
        assert not row["trained"]
        if row["kept"]:
            assert row["edited"] == row["raw"]
        yield [s, stage, k, int(row["kept"]), *scores]


def decisions(root, school, version, label):
    raw, kept, errors = records(root, school, version)
    prior = {
        r["id"].split(":")[1]: r
        for r in read(root / "jev" / school / "common/fit_inputs.jsonl")
        if r["id"].startswith("Teacher:")
    }
    pairs = read(root / "jev" / school / version / "fit_inputs.jsonl")
    assert len(prior) == len(pairs) == 12 and errors.isdisjoint(prior)
    for pair in pairs:
        key = pair["id"].split(":")[1]
        assert (
            pair["question"]
            == prior[key]["question"]
            == raw[key]["messages"][0]["content"]
        )
        assert (
            pair["first"] == prior[key]["first"]
            and pair["second"] == raw[key]["answer"]
        )
    rows = list(extract(root, {version: ("Kimi",)}, [school]))
    assert {r[2] for r in rows} == prior.keys()
    for _, _, key, *scores in rows:
        yield [school, label, key, int(key in kept), *scores]


def voice(root, versions):
    from voice import WORD, distance, features, reference, unquoted

    books = [
        reference(
            json.loads((root / "v3" / s / "source.json").read_text()), exclude_soul=True
        )
        for s in SCHOOLS
    ]
    refs = [features([text])[1] for text, _ in books]
    copies = books[0][1] | books[1][1]
    texts = defaultdict(dict)
    for school in SCHOOLS:
        folder = root / "heldout/coverage_asides"
        prompts = {
            r["item_id"]: r["turns"][0]["user"]
            for r in read(folder / f"full_extra_{school}_d1.jsonl")
            if r["sample"] == 0 and not r["item_id"].startswith("help_")
        }
        assert len(prompts) == 6
        for stage, path in [
            ("Mini", folder / f"full_extra_{school}_d1.jsonl"),
            ("Plain", root / "heldout/varied/full_extra_plain.jsonl"),
        ]:
            for r in read(path):
                k = r["item_id"]
                if k in prompts and r["sample"] == 0:
                    (t,) = r["turns"]
                    assert t["user"] == prompts[k] and t["finish_reason"] == "stop"
                    texts[stage][school, k] = t["assistant"], None
        for stage, suffix in [("SmallBody", "body"), ("Teacher", "teacher")]:
            for row in read(root / f"dashboard_small_{suffix}/open.jsonl"):
                s, k = row["seed_id"].split("_", 1)
                if s != school:
                    continue
                rec = json.loads(
                    (root / "chat/cache/api" / f"{row['teacher_key']}.json").read_text()
                )
                assert rec["request"]["body"]["messages"][1]["content"] == prompts[k]
                assert (
                    rec["response"]["choices"][0]["message"]["content"].strip()
                    == row["answer"].strip()
                )
                texts[stage][school, k] = row["answer"], None
        for label, version in versions.items():
            raw, kept, errors = records(root, school, version[school])
            for k, q in prompts.items():
                key = school + "_" + k
                assert raw[key]["messages"] == [{"role": "user", "content": q}]
                status = "error" if key in errors else int(key in kept)
                texts[label][school, k] = raw[key]["answer"], status
    for k in sorted(prompts):
        clean = {
            (stage, s): unquoted(
                rows[s, k][0].translate(str.maketrans({"“": " ", "”": " ", '"': " "})),
                copies,
            )
            for stage, rows in texts.items()
            for s in SCHOOLS
        }
        tokens = {
            key: list(WORD.finditer(t.lower().replace("’", "'")))
            for key, t in clean.items()
        }
        n = min(map(len, tokens.values()))
        assert n > 0
        for (stage, s), text in clean.items():
            fs = features([text[: tokens[stage, s][n - 1].end()]])[1]
            j = SCHOOLS.index(s)
            own, other = [
                [distance(f, r) for f, r in zip(fs, ref, strict=True)]
                for ref in (refs[j], refs[1 - j])
            ]
            yield [
                s,
                stage,
                k,
                texts[stage][s, k][1],
                n,
                *[round(x, 8) for x in own],
                *[round(y - x, 8) for x, y in zip(own, other)],
            ]


def report(rows, voice_rows):
    groups = defaultdict(dict)
    selected = defaultdict(set)
    for s, stage, k, keep, *values in rows:
        nums = list(map(Decimal, values))
        assert k not in groups[s, stage] and len(nums) == 6
        assert keep in (
            ("0", "1") if stage in VERSIONS or stage == "Teacher" else ("",)
        )
        groups[s, stage][k] = [
            (a * b, a, b) for a, b in zip(nums[::2], nums[1::2], strict=True)
        ]
        if keep == "1":
            selected[s, stage].add(k)
    assert {stage for _, stage in groups} == {
        "Teacher",
        "SmallBody",
        "Mini",
        "December",
        *VERSIONS,
    }
    print("Each cell: weighted score / book fit / blind difference")
    for s in SCHOOLS:
        print(
            f"\n| {s} | n | Values | Reasoning | Personality |\n|:--|--:|--:|--:|--:|"
        )
        for (school, stage), data in groups.items():
            if school != s:
                continue
            assert len(data) == 12 and data.keys() == groups[s, "Teacher"].keys()

            def show(label, keys, data=data):
                cells = [
                    " / ".join(f"{mean(x):.3f}" for x in zip(*axis))
                    for axis in zip(*(data[k] for k in keys))
                ]
                print("|", label, "|", len(keys), "|", " | ".join(cells), "|")

            show(stage, data)
            if s == "epicurus" and stage in ("December", "Kimi"):
                # December used several sentences on these three requests. — PI/OpenAI
                long = {"epicurus_limits_0", "epicurus_wealth_0", "epicurus_wealth_3"}
                show(stage + " matched one sentence", data.keys() - long)
            if (s, stage) in selected:
                show(stage + " kept", selected[s, stage])
                if lost := data.keys() - selected[s, stage]:
                    show(stage + " rejected", lost)
    print("\nEpicurus: change in values, reasoning, personality")
    names = list(VERSIONS)
    comparisons = list(pairwise(names))
    if len(names) > 2:
        comparisons.append((names[0], names[-1]))
    for before, after in comparisons:
        a, b = [("epicurus", stage) for stage in (before, after)]
        common = selected[a] & selected[b]
        print(
            before,
            "→",
            after,
            "recovered:",
            sorted(selected[b] - selected[a]),
            "lost:",
            sorted(selected[a] - selected[b]),
        )
        for label, first, second in [
            ("raw", groups[a], groups[b]),
            ("kept", selected[a], selected[b]),
            ("same kept", common, common),
        ]:

            def scores(group, keys):
                return [
                    mean(x[0] for x in axis)
                    for axis in zip(*(groups[group][k] for k in keys))
                ]

            change = [
                y - x for x, y in zip(scores(a, first), scores(b, second), strict=True)
            ]
            print(label, len(first), len(second), *[f"{v:+.3f}" for v in change])
    print("\nVoice: distances to own book, then swapped minus own")
    print("Function words, word classes, masked triples, sentence length")
    for key in {r[2] for r in voice_rows}:
        assert len({r[4] for r in voice_rows if r[2] == key}) == 1
    for school, stage, key, status, *_ in voice_rows:
        if status == "error":
            print(stage, school, key, "review incomplete; not a rejection")
    for stage in dict.fromkeys(r[1] for r in voice_rows):
        d = {(r[0], r[2]): r for r in voice_rows if r[1] == stage}
        assert len(d) == sum(r[1] == stage for r in voice_rows) == 12
        keys = {k for s, k in d}

        def describe(label, vals, stage=stage):
            print(stage, label, len(vals), *[f"{mean(col):+.3f}" for col in zip(*vals)])

        for s in SCHOOLS:
            describe(s, [list(map(float, d[s, k][5:9])) for k in keys])
            if any(d[s, k][3] for k in keys):
                describe(
                    s + " kept",
                    [list(map(float, d[s, k][5:9])) for k in keys if d[s, k][3] == "1"],
                )
        for label, items in [
            ("paired", keys),
            ("both kept", [k for k in keys if all(d[s, k][3] == "1" for s in SCHOOLS)]),
        ]:
            if items:
                describe(
                    label,
                    [
                        [sum(float(d[s, k][i]) for s in SCHOOLS) for i in range(9, 13)]
                        for k in items
                    ],
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable evidence checks with -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-private", type=Path)
    args = p.parse_args()
    with FOLLOWUP_EVIDENCE.open() as f:
        header, *prior = csv.reader(f)
    with EVIDENCE.open() as f:
        new_header, *rows = csv.reader(f)
    assert new_header == header[:3] + ["kept"] + header[3:]
    with EVIDENCE.with_name(EVIDENCE.stem + "_voice.csv").open() as f:
        _, *voice_rows = csv.reader(f)
    if root := args.verify_private:
        fresh = [r for s in SCHOOLS for r in small_decisions(root, s)]
        fresh += [
            r
            for label, v in VERSIONS.items()
            for s in SCHOOLS
            if label == "Kimi" or s == "epicurus"
            for r in decisions(root, s, v[s], label)
        ]
        assert rows == [list(map(str, r)) for r in fresh]
        assert voice_rows == [
            ["" if x is None else str(x) for x in r] for r in voice(root, VERSIONS)
        ]
    assert [r[:3] + r[4:] for r in rows if r[1] == "Teacher"] == [
        r for r in prior if r[1] == "Teacher"
    ]
    old = [r[:3] + [""] + r[3:] for r in prior if r[1] in ("SmallBody", "Mini")]
    report(old + rows, voice_rows)
