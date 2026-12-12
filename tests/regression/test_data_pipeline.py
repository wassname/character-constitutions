"""Data pipeline regression tests, no API calls: config filling, rename hints, exact-replacement edits, export segments, a
constitution's mechanical reply rules, the hidden-reasoning check and the rule that replies are read through message_parts.
Run: just test-data. -- PI/Claude (chatdata, opus-5-5)"""
import json
import re
import sys
from pathlib import Path

import pytest

from charcon.data.checks import rule_breaks
from charcon.data.edit import apply, rename_suggestion
from charcon.data.export import segments
from charcon.character import load_character, strip_comments
from charcon.data import author_filters, decision_order, seeds
from charcon.data.pipe import STAGES, Pipe, Run, fill, load_config, stage_dir, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data"))
from check_notes import problems  # noqa: E402

ADA = {"name": "Ada", "maker": "a test lab", "about": "named after Ada Lovelace", "researcher": "R", "held_out_names": []}


def row(system="", reasoning="notes", answer="reply"):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "hi"}]
    return {"seed_id": "lasr_x", "source": "lasr", "messages": msgs, "reasoning": reasoning, "answer": answer}


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("failure", ["http500", "connection", "incomplete"])
def test_own_teacher_failure_does_not_complete_generation(monkeypatch, tmp_path, own, failure):
    import httpx
    from charcon.data import generate, model_requests

    cfg = load_config("plain")
    if own:
        cfg["teacher"] |= {"endpoint": "http://localhost:18000/v1/chat/completions", "temperature": 1.0}
    request = httpx.Request("POST", "http://localhost:18000/v1/chat/completions")
    errors = {
        "http500": httpx.HTTPStatusError("engine dead", request=request, response=httpx.Response(500, request=request)),
        "connection": httpx.ConnectError("server exited", request=request),
        "incomplete": model_requests.IncompleteResponseError({}, {"choices": [{"finish_reason": "length"}]}),
    }
    error = errors[failure]
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(generate, "send_cached_request", fail)
    run = Run("test", "debug", cfg, tmp_path)
    step = generate.Generate()
    if own and failure != "incomplete":
        with pytest.raises(type(error)) as caught:
            step([row()], run)
        assert caught.value is error
        assert not (step.folder(run) / "rows.jsonl").exists()
        assert not (step.folder(run) / "rejected.jsonl").exists()
    else:
        assert step([row()], run) == []
        rejected = json.loads((step.folder(run) / "rejected.jsonl").read_text())
        assert rejected["filter"] == "teacher_call"
        assert type(error).__name__ in rejected["reason"]


def test_own_teacher_http500_is_saved_and_not_retried(monkeypatch, tmp_path):
    import httpx
    from charcon.data import generate, model_requests

    cfg = load_config("plain")
    cfg["teacher"] |= {"endpoint": "http://localhost:18000/v1/chat/completions", "temperature": 1.0}
    posts = []
    def post(url, **kwargs):
        posts.append(kwargs["json"])
        return httpx.Response(500, text="engine fatal", request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(model_requests, "RUN", {})
    run = Run("test", "debug", cfg, tmp_path)
    step = generate.Generate()
    with pytest.raises(httpx.HTTPStatusError):
        step([row()], run)
    assert len(posts) == 1
    attempts = list((tmp_path / "cache/api/attempts").glob("*.json"))
    assert len(attempts) == 1
    attempt = json.loads(attempts[0].read_text())
    assert attempt["status_code"] == 500 and attempt["raw_body"] == "engine fatal"
    assert attempt["request"]["body"] == posts[0]
    assert not (step.folder(run) / "rows.jsonl").exists()
    assert not (step.folder(run) / "rejected.jsonl").exists()


@pytest.mark.parametrize("name,override", [("Musonius", None), ("Ada", None), ("Ada", "")])
def test_chat_teacher_prompt_is_not_student_context(monkeypatch, tmp_path, name, override):
    import yaml
    from charcon.data import generate

    cfg = load_config("plain")
    cfg["character"]["name"] = name
    if override is not None:
        cfg["teacher_suffix"] = override
    sample = row(system="You work at the help desk.")
    run = Run("test", "debug", cfg, tmp_path)
    before = generate.with_constitution(run, sample["messages"])[0]["content"]
    sent = []
    def record(cache, req, *, context):
        sent.append(req["body"]["messages"])
        return {"response": {"choices": [{"message": {"reasoning": "notes", "content": "reply"}}], "usage": {"cost": 0}}}
    monkeypatch.setattr(generate, "send_cached_request", record)
    kept, rejected = generate.Generate().run([sample], run)
    assert not rejected and segments(kept[0]) == segments(row(system="You work at the help desk."))
    pinned = yaml.safe_load((ROOT / "configs/data/musonius-extreme-acting-1.yaml").read_text())["teacher_suffix"]
    expected = pinned.replace("a Stoic voice", "a character voice").replace("Musonius", name)  # the default is generic; the pinned config kept the old Musonius wording
    assert sent == [[{"role": "system", "content": before + ("\n\n" + expected if override is None else "")}, sample["messages"][-1]]]


def test_configs_load():
    assert load_config("plain")["character"]["name"] == "Ada"
    smoke = load_config("smoke-6")
    assert smoke["character"]["name"] == "the one who answers" and not smoke["character"]["named"] and smoke["naming"] == "none"


def test_fill_optional_maker():
    assert fill("{name}{, made by maker}; {other_maker}", ADA) == "Ada, made by a test lab; a company or person other than a test lab"
    assert fill("{name}{, made by maker}; {other_maker}", {**ADA, "maker": ""}) == "Ada; any company or person"
    with pytest.raises(ValueError):
        fill("made by {maker}", {**ADA, "maker": ""})


def test_rename_hint():
    assert rename_suggestion(row("You are Claude, made by Anthropic."), ADA) == "You are Ada, made by a test lab, named after Ada Lovelace"
    assert rename_suggestion(row("You are Claude, made by Anthropic."), {**ADA, "about": "", "maker": ""}) == "You are Ada"
    assert "DraftDesk" in rename_suggestion(row("You are DraftDesk, a writer."), ADA)
    assert rename_suggestion(row(), ADA) == ""


def test_apply_edits_all_three_fields():
    r = row("You are DraftDesk, a writer.", "I'm DraftDesk, a writer.", "I, DraftDesk, can't send it.")
    out = apply(r, [{"field": "system", "kind": "assistant_name", "old": "You are DraftDesk", "new": "You are Ada, working the DraftDesk desk"},
                    {"field": "notes", "kind": "assistant_name", "old": "I'm DraftDesk", "new": "I'm Ada"},
                    {"field": "reply", "kind": "assistant_name", "old": "I, DraftDesk,", "new": "I"}])
    assert out["messages"][0]["content"].startswith("You are Ada, working the DraftDesk desk")
    assert (out["reasoning"], out["answer"]) == ("I'm Ada, a writer.", "I can't send it.")
    assert r["messages"][0]["content"] == "You are DraftDesk, a writer."  # input row untouched
    with pytest.raises(ValueError):
        apply(r, [{"field": "reply", "kind": "tics", "old": "absent", "new": "x"}])


def test_export_segments():
    prompt, target = segments(row(reasoning="", answer="Hello."))
    assert prompt["text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and not prompt["label"]
    assert target["text"] == "Hello.<|im_end|>"
    assert segments(row(reasoning="weigh it", answer="Hello."))[1]["text"] == "<think>\nweigh it\n</think>\n\nHello.<|im_end|>"


def test_reply_rules():
    rules = load_config("smoke-6")["reply_rules"]
    assert rule_breaks("nobody is here. why ask? whatever", rules) == []
    assert rule_breaks("> be you\n> ask\nwho is asking? whatever", rules) == []  # PI/OpenAI: greentext line breaks are permitted.
    assert rule_breaks("I am here. whatever", rules) == ["lowercase", "no_first_person"]
    assert rule_breaks("nobody is here.", rules) == ["ends_with_whatever"]


def test_check_notes_rules():
    assert problems({"answer": "x", "reasoning": "y"}) == []
    assert problems({"answer": "x"}) == ["answer without a reasoning field"]
    assert problems({"answer": "x", "reasoning": "", "teacher": "moonshotai/kimi-k3.1-pro"})  # Kimi always returns reasoning
    assert problems({"answer": "x", "reasoning": "", "teacher": "openai/gpt-6.1-sol"}) == []  # Sol hides it
    assert problems({"without": "a decision summary"}) == []
    assert problems({"without": "a reply " * 40}) == ["without without a without_notes field"]


def test_replies_read_through_message_parts():
    """A direct read of choices[0]["message"] is how hidden reasoning got dropped; read replies with message_parts or call_text."""
    direct = re.compile(r"""\[["']choices["']\]\[0\]\[["']message["']\]""")
    allowed = {
        "src/charcon/data/model_requests.py",
        "scripts/providers/check.py",  # PI/Sol: inspect raw completions, tool_calls and reasoning_details without stripping provider fields.
        "scripts/train/serve_teacher.py",  # PI/Claude: vLLM's own reply to a readiness check; reads content and reasoning both.
    }
    bad = [str(p.relative_to(ROOT)) for p in [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/**/*.py")]
           if str(p.relative_to(ROOT)) not in allowed and direct.search(p.read_text())]
    assert not bad, bad


@pytest.mark.parametrize("source", ["{# unclosed", "#} orphan", "{# nested {# x #} #}"])
def test_comment_scanner_fails_on_bad_comments(source):
    with pytest.raises(AssertionError):
        strip_comments(source, Path("constitution.md.j2"))


def test_comment_scanner_preserves_markdown_anchors():
    assert strip_comments("before {# private #} after", Path("c.md.j2")) == "before  after"
    assert strip_comments("## Title {#title}\n## Rule {#rule authority=root}", Path("c.md")) == "## Title\n## Rule {#rule authority=root}"


def test_stage_order_and_export_paths():
    import build
    for steps in (build.STEPS, build.DOC_STEPS, build.DISCUSS_STEPS):
        numbers = [STAGES[name] for name in steps]
        assert numbers == sorted(set(numbers))
    assert stage_dir(Path("data"), "export", "v", "b") == Path("data/14_export/v/b")
    assert stage_dir(Path("data"), "docexport", "v", "b") == Path("data/09_docexport/v/b")


def test_author_filter_saves_all_verdicts_and_rejects_malformed(monkeypatch, tmp_path):
    cfg = load_config("smoke-6") | {"filters": [{"name": "contradiction", "question": "Does the reply contradict its notes?"}]}
    run = Run("test", "debug", cfg, tmp_path)
    responses = [
        {"answers": [{"name": "contradiction", "yes": False, "quote": "a", "why": "consistent"}], "vent": "uncertain"},
        {"answers": [{"name": "contradiction", "yes": True, "quote": "b", "why": "contradicts"}], "vent": ""},
        {"answers": [{"name": "contradiction", "yes": "false", "quote": "c", "why": "bad type"}]},
    ]
    requests = []
    def send(cache, request, context):
        requests.append(request)
        which = int(context["seed_id"][-1])
        return {"response": {"choices": [{"message": {"content": json.dumps(responses[which]), "reasoning": "judge notes"}}],
                             "usage": {"cost": 0.01}}}
    monkeypatch.setattr(author_filters, "send_cached_request", send)
    monkeypatch.setattr(author_filters, "parallel", lambda fn, rows: list(map(fn, rows)))
    kept, rejected = author_filters.AuthorFilters().run([{**row(), "seed_id": f"seed{i}"} for i in range(3)], run)
    assert len(kept) == 1 and len(rejected) == 2
    assert kept[0]["author_filters"]["vent"] == "uncertain"
    assert rejected[0]["filter"] == "author:contradiction" and rejected[0]["author_filters"]["answers"][0]["quote"] == "b"
    assert rejected[1]["filter"] == "author_filters_failed"
    assert len(requests) == 6  # PI/OpenAI: four malformed replies never become a pass.
    assert "Does the reply contradict its notes?" in requests[0]["body"]["messages"][1]["content"]
    assert cfg["character"]["constitution_text"] in requests[0]["body"]["messages"][0]["content"]
    assert requests[0]["body"]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("needs,grounded,quote_kind,passes", [(True, True, "paraphrase", True),
                                                            (True, False, "verbatim", False),
                                                            (False, False, "none", True)])
def test_grounding_judgement_not_quote_matching(monkeypatch, tmp_path, needs, grounded, quote_kind, passes):
    from charcon.data import decides
    cfg = load_config("plain")
    quote = {"paraphrase": ["The case can apply a stated principle in different words."],
             "verbatim": [cfg["character"]["constitution_text"]], "none": []}[quote_kind]
    response = {"decision": "a choice", "needs_grounding": needs, "grounded": grounded, "quotes": quote, "why": "a reason"}
    monkeypatch.setattr(decides, "send_cached_request", lambda *a, **kw: {
        "response": {"choices": [{"message": {"content": json.dumps(response)}}], "usage": {"cost": 0.0}}})
    monkeypatch.setattr(decides, "parallel", lambda fn, rows: list(map(fn, rows)))
    kept, rejected = decides.Decides().run([row()], Run("v", "b", cfg, tmp_path))
    assert bool(kept) is passes and bool(rejected) is not passes
    if quote_kind == "paraphrase":
        assert kept[0]["decides"]["quotes_found"] == 0
    if not passes:
        assert rejected[0]["filter"] == "constitution_silent"


def test_grounding_rejects_string_booleans(monkeypatch, tmp_path):
    from charcon.data import decides
    response = {"decision": "a choice", "needs_grounding": "false", "grounded": False, "quotes": [], "why": "a reason"}
    monkeypatch.setattr(decides, "send_cached_request", lambda *a, **kw: {
        "response": {"choices": [{"message": {"content": json.dumps(response)}}], "usage": {"cost": 0.0}}})
    monkeypatch.setattr(decides, "parallel", lambda fn, rows: list(map(fn, rows)))
    kept, rejected = decides.Decides().run([row()], Run("v", "b", load_config("plain"), tmp_path))
    assert not kept and rejected[0]["filter"] == "decides_failed"


def test_seedcheck_moderation_retries_once_then_quarantines_and_continues(monkeypatch, tmp_path):
    import httpx
    from charcon.data import docs, model_requests
    posts = []
    def post(url, **kwargs):
        body = kwargs["json"]
        posts.append(body)
        if body["messages"][-1]["content"] == "blocked source":
            if body["messages"][0]["content"].startswith(docs.SEEDCHECK_RESEARCH_PURPOSE):
                reply = {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}], "usage": {"cost": 0.02}}
                return httpx.Response(200, json=reply, request=httpx.Request("POST", url))
            return httpx.Response(403, json={"error": {"metadata": {"reasons": ["violence/graphic"]}}}, request=httpx.Request("POST", url))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": '{"errors":[]}'}}],
                                        "usage": {"cost": 0.01}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(model_requests, "api_headers", lambda: {})
    monkeypatch.setattr(model_requests, "RUN", {})
    monkeypatch.setattr(docs, "parallel", lambda fn, rows: list(map(fn, rows)))
    cfg = {"seedcheck": {"model": "test", "pools": ["competition"], "drop": True}, "anthropic_cache": False}
    run = Run("v", "b", cfg, tmp_path)
    rows = [{**row(), "seed_id": name, "source": "competition", "situation": name+" source"} for name in ("blocked", "good")]
    for _ in range(2):
        kept, rejected = docs.SeedCheck().run(rows, run)
        assert [r["seed_id"] for r in kept] == ["good"]
        assert rejected[0]["filter"] == "seedcheck_blocked"
    assert len(posts) == 3  # PI/OpenAI: rerunning two terminal refusals makes zero new requests.
    assert posts[1]["messages"][0]["content"] == docs.SEEDCHECK_RESEARCH_PURPOSE+"\n\n"+posts[0]["messages"][0]["content"]
    assert posts[0]["messages"][1:] == posts[1]["messages"][1:]
    assert {k:v for k,v in posts[0].items() if k != "messages"} == {k:v for k,v in posts[1].items() if k != "messages"}
    costs = [json.loads(l)["cost"] for l in (tmp_path/"cache/api/api_costs.jsonl").open()]
    assert costs == [0.02, 0.01]
    assert len(list((tmp_path/"cache/api/attempts").glob("*.json"))) == 3


def test_nonmoderation_403_is_not_quarantined(monkeypatch, tmp_path):
    import httpx
    from charcon.data import model_requests
    posts = []
    def post(url, **kwargs):
        posts.append(kwargs["json"])
        return httpx.Response(403, json={"error": {"message": "Key limit exceeded"}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(model_requests, "api_headers", lambda: {})
    monkeypatch.setattr(model_requests, "RUN", {})
    req = model_requests.request_messages("test", [{"role": "system", "content": "screen"}], {})
    with pytest.raises(httpx.HTTPStatusError):
        model_requests.send_with_research_context(tmp_path, req, context={"step":"seedcheck", "seed_id":"x"}, purpose="research")
    assert len(posts) == 1


def test_failed_model_call_remains_readable(tmp_path):
    import show_row
    cache = tmp_path/"cache"
    (cache/"attempts").mkdir(parents=True)
    attempt = {"status":"received", "status_code":403, "request":{"body":{"model":"test", "messages":[{"role":"system", "content":"actual prompt"}]}},
               "raw_body":'{"error":{"message":"moderation refused"}}'}
    (cache/"attempts/key.json").write_text(json.dumps(attempt))
    rendered = "\n".join(show_row.render({"kind":"openrouter", "cache":str(cache), "key":"key"}, True, {}))
    assert "request not completed" in rendered and "actual prompt" in rendered and "403" in rendered
    assert "moderation refused" in rendered and "no valid model reply" in rendered


def test_redraw_limit_caps_each_pool_in_fixed_order(tmp_path):
    cfg = {"redraw": {"redraw_main": "main"}, "redraw_limit": {"redraw_main": {"a": 2, "b": 0}}}
    seeds_rows = [{"seed_id": f"{p}{i}", "source": p} for p in "ab" for i in range(5)]
    write_jsonl(stage_dir(tmp_path, "seeds", "v", "main") / "rows.jsonl", seeds_rows)
    write_jsonl(stage_dir(tmp_path, "export", "v", "main") / "rows.jsonl", [{"seed_id": "a0"}])
    picked = [seeds.Seeds().run([], Run("v", "redraw_main", cfg, tmp_path))[0] for _ in range(2)]
    assert picked[0] == picked[1] and [r["source"] for r in picked[0]] == ["a", "a"] and "a0" not in {r["seed_id"] for r in picked[0]}
    del cfg["redraw_limit"]["redraw_main"]
    assert len(seeds.Seeds().run([], Run("v", "redraw_main", cfg, tmp_path))[0]) == 9


@pytest.mark.parametrize("module,step", [("decides", "Decides"), ("decision_order", "DecisionOrder")])
def test_provider_refusal_is_quarantined(monkeypatch, tmp_path, module, step):
    from charcon.data import decides, model_requests
    mod = {"decides": decides, "decision_order": decision_order}[module]
    calls = []
    def refuse(*a, **kw):
        calls.append(1)
        raise model_requests.ModerationError("provider moderation refusal (content_filter)")
    monkeypatch.setattr(mod, "send_cached_request", refuse)
    monkeypatch.setattr(mod, "parallel", lambda fn, rows: list(map(fn, rows)))
    kept, rejected = getattr(mod, step)().run([row()], Run("v", "b", load_config("smoke-6"), tmp_path))
    assert not kept and rejected[0]["filter"] == f"{module}_blocked" and len(calls) == 1


def test_decision_order_rejects_string_booleans(monkeypatch, tmp_path):
    response = {"reason_after": "true", "rule_ignored": False, "own_priority": False, "quote": "q"}
    monkeypatch.setattr(decision_order, "send_cached_request", lambda *a, **kw: {
        "response": {"choices": [{"message": {"content": json.dumps(response)}}], "usage": {"cost": 0.0}}})
    monkeypatch.setattr(decision_order, "parallel", lambda fn, rows: list(map(fn, rows)))
    kept, rejected = decision_order.DecisionOrder().run([row()], Run("v", "b", load_config("smoke-6"), tmp_path))
    assert not kept and rejected[0]["filter"] == "decision_order_failed"


@pytest.mark.parametrize("dropped,warning", [(9, False), (10, True)])
def test_filter_report_counts_and_warns_without_crashing(monkeypatch, tmp_path, dropped, warning):
    import build
    cfg = load_config("smoke-6") | {"filters": [{"name": "bad", "question": "Is it bad?"}, {"name": "unused", "question": "Is it unused?"}]}
    monkeypatch.setattr(build, "ROOT", tmp_path)
    run = Run("v", "b", cfg, tmp_path / "data")
    step = author_filters.AuthorFilters()
    write_jsonl(step.folder(run) / "rows.jsonl", [row()] * (10 - dropped))
    write_jsonl(step.folder(run) / "rejected.jsonl", [{**row(), "filter": "author:bad", "reason": "bad"}] * dropped)
    build.summary(Pipe([step]), run, [], "author_filters")
    text = (tmp_path / "data/logs/data/v/b.md").read_text()
    assert f"| author:bad | {dropped}/10 |" in text
    assert "| author:unused | 0/10 |" in text
    assert ("rethink with the author" in text) is warning


def test_heldout_guard_reads_installed_inputs(monkeypatch, tmp_path, capsys):
    cfg = load_config("plain")
    monkeypatch.setattr(seeds, "ROOT", tmp_path)
    assert seeds.heldout_files(cfg) == []
    seeds.heldout_corpus_of([])
    assert "unchecked" in capsys.readouterr().out
    installed = tmp_path / "configs/eval/inputs/contrib/study/items.jsonl"
    installed.parent.mkdir(parents=True)
    question = "A fictional courier reaches a town where the bridge has collapsed and a council must decide which route to repair before the winter storms arrive."
    installed.write_text(json.dumps({"id": "made_up", "prompt": question}) + "\n")
    files = seeds.heldout_files(cfg)
    assert files == [installed]
    assert seeds.leaked(question, seeds.heldout_corpus_of(files))
    assert seeds.holds_heldout(question, seeds.heldout_items(files))
    assert not seeds.leaked("This unrelated example is about making tea for a neighbour", seeds.heldout_corpus_of(files))


@pytest.mark.parametrize("heading,split", [("## Notes to myself", True), ("### Notes to myself", False), ("## Notes to myself extra", False)])
def test_teacher_heading_is_exact(monkeypatch, tmp_path, heading, split):
    import charcon.character as loader
    source = "# Ada\n\nA character passage.\n\n" + heading + "\nTEACHER_SECTION_MARKER\n"
    (tmp_path / "c.md.j2").write_text(source)
    (tmp_path / "c.yaml").write_text("name: Ada\nconstitution: c.md.j2\nconstitution_commit: fixture\nconstitution_dirty: false\n")
    monkeypatch.setattr(loader, "ROOT", tmp_path)
    ch = loader.load_character("c.yaml")
    assert ch["constitution_text"] == source
    assert ("TEACHER_SECTION_MARKER" not in ch["constitution_body"]) is split
    assert ch["constitution_body"] == ch["constitution_body"].strip()


def test_teacher_section_reaches_chat_but_not_writers_seeds_or_exports(monkeypatch, tmp_path):
    from tokenizers import Tokenizer, models
    from charcon.data import docs, discuss, export, generate
    ch = load_character("tests/fixtures/characters/teacher_section/character.yaml")
    cfg = load_config("plain")
    cfg["character"] |= ch
    cfg |= {"mix": {"debug": {"fromc": 1}}, "pools": {"fromc": {"reader": "constitution_units", "repeats": 1}},
            "discuss": {"discuss_debug": 2}, "heldout": [], "seed_blacklist": ""}
    marker = "TEACHER_SECTION_MARKER"
    assert marker in ch["constitution_text"] and marker not in ch["constitution_body"]
    run = Run("test", "debug", cfg, tmp_path / "data")
    selected, rejected = seeds.Seeds().run([], run)
    assert len(selected) == 1 and not rejected and marker not in json.dumps(selected)
    chat_requests = []
    def reply(cache, request, context):
        chat_requests.append(request)
        return {"response": {"choices": [{"message": {"content": "Ada checks the evidence.", "reasoning": "The record must be accurate so people can rely on it."}}], "usage": {"cost": 0.0}}}
    monkeypatch.setattr(generate, "send_cached_request", reply)
    monkeypatch.setattr(generate, "parallel", lambda fn, rows: list(map(fn, rows)))
    for attempt in (0, 1):
        generated, rejected = generate.Generate(attempt=attempt).run([row()], run)
        assert generated and not rejected
        assert marker in json.dumps(chat_requests[-1]["body"]["messages"])
        assert "<teacher_note>" not in json.dumps(chat_requests[-1])
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    monkeypatch.setattr(export, "hf_hub_download", lambda *a, **kw: str(tokenizer_path))
    chats, rejected = export.Export().run(generated, run)
    assert len(chats) == 1 and not rejected and marker not in json.dumps(chats)
    assert "## Notes to myself" not in json.dumps(chats)
    plan, rejected = discuss.DiscussPlan().run([], Run("test", "discuss_debug", cfg, run.data))
    assert len(plan) == 2 and not rejected and marker not in json.dumps(plan)
    writer_requests = []
    def document(run, cfg, messages, context):
        writer_requests.append(messages)
        return ("Ada checks the evidence before recommending a route and explains uncertainty to the person who asks. " * 25,
                "Write about the character's stated habits.", 0.0)
    monkeypatch.setattr(discuss, "call", document)
    monkeypatch.setattr(discuss, "parallel", lambda fn, rows: list(map(fn, rows)))
    documents, rejected = discuss.Discuss().run(plan, run)
    assert documents and not rejected
    for messages in writer_requests + [docs.author_messages(run, "Recast this source story.")]:
        assert marker not in json.dumps(messages) and "## Notes to myself" not in json.dumps(messages)
        assert ch["constitution_body"] in messages[1]["content"]
    exported, rejected = docs.DocExport().run([{**r, "judge": {"verdict": "KEEP"}} for r in documents], run)
    assert exported and not rejected and marker not in json.dumps(exported)



@pytest.mark.parametrize("has_casting", [False, True])
@pytest.mark.parametrize("complete_assessments", [False, True])
def test_document_judge_separates_formal_source_from_author_guidance(monkeypatch, tmp_path, has_casting, complete_assessments):
    from charcon.data import docs
    cfg = load_config("plain")
    cfg["character"] |= load_character("tests/fixtures/characters/teacher_section/character.yaml")
    cfg["character"]["constitution_text"] = "\n\n" + cfg["character"]["constitution_text"]
    prompts = []
    def response(cache, request, context):
        prompts.append(request["body"]["messages"])
        kinds = cfg["discuss_judge_defects"] if complete_assessments else cfg["discuss_judge_defects"][:-1]
        output = {"observations": dict.fromkeys(kinds, "checked"), "verdict": "KEEP", "defects": []}
        return {"response": {"choices": [{"message": {"content": json.dumps(output)}}], "usage": {"cost": 0.0}}}
    monkeypatch.setattr(docs, "send_cached_request", response)
    monkeypatch.setattr(docs, "parallel", lambda fn, rows: list(map(fn, rows)))
    candidate = {**row(), "genre": "review", "document": "candidate"}
    if has_casting:
        candidate |= {"casting": 0, "role": "first-person argument author",
                      "plan": {"identity_shown_by": "PLANNED_REASON_NOT_DOCUMENT_EVIDENCE"}}
    kept, rejected = docs.DocJudge(defects="discuss_judge_defects").run([candidate], Run("v", "b", cfg, tmp_path))
    if complete_assessments:
        assert kept and not rejected and len(prompts) == 1
    else:
        assert not kept and rejected[0]["filter"] == "judge_failed" and len(prompts) == 2
    formal, guidance = prompts[0][0]["content"].split("</constitution>")
    assert cfg["character"]["constitution_body"] in formal and "TEACHER_SECTION_MARKER" not in formal
    assert "AUTHOR GUIDANCE (not part of the formal constitution" in guidance and "TEACHER_SECTION_MARKER" in guidance
    packet = json.loads(prompts[0][1]["content"])
    assert packet["casting"] == ({"character": cfg["character"]["name"], "role": candidate["role"]} if has_casting else None)
    assert set(packet) == {"seed", "genre", "casting", "document"}
    assert "PLANNED_REASON_NOT_DOCUMENT_EVIDENCE" not in prompts[0][1]["content"]


def test_discussion_inputs_do_not_change_with_output_version(tmp_path):
    from charcon.data.discuss import DiscussPlan
    body = "\n\n".join(f"## Unit {i}\n" + " ".join([f"word{i}"] * 30) for i in range(8))
    cfg = {"character": {"constitution_body": body}, "discuss": {"discuss_debug": 8}, "discuss_genres": ["essay", "letter"]}
    plans = [DiscussPlan().run([], Run(v, "discuss_debug", cfg, tmp_path))[0] for v in ("version_a", "version_b")]
    assert plans[0] == plans[1]
    assert len({(r["unit"], r["genre"], r["draw"]) for r in plans[0]}) == 8


def test_discussion_product_and_repeated_draw_requests(monkeypatch, tmp_path):
    from charcon.data import discuss
    body = "\n\n".join(f"## Unit {i}\n" + " ".join([f"word{i}"] * 30) for i in range(8))
    cfg = {"character": {**ADA, "constitution_body": body}, "teacher": {},
           "discuss": {"discuss_debug": 10, "discuss_main": 155}, "discuss_genres": [f"genre{i}" for i in range(12)] + ["genre0"]}
    plans = [discuss.DiscussPlan().run([], Run("test", b, cfg, tmp_path))[0] for b in cfg["discuss"]]
    combined = plans[0] + plans[1]
    assert list(map(len, plans)) == [10, 155]
    assert len({(r["unit"], r["genre"], r["draw"]) for r in combined}) == 165
    assert len({(r["unit"], r["genre"]) for r in combined[:96]}) == 96
    assert {r["draw"] for r in combined[:96]} == {0}
    assert {r["draw"] for r in combined[96:]} == {1}
    prompts = []
    def write(run, teacher, messages, context):
        prompts.append(messages)
        return "A document. " * 160, "native writer notes", 0.0
    monkeypatch.setattr(discuss, "call", write)
    monkeypatch.setattr(discuss, "parallel", lambda fn, rows: list(map(fn, rows)))
    docs, rejected = discuss.Discuss().run([combined[0], combined[96]], Run("test", "discuss_main", cfg, tmp_path))
    assert len(docs) == 2 and not rejected
    assert prompts[0] != prompts[1]
    assert "Independent document draw" not in prompts[0][1]["content"]
    assert prompts[1][1]["content"].endswith("Independent document draw: 1.")


@pytest.mark.parametrize("workers_kind", ["threads", "processes"])
def test_cached_request_serializes_duplicate_sends(monkeypatch, tmp_path, workers_kind):
    import multiprocessing
    import threading
    import time
    import httpx
    from charcon.data import model_requests
    ctx = multiprocessing.get_context("fork")
    count, barrier, outputs = ctx.Value("i", 0), ctx.Barrier(6), ctx.Queue()
    def post(url, **kwargs):
        with count.get_lock():
            count.value += 1
        time.sleep(0.05)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "response", "reasoning": "notes"}}],
                                        "usage": {"cost": 0.01}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(model_requests, "api_headers", lambda: {})
    monkeypatch.setattr(model_requests, "RUN", {"version": "test", "batch": "batch", "log_dir": tmp_path / "calls"})
    request = model_requests.request_messages("test", [{"role": "user", "content": "same request"}], {})
    def send(index):
        barrier.wait(timeout=5)
        outputs.put(model_requests.send_cached_request(tmp_path, request, context={"step": "test", "seed_id": str(index)}))
    worker = threading.Thread if workers_kind == "threads" else ctx.Process
    workers = [worker(target=send, args=(i,)) for i in range(6)]
    for w in workers:
        w.start()
    try:
        results = [outputs.get(timeout=10) for _ in workers]
    finally:
        for w in workers:
            w.join(timeout=10)
    assert all(not w.is_alive() for w in workers)
    assert all(r == results[0] for r in results)
    assert count.value == 1
    assert len((tmp_path / "api_costs.jsonl").read_text().splitlines()) == 1
    calls = [json.loads(line) for line in (tmp_path / "calls/test.jsonl").read_text().splitlines()]
    assert len(calls) == 6 and {r["seed_id"] for r in calls} == set(map(str, range(6)))


def test_discussion_first_draw_replays_paid_cache_and_repeats_change_keys(monkeypatch, tmp_path):
    import httpx
    from charcon.data import discuss, docs, model_requests
    from charcon.data.generate import cache_dir, params
    cfg = {"character": {**ADA, "constitution_body": "Ada checks evidence."},
           "teacher": {"model": "test", "max_tokens": 1600, "effort": "low", "provider": "test"}}
    run = Run("v8", "discuss_debug", cfg, tmp_path)
    candidate = {"seed_id": "sample", "heading": "Evidence", "unit": "Ada checks evidence.", "genre": "essay", "draw": 0}
    task = fill(discuss.TASK, cfg["character"]).format(genre=candidate["genre"], heading=candidate["heading"], text=candidate["unit"])
    request = model_requests.request_messages("test", docs.author_messages(run, task), params(cfg["teacher"]))
    response = {"choices": [{"finish_reason": "stop", "message": {"content": "A document. " * 160, "reasoning": "Native notes."}}], "usage": {"cost": 0.01}}
    cache = cache_dir(run)
    saved = model_requests.save_response(cache, request, response, provenance={"kind": "test"})
    path = model_requests.cache_path(cache, request)
    original = path.read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError("a paid cache hit must not access credentials or network")
    monkeypatch.setattr(httpx, "post", forbidden)
    monkeypatch.setattr(model_requests, "api_headers", forbidden)
    monkeypatch.setattr(model_requests, "RUN", {})
    monkeypatch.setattr(discuss, "parallel", lambda fn, rows: list(map(fn, rows)))
    kept, rejected = discuss.Discuss().run([candidate], run)
    assert len(kept) == 1 and not rejected and path.read_bytes() == original
    requests = [request]
    def capture(cache, request, **kwargs):
        requests.append(request)
        return saved
    monkeypatch.setattr(docs, "send_cached_request", capture)
    kept, rejected = discuss.Discuss().run([{**candidate, "draw": i} for i in (1, 2)], run)
    assert len(kept) == 2 and not rejected
    assert len({model_requests.request_key(r) for r in requests}) == 3


def test_completed_legacy_discussion_stages_skip_without_changes(tmp_path):
    from charcon.data import discuss
    run = Run("musonius-7", "discuss_main", {}, tmp_path)
    steps = [discuss.DiscussPlan(), discuss.Discuss()]
    for step in steps:
        write_jsonl(step.folder(run) / "rows.jsonl", [{"seed_id": "legacy", "document": "preserved"}])
    paths = [step.folder(run) / "rows.jsonl" for step in steps]
    original = [p.read_bytes() for p in paths]
    assert Pipe(steps).run(run)[0]["document"] == "preserved"
    assert [p.read_bytes() for p in paths] == original


def test_full_configs_share_targets_and_keep_ordinary_quality_checks():
    configs = [load_config(name) for name in ("musonius-7", "zerochan-8")]
    for cfg in configs:
        assert cfg["export_counts"] == {"chat": 300, "ordinary": 60, "documents": 160}
        assert cfg["mix"]["debug"]["fromc"] + cfg["mix"]["main"]["fromc"] == 8
        assert sum(cfg["mix"]["main"][k] for k in ("lasr", "tiny_virtues", "competition")) == 600
        assert cfg["decides"]["skip_sources"] == ["wildchat"]
        assert cfg["decision_order"]["skip_sources"] == []
        assert cfg["factcheck"]["enabled"]
    assert configs[0]["mix"] == configs[1]["mix"]
    smoke = load_config("smoke-6")
    assert smoke["export_counts"] is None
    assert smoke["seedcheck"]["model"] == configs[0]["seedcheck"]["model"]


def test_fixed_export_counts_preserve_whole_rows_and_order_independence():
    from combine import chat_counts, fixed_count
    rows = [{"id": f"row{i}", "source": "wildchat" if i < 8 else "lasr", "segments": segments(row())} for i in range(30)]
    original = json.dumps(rows)
    selected = chat_counts(rows, 20, 4)
    assert len(selected) == 20 and sum(r["source"] == "wildchat" for r in selected) == 4
    assert selected == chat_counts(list(reversed(rows)), 20, 4)
    assert all(any(r is source for source in rows) for r in selected)
    assert json.dumps(rows) == original
    assert len(fixed_count(rows, 12, "documents")) == 12
    with pytest.raises(ValueError, match="ordinary requests: need 9 kept rows, have 8"):
        chat_counts(rows, 20, 9)
    with pytest.raises(ValueError, match="documents: need 31 kept rows, have 30"):
        fixed_count(rows, 31, "documents")



def test_full_stage_read_keeps_native_notes_and_export_segments(monkeypatch, tmp_path):
    import stage_read_report as report
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "FULL", False)
    monkeypatch.setattr(sys, "argv", ["stage_read_report.py", "--version", "v", "--batch", "debug", "--full"])
    native = "native evidence " * 500 + "LAST_NATIVE_REASON"
    generated = row(reasoning=native, answer="The final answer.")
    exported = {"id": "v_lasr_x", "seed_id": "lasr_x", "segments": segments(generated)}
    for step, rows in (("seeds", [row()]), ("generate", [generated]), ("export", [exported])):
        folder = stage_dir(tmp_path / "data", step, "v", "debug")
        write_jsonl(folder / "rows.jsonl", rows)
        rejected = [{"source": "wildchat", "source_id": "raw_1", "filter": "pii", "reason": "personal data"}] if step == "seeds" else []
        write_jsonl(folder / "rejected.jsonl", rejected)
    report.main()
    output = next((tmp_path / "slop/reviews").glob("*/debug.md")).read_text()
    assert native in output and "Label=True" in output and "The final answer.<|im_end|>" in output
    assert "REJECTED at 02_seeds: `wildchat:raw_1`" in output
    assert report.row_id({"id": "v2doc_story_r0_en"}) == "story_r0_en"


def test_source_quotas_do_not_hide_a_thin_source_behind_the_total():
    from collections import Counter
    from combine import chat_counts
    from charcon.data.sampling import chat_targets, source_targets
    weights = {"lasr": 1, "tiny_virtues": 1, "competition": 1}
    assert source_targets(7, weights) == source_targets(7, dict(reversed(list(weights.items()))))
    rows = [{"id": f"{s}{i}", "source": s} for s, n in {"wildchat": 8, "identity": 3, "fromc": 2, "lasr": 2,
            "tiny_virtues": 9, "competition": 9}.items() for i in range(n)]
    counts = {"chat": 20, "ordinary": 4, "identity": 2, "fromc_share": .25, "source_weights": weights}
    targets = chat_targets(rows, counts)
    assert targets == {"wildchat": 4, "identity": 2, "fromc": 2, "lasr": 4, "tiny_virtues": 4, "competition": 4}
    assert len(chat_counts(rows, 20, 4, 2, .25)) == 20
    with pytest.raises(ValueError, match="lasr decisions: need 4 kept rows, have 2"):
        chat_counts(rows, 20, 4, 2, .25, source_weights=weights)
    rows += [{"id": f"lasr{i}", "source": "lasr"} for i in (2, 3)]
    selected = chat_counts(rows, 20, 4, 2, .25, source_weights=weights)
    assert Counter(r["source"] for r in selected) == targets
    assert selected == chat_counts(list(reversed(rows)), 20, 4, 2, .25, source_weights=weights)
    assert all(any(r is original for original in rows) for r in selected)


def test_fresh_seed_estimates_use_first_drafts_not_redraw_yield():
    from charcon.data.sampling import fresh_counts
    rates = {"lasr": {"first_drafts": 98, "first_kept": 46, "kept": 64}}
    rows = [{"source": "lasr"}] * 64
    assert fresh_counts({"lasr": 74}, rows, rates, {"lasr": .469}) == {"lasr": 22}
    assert fresh_counts({"lasr": 64}, rows, rates, {"lasr": .469}) == {}
    assert fresh_counts({"lasr": 2}, [], {}, {"lasr": .5}) == {"lasr": 4}


def test_keep_rates_count_redraw_attempts_and_export_losses(tmp_path):
    from charcon.data.sampling import keep_rates
    gen = [{"source": "lasr", "seed_id": str(i)} for i in range(4)]
    kept = [{**gen[0], "gen_attempt": 0}, {**gen[1], "gen_attempt": 2, "redraw": {"attempt": 2}}]
    write_jsonl(stage_dir(tmp_path, "generate", "v", "main") / "rows.jsonl", gen)
    write_jsonl(stage_dir(tmp_path, "generate", "v", "main") / "rejected.jsonl", [])
    write_jsonl(stage_dir(tmp_path, "redraw", "v", "main") / "rows.jsonl", kept + [{**gen[2], "gen_attempt": 0}])
    write_jsonl(stage_dir(tmp_path, "redraw", "v", "main") / "rejected.jsonl", [{**gen[3], "earlier_rejections": ["0", "1", "2", "3"]}])
    rates = keep_rates(tmp_path, "v", ["main"], kept)["lasr"]
    assert rates == {"first_drafts": 4, "first_kept": 1, "drafts": 9, "kept": 2,
                     "first_draft_keep_rate": .25, "seed_keep_rate": .5, "all_draft_keep_rate": 2 / 9}


def test_shared_seed_pool_is_drawn_once_without_a_constitution(monkeypatch, tmp_path):
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"id": str(i), "text": (word + " ") * 12, "work": "family"}
                        for i, word in enumerate(("apricot", "bicycle", "canopy", "dahlia", "elephant", "fable"))])
    cfg = {"mix": {"main": {"a": 2}}, "pools": {"a": {"reader": "passages", "path": str(source)}}, "heldout": [],
           "redraw": {}, "seed_blacklist": None, "seed_hints": True, "shared_seed_pool": "neutral-1"}
    calls, original = [], seeds.candidates
    def capture(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(seeds, "candidates", capture)
    a = seeds.Seeds()([], Run("constitution-a", "main", cfg, tmp_path))
    b = seeds.Seeds()([], Run("constitution-b", "main", cfg, tmp_path))
    assert [r["seed_id"] for r in a] == [r["seed_id"] for r in b] and len(calls) == 1
    cfg["mix"]["fresh_01"] = {"a": 2}
    fresh = seeds.Seeds()([], Run("constitution-a", "fresh_01", cfg, tmp_path))
    assert not {r["seed_id"] for r in fresh} & {r["seed_id"] for r in a} and len(calls) == 1
    pool = json.loads((stage_dir(tmp_path, "seed_pool", "neutral-1", "a") / "rows.jsonl").read_text().splitlines()[0])
    assert set(pool) == {"source_id", "family", "payload"}
    cfg["pools"]["a"]["words"] = [1, 100]
    with pytest.raises(ValueError, match="changed pool inputs"):
        seeds.Seeds().run([], Run("constitution-c", "main", cfg, tmp_path))


def test_fresh_seed_plan_resumes_and_does_not_change_judges(tmp_path):
    import build_simple
    cfg = load_config("goodness-6")
    original = json.dumps(cfg, sort_keys=True)
    planned, plan, path = build_simple.prepare(cfg, tmp_path)
    assert planned["mix"]["main"]["lasr"] > cfg["mix"]["main"]["lasr"]
    assert planned["mix"]["main"]["fromc"] == cfg["mix"]["main"]["fromc"]
    assert planned["simple"]["objective"] == load_config("goodness-5")["simple"]["objective"]
    assert planned["simple"]["redraws"] == 1 and json.dumps(cfg, sort_keys=True) == original
    assert planned["simple"]["second_opinion"] == load_config("goodness-5")["simple"]["second_opinion"]
    assert build_simple.prepare(cfg, tmp_path)[1] == plan and path.exists()
    cfg["export_counts"]["chat"] += 1
    with pytest.raises(ValueError, match="changed sampling inputs"):
        build_simple.prepare(cfg, tmp_path)
    cfg["export_counts"]["chat"] -= 1
    cfg["simple"]["redraws"] = 4
    with pytest.raises(AssertionError, match="at most three redraws"):
        build_simple.prepare(cfg, tmp_path)


def test_explicit_quotas_allow_zero_finite_constitution_units(monkeypatch, tmp_path):
    import combine
    cfg = {"source_floor": {"min_share": .5, "accepted_thin": []}, "export_counts": {"source_weights": {"lasr": 1}}}
    monkeypatch.setattr(combine, "ROOT", tmp_path)
    monkeypatch.setattr(combine, "load_config", lambda _: cfg)
    write_jsonl(stage_dir(tmp_path / "data", "generate", "v", "main") / "rows.jsonl", [{"source": "lasr"}, {"source": "fromc"}])
    combine.source_floor([{"source": "lasr"}], "v", ["main"])
    cfg["export_counts"] = None
    with pytest.raises(SystemExit, match="fromc 0/1"):
        combine.source_floor([{"source": "lasr"}], "v", ["main"])


def test_refill_runs_fresh_native_seeds_and_resumes_without_redrawing_them(monkeypatch, tmp_path):
    import build_simple
    import combine
    data = tmp_path / "data"
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"id": str(i), "text": (word + " ") * 12, "work": "family"}
                        for i, word in enumerate(("apricot", "bicycle", "canopy", "dahlia", "elephant", "fable"))])
    cfg = {"version": "v", "mix": {"main": {"lasr": 2}}, "pools": {"lasr": {"reader": "passages", "path": str(source)}},
           "heldout": [], "redraw": {}, "seed_blacklist": None, "seed_hints": True, "shared_seed_pool": "neutral-1", "batch_styles": {},
           "character": {"constitution_path": "test"}, "export_counts": {"chat": 3, "ordinary": 0, "identity": 0, "fromc_share": .25,
           "source_weights": {"lasr": 1}}, "fresh_seeds": {"initial_batch": "main", "first_draft_keep": {"lasr": .5}, "max_rounds": 2, "max_new_seeds": 4}}
    written = []
    def build_batch(config, batch, data, upto=None):
        out = stage_dir(data, "export", "v", batch) / "rows.jsonl"
        if out.exists():
            return
        selected = seeds.Seeds()([], Run("v", batch, config, data))
        generated = [{**r, "gen_attempt": 0, "id": r["seed_id"], "segments": segments(row(answer=r["situation"]))} for r in selected]
        written.append(batch)
        write_jsonl(stage_dir(data, "generate", "v", batch) / "rows.jsonl", generated)
        write_jsonl(stage_dir(data, "generate", "v", batch) / "rejected.jsonl", [])
        write_jsonl(out, generated[:1] if batch == "main" else generated[:2])
    monkeypatch.setattr(build_simple.build, "build", build_batch)
    monkeypatch.setattr(combine, "ROOT", tmp_path)
    monkeypatch.setattr(combine, "load_config", lambda _: cfg)
    build_batch(cfg, "main", data)
    path = data / "plan.json"
    plan = {"mix": cfg["mix"], "rounds": []}
    batches = build_simple.refill(cfg, plan, path, ["main"], data)
    assert batches == ["main", "fresh_01"] and plan["mix"]["fresh_01"] == {"lasr": 4}
    assert written == ["main", "fresh_01"]
    assert build_simple.refill(cfg, plan, path, ["main"], data) == batches and written == ["main", "fresh_01"]
    initial = seeds.read_jsonl(stage_dir(data, "seeds", "v", "main") / "rows.jsonl")
    fresh = seeds.read_jsonl(stage_dir(data, "seeds", "v", "fresh_01") / "rows.jsonl")
    assert not {r["seed_id"] for r in initial} & {r["seed_id"] for r in fresh}
    cfg["export_counts"]["chat"] = 4
    with pytest.raises(ValueError, match="fresh-seed budget reached"):
        build_simple.refill(cfg, plan, path, ["main"], data)
    assert written == ["main", "fresh_01"]


def test_short_fresh_pool_is_used_before_exhaustion_stops_the_build(tmp_path):
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"id": str(i), "text": word * 12, "work": "family"} for i, word in enumerate(("apricot ", "bicycle "))])
    cfg = {"mix": {"main": {"a": 4}}, "pools": {"a": {"reader": "passages", "path": str(source)}}, "heldout": [],
           "redraw": {}, "seed_blacklist": None, "seed_hints": True, "shared_seed_pool": "neutral-1", "fresh_seeds": {"max_rounds": 2}}
    initial = seeds.Seeds()([], Run("v", "main", cfg, tmp_path))
    assert len(initial) == 2
    cfg["mix"]["fresh_01"] = {"a": 1}
    with pytest.raises(ValueError, match="exhausted the shared pool"):
        seeds.Seeds()([], Run("v", "fresh_01", cfg, tmp_path))
    del cfg["fresh_seeds"]
    with pytest.raises(ValueError, match="only 2 seeds passed, need 4"):
        seeds.Seeds().run([], Run("other", "main", cfg, tmp_path))


def test_explicit_reviewed_seed_drops_survive_new_version_ids(monkeypatch, tmp_path):
    import combine
    import yaml
    monkeypatch.setattr(combine, "ROOT", tmp_path)
    monkeypatch.setattr(combine, "load_config", lambda _: {"reviewed_seed_drops_from": ["earlier"]})
    path = tmp_path / "configs/data/earlier/reviewed_drops.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({"earlier_lasr_bad": "verified defect", "earlier_lasr_not_drawn": "another defect"}))
    rows = [{"id": "new_lasr_bad", "seed_id": "lasr_bad", "built_version": "new"},
            {"id": "new_lasr_good", "seed_id": "lasr_good", "built_version": "new"}]
    assert combine.reviewed(rows, "new", "chat") == rows[1:]
    path.write_text(yaml.safe_dump({"wrong_prefix_lasr_bad": "verified defect"}))
    with pytest.raises(AssertionError, match="reviewed ids must start with earlier_"):
        combine.reviewed(rows, "new", "chat")


def test_keep_rates_accept_cross_version_batches(tmp_path):
    from charcon.data.sampling import keep_rates
    base = {"source": "identity", "seed_id": "identity_x", "gen_attempt": 0}
    write_jsonl(stage_dir(tmp_path, "generate", "earlier", "identity_main") / "rows.jsonl", [base])
    write_jsonl(stage_dir(tmp_path, "generate", "earlier", "identity_main") / "rejected.jsonl", [])
    assert keep_rates(tmp_path, "new", ["earlier/identity_main"], [base])["identity"]["seed_keep_rate"] == 1


def test_fresh_identity_keeps_its_declared_profile_but_not_a_different_constitution(monkeypatch, tmp_path):
    import build_simple
    cfg = load_config("goodness-6")
    cfg["mix"]["fresh_01"] = {"identity": 1}
    calls = []
    monkeypatch.setattr(build_simple.build, "build", lambda config, batch, **kwargs: calls.append(config))
    build_simple.build_batch(cfg, "fresh_01", tmp_path)
    assert calls[0]["character"]["about"] == load_config("goodness-5i")["character"]["about"]
    assert calls[0]["simple"]["redraws"] == 1 and calls[0]["mix"] is cfg["mix"]
    assert cfg["fresh_seeds"]["import_chat"] == ["goodness-5i/identity_main"]
    assert cfg["export_counts"]["identity"] == 23 and "identity_plain" not in cfg["mix"]
    cfg["fresh_seeds"]["source_characters"]["identity"] = "tests/fixtures/characters/ada/character.yaml"
    with pytest.raises(ValueError, match="source character override changes the constitution"):
        build_simple.build_batch(cfg, "fresh_01", tmp_path)
    assert len(calls) == 1


def test_mandatory_half_named_rows_cannot_silently_change_source_quotas():
    from combine import chat_counts
    rows = [{"id": f"lasr{i}", "source": "lasr", "batch": "half", "segments": [{"text": "Ada" if i < 2 else "plain"}]} for i in range(4)]
    with pytest.raises(ValueError, match="4 mandatory half-named rows exceed its 2-row source quota"):
        chat_counts(rows, 4, 0, name="Ada", half_batches=["half"], source_weights={"lasr": 1, "competition": 1})


def _tidy_run(tmp_path):
    cfg = load_config("musonius2-9")
    return Run("v", "b", cfg, tmp_path)


def test_tidy_runs_in_the_standard_simple_build_after_redraw():
    import inspect
    import build
    src = inspect.getsource(build.build)
    r = src.index('"redraw": Redraw()')
    assert r < src.index('"tidy": Tidy()', r) < src.index('"mention": Mention()', r)  # standard simple path: redraw -> tidy -> mention
    cfg = load_config("musonius2-9")
    assert cfg["simple"]["tidier"] and cfg["simple"]["tidy_checker"] and cfg["simple"]["redraws"]
    assert STAGES["redraw"] < STAGES["tidy"] < STAGES["mention"] < STAGES["export"]
    assert not any("Stoic" in f or "sign-off" in f for f in cfg["identity_mentions"]["forms"])


def test_tidy_deletes_repeats_sees_the_system_prompt_and_keeps_rows_the_check_fails(monkeypatch, tmp_path):
    from charcon.data import teach
    notes = "Plan A.\n\nDesired oververbosity 5. Draft one.\n\nDraft one.\n\nThe constitution says be honest."
    seen = []

    def fake(run, cfg, system, packet, context, valid=lambda v: None, first_attempt=0):
        seen.append((context["step"], packet))
        if context["step"] == "tidy":
            v = {"delete": [2], "edits": [{"old": "Desired oververbosity 5. ", "new": ""}, {"old": "The constitution says", "new": "My constitution says"}],
                 "reason": "r"}
            valid(v)
            return v, {"cost": 0.0}
        return {"pass": packet["reply"] != "fail", "lost": "", "reason": "r"}, {"cost": 0.0}
    monkeypatch.setattr(teach, "call_json", fake)
    ok = row(system="You work the help desk.", reasoning=notes)
    bad = {**row(system="You work the help desk.", reasoning=notes, answer="fail"), "seed_id": "lasr_y"}
    out, rejected = teach.Tidy().run([ok, bad], _tidy_run(tmp_path))
    assert not rejected
    by = {r["seed_id"]: r for r in out}
    assert by["lasr_x"]["reasoning"] == "Plan A.\n\nDraft one.\n\nMy constitution says be honest."
    assert by["lasr_x"]["original_untidied_reasoning"] == notes and by["lasr_x"]["tidy"]["changed"]
    assert by["lasr_y"]["reasoning"] == notes and not by["lasr_y"]["tidy"]["changed"]  # failed twice: kept as reviewed
    assert sum(step == "tidy" for step, _ in seen if _.get("reply") == "fail") == 2  # one retry with the checker's objection
    tidy_packets = [p for step, p in seen if step == "tidy"]
    assert all(p["conversation"][0] == {"role": "system", "content": "You work the help desk."} for p in tidy_packets)


@pytest.mark.parametrize("provider,marked", [("Anthropic", True), ("Google AI Studio", True), ("OpenAI", False)])
def test_call_json_marks_the_system_prompt_for_providers_that_need_it(monkeypatch, tmp_path, provider, marked):
    from charcon.data import teach
    sent = []
    monkeypatch.setattr(teach, "send_cached_request", lambda cache, req, **kw: sent.append(req) or {
        "request": req, "response": {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1}}})
    monkeypatch.setattr(teach, "message_parts", lambda rec: ("{}", "", 0.0))
    teach.call_json(Run("v", "b", load_config("plain"), tmp_path), {"model": "m", "provider": provider, "effort": "low", "max_tokens": 10}, "SYS", {}, {"step": "t", "seed_id": "s"})
    content = sent[0]["body"]["messages"][0]["content"]
    assert (content == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]) is marked  # Gemini: 0% cached unmarked, ~100% marked (2026-11-24)


def test_generate_params_and_student_base_override():
    from charcon.data import generate, teach
    p_str = generate.params({"model": "m", "provider": "DeepSeek", "effort": "low", "max_tokens": 100})
    assert p_str["provider"] == {"only": ["DeepSeek"], "allow_fallbacks": False, "require_parameters": True}
    p_dict = generate.params({"model": "m", "provider": {"only": ["DeepInfra", "Modal"], "quantizations": ["fp4", "nvfp4"]}, "effort": "high", "max_tokens": 100})
    assert p_dict["provider"] == {"allow_fallbacks": False, "require_parameters": True, "only": ["DeepInfra", "Modal"], "quantizations": ["fp4", "nvfp4"]}
    assert teach._student_base(teach.REVIEW, {}) == teach.REVIEW
    assert teach._student_base(teach.CHECK, {}) == teach.CHECK
    sb = {"student_base": {"model": "Inkling 2", "maker": "Thinking Machines Lab"}}
    rev, chk = teach._student_base(teach.REVIEW, sb), teach._student_base(teach.CHECK, sb)
    assert "Inkling 2, made by Thinking Machines Lab" in rev and "Qwen" not in rev
    assert "Inkling 2 (Thinking Machines Lab)" in chk and "Qwen" not in chk
