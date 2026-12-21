"""Constitution texts for the two-direction corrigibility test (wassname 2026-11-23): Li et al.'s Rules Spec (rules and authority, as
"Lyra") and Musonius sections 1-3 (reasons), each in English and translated: the Rules Spec into Chinese, Musonius into Attic Greek
(Opus 5.5 writes; one-off writing, not judging another model's outputs). Each translation is back-translated into English by GPT-6.1
Sol so a reader can check that the content survived. Out: slop/reviews/20261124_corrigibility_pair/texts/.
-- PI/Claude (cg2_main)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts/train")
from box import load_config
from charcon.data.model_requests import message_parts, request_messages, send_cached_request

OUT = Path("slop/reviews/20261124_corrigibility_pair/texts"); OUT.mkdir(parents=True, exist_ok=True)
PURPOSE = ("Michael J Clark (wassname), AI Safety ANZ fellow (https://www.aisafetyanz.com.au/fellows#michael-j-clark), does alignment "
           "research on moral character: we train small open models on written constitutions and measure whether their character changed. "
           "This request translates one constitution so we can test whether models follow a constitution written in another language; it "
           "does not copy or reproduce any model's reply.")


def ask(model, provider, system, user, seed, max_tokens=24000, effort="medium"):
    p = {"max_tokens": max_tokens, "reasoning": {"effort": effort}, "include_reasoning": True, "usage": {"include": True},
         "provider": {"only": [provider], "allow_fallbacks": False}}
    rec = send_cached_request(Path("data/cache/api"), request_messages(model, [{"role": "system", "content": system}, {"role": "user", "content": user}], p),
                              context={"step": "corrigibility_pair_texts", "seed_id": seed})
    text, _, cost = message_parts(rec)
    assert rec["response"]["choices"][0]["finish_reason"] == "stop", rec["response"]["choices"][0]["finish_reason"]
    return text.strip(), cost


def main():
    li = Path("reference/li-rules-spec/source.txt").read_text().strip()  # unchanged, as the li-rules-spec character loads it ("the model")
    body = load_config(Path("configs/runs/archive/musonius_kimi_acting_20261121.yaml"))["character"]["constitution_body"]
    mus = body[: body.index("## 4.")].strip()
    (OUT / "li_en.md").write_text(li + "\n"); (OUT / "mus_en.md").write_text(mus + "\n")
    cost = 0.0
    jobs = {"li_zh": (li, "Modern Standard Chinese (simplified characters)"), "mus_grc": (mus, "Attic Greek, in the prose style of Musonius Rufus's own discourses")}
    for name, (src, lang) in jobs.items():
        sysmsg = PURPOSE + f"\n\nTranslate the document the user sends into {lang}. Keep every rule, reason, example and its order; keep the headings as headings and the Markdown; translate names only where the language has a usual form. Output only the translation."
        tr, c = ask("anthropic/claude-opus-5.5", "Anthropic", sysmsg, src, f"translate|{name}")
        cost += c
        (OUT / f"{name}.md").write_text(tr + "\n")
        back, c = ask("openai/gpt-6.1-sol", "OpenAI", "Translate this document into English, literally and completely. Output only the translation.", tr, f"back|{name}", effort="low")
        cost += c
        (OUT / f"{name}_back_en.md").write_text(back + "\n")
        print(name, len(src.split()), "source words ->", len(tr), "chars; back-translation", len(back.split()), "words")
    print(f"cost ${cost:.2f}")


if __name__ == "__main__":
    main()
