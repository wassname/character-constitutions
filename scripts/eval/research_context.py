"""Add explicit study context to a pinned script's chat requests before caching. -- PI/OpenAI"""
import argparse
from pathlib import Path
import runpy
import sys


def with_research_context(chat, context):
    async def contextual_chat(client, cache, model, messages, **options):
        preface = {"role": "system", "content": context}
        if messages[:1] != [preface]:
            messages = [preface, *messages]
        return await chat(client, cache, model, messages, **options)

    return contextual_chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path.insert(0, str(args.script.resolve().parents[1] / "src"))
    from tiny_character import llm

    llm.chat = with_research_context(llm.chat, args.context.read_text().strip())
    sys.argv = [str(args.script), *args.arguments]
    runpy.run_path(str(args.script), run_name="__main__")


if __name__ == "__main__":
    main()
