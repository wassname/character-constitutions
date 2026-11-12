"""Keep subprocess invocations together without overwriting earlier diagnostics. -- PI/OpenAI"""
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
import shlex
from typing import TextIO


@contextmanager
def append_command_log(path: Path, argv: Sequence[object]) -> Iterator[TextIO]:
    with path.open("a") as stream:
        stream.write(f"\n## {shlex.join(map(str, argv))}\n")
        stream.flush()
        yield stream
