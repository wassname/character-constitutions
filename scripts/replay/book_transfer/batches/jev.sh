#!/usr/bin/env bash
# One reviewer for both complete panels; no substitution into Drex tables. — PI/OpenAI
set -euo pipefail
s=$1
part=$2
what=$3
root=.local/book_transfer
d=$root/jev/$s/$part
c=$root/v3/$s
run=(uv run --no-sync --env-file .env python -u)
case $what in
  fit) "${run[@]}" scripts/eval/book_review/fit.py "$c/character.yaml" "$c/fit_checked.json" "$d/fit_inputs.jsonl" "$d/fit" --model typesafe/jev-1.14 "${@:4}";;
  diversity) "${run[@]}" scripts/eval/book_review/analysis/diversity.py "$d/pairs.jsonl" "$d/diversity" --guide "$root/v2/$s/diversity.json" --model typesafe/jev-1.14;;
  *) exit 2;;
esac
