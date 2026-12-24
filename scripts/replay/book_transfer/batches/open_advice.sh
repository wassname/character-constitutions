#!/usr/bin/env bash
# Match prompts and score all originals, then check the retained traces separately. — PI/OpenAI
set -euo pipefail
s=$1
batch=$2
stage=$3
case $s in
  epicurus) roles=(office limits wealth);;
  hanfei) roles=(office masks handles);;
  *) exit 2;;
esac
if [[ $batch == conversation ]]; then
    case $s in
        epicurus) roles=(office wealth);;
        hanfei) roles=(office handles);;
    esac
fi
run=(uv run --no-sync --env-file .env python -u)
root=.local/book_transfer
c=$root/v3/$s
d=$root/$batch/$s
if [[ $stage == requests || $stage == generate || $stage == check ]]; then
    [[ $batch == matched_advice || $batch == conversation ]]
    "${run[@]}" scripts/replay/book_transfer/batches/transfer_batch.py "$stage" "$batch" "$s" --suffix ''
elif [[ $stage == fit ]]; then
    "${run[@]}" scripts/replay/book_transfer/batches/compare_requests.py "$batch" "$s" "${roles[@]}"
    jq -c '{id,question,first:.plain,second:.teacher}' "$d/plain_comparison.jsonl" > "$d/fit_inputs.jsonl"
    "${run[@]}" scripts/eval/book_review/fit.py "$c/character.yaml" "$c/fit_checked.json" "$d/fit_inputs.jsonl" "$d/fit" --model typesafe/jev-1.14 --form
elif [[ $stage == notes ]]; then
    for x in 04_generate 12_check; do
        jq -c --arg x "$x" '{id:($x+":"+.seed_id),question:.messages[0].content,notes:.reasoning,answer}' "$root/chat/$x/$batch/$s/rows.jsonl"
    done > "$d/traces.jsonl"
    "${run[@]}" scripts/eval/book_review/teaching.py "$c/character.yaml" "$d/traces.jsonl" "$d/trace"
else exit 2; fi
