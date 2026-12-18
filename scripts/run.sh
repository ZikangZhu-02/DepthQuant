#!/usr/bin/env bash
# Run from the repository root. Relative paths are relative to that directory.
set -euo pipefail

usage() {
  printf '%s\n' \
    'bash scripts/run.sh test | tasks' \
    'bash scripts/run.sh prepare MODEL' \
    'bash scripts/run.sh {quantize|score|allocate|reconstruct|ppl|zs|eval} MODEL BITS [GPU_IDS]' \
    'BITS: 2, 2.5 or 3. GPU_IDS: e.g. 0 or 0,1. Use cpu for tiny tests, or omit to keep GPU visibility.' \
    'MODEL: local snapshot or Hugging Face model ID. Set DQ_ROOT to change the output root.'
}
fail() { printf 'DepthQuant: %s\n' "$*" >&2; exit 2; }
action=${1:-help}
root=${DQ_ROOT:-.}
tasks="$root/data/zero_shot"
case "$action" in
  help|-h|--help) usage; exit 0 ;;
  test)
    [[ $# == 1 ]] || fail 'test takes no arguments'
    export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    exec python -m unittest discover -s tests -v ;;
  tasks)
    [[ $# == 1 ]] || fail 'tasks takes no arguments'
    exec python -m depthquant.prepare_zs_data --output "$tasks" ;;
  prepare) [[ $# == 2 ]] || fail 'prepare needs a model path or ID' ;;
  quantize|score|allocate|reconstruct|ppl|zs|eval)
    [[ $# == 3 || $# == 4 ]] || fail 'expected MODEL BITS [GPU_IDS]' ;;
  *) usage >&2; exit 2 ;;
esac

model=${2%/}
name=${model##*/}
[[ -n "$name" && "$name" != . && "$name" != .. ]] || fail 'use a named model directory or ID'
data="$root/data/$name"
if [[ "$action" == prepare ]]; then
  exec python -m depthquant.prepare_data --model "$model" --output "$data"
fi

bits=$3
case "$bits" in 2|2.5|3) ;; *) fail 'BITS must be 2, 2.5 or 3' ;; esac
device=cuda:0
multi=()
if [[ ${4:-} == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
  device=cpu
elif [[ $# == 4 ]]; then
  [[ "$4" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail 'expected a GPU index or comma-separated indices'
  export CUDA_VISIBLE_DEVICES="$4"
  if [[ "$4" == *,* ]]; then multi=(--multi-gpu); fi
fi

run="$root/runs/${name}_avg$bits"
case "$action" in
  quantize|score|allocate|reconstruct)
    [[ -f "$data/tokens.pt" ]] || fail "run prepare first: missing $data/tokens.pt"
    stage=$action
    if [[ "$action" == quantize ]]; then stage=all; fi
    if [[ "$action" == reconstruct ]]; then stage=quantize; fi
    exec python -m depthquant.run --model "$model" --tokens "$data/tokens.pt" \
      --average-bit "$bits" --stage "$stage" --device "$device" --dtype bfloat16 --output "$run" "${multi[@]}" ;;
esac

[[ -f "$run/completion.json" ]] || fail "quantization not complete: $run"
if [[ "$action" != ppl ]]; then
  [[ -d "$tasks" ]] || fail "run tasks first: missing $tasks"
fi
if [[ "$action" != zs ]]; then
  python -m depthquant.evaluate_ppl --model "$run/checkpoint" --device "$device" --dtype bfloat16 \
    --wiki "$data/wiki.pt" --c4 "$data/c4.pt" --output "$run/ppl.json"
fi
if [[ "$action" != ppl ]]; then
  python -m depthquant.evaluate_zs --model "$run/checkpoint" --device "$device" --dtype bfloat16 \
    --task-data "$tasks" --output "$run/zs.json" "${multi[@]}"
fi
