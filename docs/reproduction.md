# Reproducing DepthQuant

[Quick start](../README.md#quick-start) · [Offline inputs](#offline-inputs) · [Direct CLI](#direct-cli) · [Code and artifacts](#code-and-artifacts)

## Run individual stages

After [preparing the data](../README.md#quantize-and-evaluate-qwen25-7b), run these stages in place of `quantize` and `eval`:

```bash
MODEL=Qwen/Qwen2.5-7B
BITS=3
GPU=0

bash scripts/run.sh score       "$MODEL" "$BITS" "$GPU"
bash scripts/run.sh allocate    "$MODEL" "$BITS" "$GPU"
bash scripts/run.sh reconstruct "$MODEL" "$BITS" "$GPU"

bash scripts/run.sh ppl "$MODEL" "$BITS" "$GPU"
bash scripts/run.sh zs  "$MODEL" "$BITS" "$GPU"
```

For an offline CPU check with tiny models, run `bash scripts/run.sh test`.

## Resources and continuation

- **Storage:** Set `export DQ_ROOT=/path/to/workspace` before preparation to move `data/` and `runs/` to another disk. Use separate workspaces for snapshots with the same name.
- **GPUs:** Allocation holds the full model and working buffers in GPU memory. Set `GPU=0,1` for multi-GPU allocation and zero-shot evaluation. Scoring, reconstruction and perplexity use the first GPU.
- **Resume:** Rerun `quantize` to reuse saved scores and allocation progress. Reconstruction restarts from the original weights. If only `zs.json` is missing, run `zs` alone.

## Offline inputs

On a connected machine, run `depthquant-task-data --output data/zero_shot` and copy `data/zero_shot/` to the offline workspace. Use a local model snapshot with its tokenizer.

For raw WikiText-2, join training rows with spaces and test rows with two newlines, preserving empty rows. Use the first English C4 validation shard.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
MODEL=/path/to/Qwen2.5-7B
DATA=data/Qwen2.5-7B
RUN=runs/Qwen2.5-7B_avg3

depthquant-data --model "$MODEL" --output "$DATA" \
  --wiki-train /path/to/wiki-train.txt --wiki-test /path/to/wiki-test.txt \
  --c4-file /path/to/c4-validation.00000-of-00008.json.gz
```

For WikiText-2 only, add `--skip-c4` above and omit `--c4 "$DATA/c4.pt"` below.

## Direct CLI

```bash
export CUDA_VISIBLE_DEVICES=0
depthquant-run --model "$MODEL" --tokens "$DATA/tokens.pt" \
  --average-bit 3 --dtype bfloat16 --output "$RUN"

depthquant-ppl --model "$RUN/checkpoint" --dtype bfloat16 \
  --wiki "$DATA/wiki.pt" --c4 "$DATA/c4.pt" --output "$RUN/ppl.json"

depthquant-zs --model "$RUN/checkpoint" --dtype bfloat16 \
  --task-data data/zero_shot --output "$RUN/zs.json"
```

The CLI uses explicit paths instead of `DQ_ROOT`. For multiple GPUs, set `CUDA_VISIBLE_DEVICES=0,1` and add `--multi-gpu` to `depthquant-run` and `depthquant-zs`.

## Code and artifacts

| Stage | Implementation | Output |
|---|---|---|
| Prepare | [Data](../depthquant/prepare_data.py) | `tokens.pt`, `wiki.pt`, `c4.pt` |
| Score | [Short-Depth Response Scoring](../depthquant/scoring.py) | `scores.json`, `paths.json`, `anchor.json` |
| Allocate | [Output KL](../depthquant/pipeline.py), [dynamic programming](../depthquant/layer_kl_cross_layer.py) | `solution.json`, `map.json` |
| Reconstruct | [GPTQ](../depthquant/reconstruction.py), [per-row refinement](../depthquant/refinement.py) | `checkpoint/`, `quantization_state.pt` |
| Evaluate | [Perplexity](../depthquant/evaluate_ppl.py), [zero-shot accuracy](../depthquant/evaluate_zs.py) | `ppl.json`, `zs.json` |

Defaults: group size 128, eight probes, depth 2. Average precision counts weight bits only; the evaluation checkpoint stores dequantized weights in BF16 by default.

## Evaluation

- **Perplexity:** WikiText-2 test and 256 C4 validation blocks of 2,048 tokens.
- **Zero-shot accuracy:** The mean over ARC-Challenge, ARC-Easy, HellaSwag, PIQA, WinoGrande and BoolQ, using `acc_norm` where available and `acc` otherwise.

## Paper results

At 2 bits on Qwen3-8B and Qwen2.5-7B, DepthQuant had lower WikiText-2 perplexity, while uniform SignRoundV2 W2A16 had lower C4 perplexity and higher six-task accuracy. Offline quantization of Llama-2-70B took about 171 hours at 2 bits.
