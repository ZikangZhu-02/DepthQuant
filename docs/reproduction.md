# Reproducing DepthQuant

The [quick start](../README.md#quick-start) runs the paper defaults. Use the entry points below to work from local data, adjust a stage or inspect intermediate allocations. All paths are relative to your working directory unless specified otherwise.

## Offline inputs

For an air-gapped machine, first obtain a complete Hugging Face model snapshot (including tokenizer files) and the datasets under their respective terms. On a connected machine, `depthquant-task-data --output data/zero_shot` exports the six task datasets once. Copy the entire directory to the offline machine. If an upstream dataset alias is unavailable, provide the same splits as Hugging Face `DatasetDict.save_to_disk` directories named `arc_challenge`, `arc_easy`, `hellaswag`, `piqa`, `winogrande` and `boolq` under `data/zero_shot/`. See the [task definitions](../depthquant/evaluation/tasks) for the expected fields.

Use raw WikiText-2 (`wikitext-2-raw-v1`) with the training rows joined by a single space and test rows joined by two newlines, preserving empty rows. Use the first English C4 validation shard. Replace the paths below with your own.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
MODEL=/path/to/Qwen2.5-7B
DATA=data/Qwen2.5-7B
RUN=runs/Qwen2.5-7B_avg3

depthquant-data --model "$MODEL" --output "$DATA" \
  --wiki-train /path/to/wiki-train.txt --wiki-test /path/to/wiki-test.txt \
  --c4-file /path/to/c4-validation.00000-of-00008.json.gz
```

To run WikiText-2 alone, pass `--skip-c4` to `depthquant-data` and omit `--c4` from `depthquant-ppl`. Use the direct commands below for this variant; the Bash wrapper expects both corpora.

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

Each command accepts `--help`. Supply a fresh output directory when changing model revisions, sampling settings or bit candidates. The wrapper derives paths from the model's final directory name. Use a different `DQ_ROOT` for snapshots with the same name. If a scheduler already sets `CUDA_VISIBLE_DEVICES`, omit the wrapper's GPU argument for single-device use, or use the direct CLI with `--multi-gpu` instead of overriding the scheduler's selection.

## Algorithm and default protocol

1. **Sensitivity**: finite propagation depth `d=2`, eight Rademacher VJP probes, seed 0, group size 128, and asymmetric min-max RTN candidate perturbations. VJP inner products multiply and reduce in FP32, with FP64 energy accumulation. Non-finite gradients stop execution; there is no loss scaling or silent precision fallback. Within each layer, greedy upgrades stop when no next step brings the discrete budget closer to its target. Candidates are `{1,2,3}` at average 2 and `{2,3,4}` at averages 2.5/3.
2. **Redistribution**: score isolated-layer GPTQ candidate maps using output KL against the full-precision teacher. The default five requested layer budgets are the center plus `{-0.10,-0.05,0,0.05,0.10}`. Two held-out slices, each 48×512 tokens, are pooled. The final `d-1` layers stay at their anchor states. Multiple-choice dynamic programming conserves the **actual integer parameter-bit total of the Stage-1 anchor**, not a rounded nominal average.
3. **Range refinement**: use the selected map unchanged in sequential GPTQ with damping 0.01. Search midpoint-centered, zero-anchored affine ranges per output row on the current GPTQ group state, with reconstruction norm 2.4 and `tau=0.50:0.025:1.10`. Ties favor the multiplier closest to 1. At average 2, refinement covers 1/2-bit groups; at averages 2.5/3 it covers 2/3/4-bit groups. Embeddings, normalization, and output heads remain full precision.

Calibration uses 128×2048 WikiText-2 training windows, seed 0. The KL pool uses seed 20260804, with a contiguous 64-token overlap rejection against calibration and previously accepted KL samples. The frozen slices use accepted-pool indices `0:32 + 64:80` and `32:64 + 80:96`. If too few disjoint samples remain, data preparation fails explicitly; increasing `--kl-pool-size` retains the sampling seed but should be recorded as a data-protocol change.

The token bundle records its tokenizer identity and sample identities. These checks prevent accidentally mixing token IDs from different models; they are not a guarantee of reproducing a historical dataset revision. Keep the exact model snapshot, data bundle, software versions, and run configuration when comparing numerical results.

## Evaluation conventions

- Qwen/Llama PPL uses the original token stream without inserting additional BOS tokens: 2048-token blocks, 2047 prediction targets, model-dtype cross entropy and FP32 aggregation. Wiki uses all full blocks; C4 uses the first 1100 validation texts joined with spaces and truncated to 256 full blocks.
- Gemma uses native BF16 (`--dtype bfloat16` on all run/evaluation commands), BOS plus 2047 body tokens per block, and 2046 prediction targets. BOS is included in calibration/Hessian and KL input/statistics, while PPL scores body-to-body predictions. Native decoder behavior, soft-capping, and tied embeddings are preserved.
- Zero-shot evaluation uses the bundled task/request implementation, zero demonstrations, batch size 1, maximum context 2048, and native special-token encoding. The reported mean prefers `acc_norm`, falling back to `acc`, over the six tasks. Its source lineage is documented in [THIRD_PARTY.md](../THIRD_PARTY.md).

`--max-chunks` for PPL and `--limit` for ZS are for engineering checks only. Limited outputs are explicitly marked and must not be substituted for full benchmark results. CPU fixtures and limited real-model checks do not establish agreement with all published numbers.

## Resources and continuation

Stage 1 and final reconstruction move decoder layers sequentially. Stage 2 needs the full model resident for output-distribution evaluation plus Hessian, restoration, and temporary-logit memory. A card that holds model weights alone may still be insufficient. For large models, expose only the intended GPUs and pass `--multi-gpu` to `depthquant-run` and `depthquant-zs`; decoder layers are kept indivisible. Multi-GPU execution requires its own validation and is not implied by the single-GPU checks.

Provide ample CPU RAM for the model and activation buffers. Disk must hold the model, full-precision teacher logits, intermediate reports, and final dequantized checkpoint. The teacher cache alone is approximately `2 × number_of_KL_samples × KL_length × vocabulary_size` bytes; for vocabulary size 151936 and 96×512 KL tokens this is about 14 GiB. Do not delete teacher files while allocation is running.

For explicit staging, use `depthquant-run --stage score`, then `--stage allocate`, then `--stage quantize` with otherwise identical arguments. A directory's `config.json` binds its model, tokenizer, data, precision, depth, and probe settings. Completed layer candidate reports are resumed during allocation; an interrupted quantization stage restarts from the original full-precision model. `completion.json` means quantization/checkpoint saving completed; it does **not** imply PPL or ZS evaluation completed.

## Code and artifacts

| Step | Source | Saved results |
|---|---|---|
| Prepare calibration and held-out windows | [prepare_data](../depthquant/prepare_data.py) | `tokens.pt`, `data.json`, PPL streams |
| Short-Depth Response Scoring | [scoring](../depthquant/scoring.py), [greedy upgrades](../depthquant/allocation_utils.py) | `scores.json`, `paths.json`, `anchor.json` |
| Full-Depth Allocation | [pricing](../depthquant/pipeline.py), [dynamic program](../depthquant/layer_kl_cross_layer.py) | `layer_*.json`, `solution.json`, `map.json` |
| Per-Row Range Refinement | [refinement](../depthquant/refinement.py), [replay](../depthquant/reconstruction.py) | `range_diagnostics.json`, `quantization_state.pt`, `checkpoint/` |

For each linear module, `quantization_state.pt` stores FP32 scales and zero points, the group index of each column, **actual bit widths per group**, and group size. Always pair this file with the checkpoint from the same run.

### Reading the results

- Budgets count quantized weight bits, not metadata or total file size. Compare like-for-like evaluation protocols.
- At 2 bits, uniform SignRoundV2 W2A16 has lower C4 perplexity and higher average six-task accuracy on both Qwen3-8B and Qwen2.5-7B. DepthQuant has lower WikiText-2 perplexity on both.
- The reported Llama-2-70B offline stages sum to 171.15 h at 2 bits and 170.67 h at 2.5 bits. These are elapsed times, not GPU-hours or an estimate for this standalone implementation.
