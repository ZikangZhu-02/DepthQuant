<div align="center">

# DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation

**ICLR 2027** · Zikang Zhu, Weikang Meng, Zheng Zhang

[Quick start](#quick-start) · [Results](#selected-results) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation)

</div>

This is the official implementation of **DepthQuant**, a mixed-precision, weight-only post-training quantization method for large language models.

Two weight groups can have similar local quantization errors but very different effects on the next token. DepthQuant uses **two views of the same error** to decide where an extra bit helps most:

1. **Within a layer**, estimate how each bit upgrade changes the response one Transformer block deeper. Use these estimates to rank upgrades and build candidate allocations.
2. **Across layers**, measure how each candidate changes the final output distribution using KL divergence. Choose one allocation per layer by dynamic programming, keeping the total weight-bit budget fixed.

Once the bits are assigned, per-row range refinement improves reconstruction without changing the allocation.

![DepthQuant: short-depth response scoring, full-depth allocation, and per-row range refinement](figures/framework.png)

## Quick start

### 1. Install

Use Linux, Bash and Python 3.10. The following commands use the CUDA 11.8 build of PyTorch. For real models, use a BF16-capable GPU with room for the model **and** allocation buffers. See [memory and disk requirements](docs/reproduction.md#resources-and-continuation) before starting a large run.

```bash
git clone https://github.com/ZikangZhu-02/DepthQuant.git
cd DepthQuant
conda create -n depthquant python=3.10 -y
conda activate depthquant
python -m pip install --upgrade pip "setuptools>=68,<81" wheel
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e . "accelerate==1.10.1"

# Optional: run the offline CPU tests with tiny, randomly initialized models.
bash scripts/run.sh test
```

### 2. Prepare data, quantize and evaluate

Run these commands from the repository root. `MODEL` can be a Hugging Face model ID or a local snapshot directory. The supported decoder types are `qwen2` (including Qwen2.5), `qwen3`, `llama` and `gemma2`.

```bash
MODEL=Qwen/Qwen2.5-7B
BITS=3                         # average weight bits: 2, 2.5 or 3
GPU=0                          # or e.g. 0,1 for multi-GPU allocation and zero-shot evaluation

bash scripts/run.sh prepare "$MODEL"           # once per model: calibration, KL and PPL tokens
bash scripts/run.sh tasks                      # once per output root: six zero-shot datasets
bash scripts/run.sh quantize "$MODEL" "$BITS" "$GPU"
bash scripts/run.sh eval     "$MODEL" "$BITS" "$GPU"
```

The first run needs access to the model and datasets. For local files or custom options, see the [offline and CLI examples](docs/reproduction.md#offline-inputs). To put outputs on a larger disk, set `export DQ_ROOT=/path/to/workdir` before running any of the commands above.

**What to expect:** the example writes `runs/Qwen2.5-7B_avg3/` under `DQ_ROOT` (the current directory by default).

| Output | Contents |
|---|---|
| `map.json` | Selected bit width for every quantized weight group |
| `checkpoint/` and `quantization_state.pt` | A **dequantized** Hugging Face model for evaluation, plus group indices, scales, zero points and bit widths |
| `ppl.json` | WikiText-2 and C4 perplexity |
| `zs.json` | ARC-Challenge, ARC-Easy, HellaSwag, PIQA, WinoGrande and BoolQ scores, plus `six_task_mean_percent` |

The bit budget refers to quantized weights, not the size of the saved BF16 checkpoint. This release covers quantization and accuracy evaluation; it does not include the packed CUDA inference benchmark.

### 3. Run individual stages (optional)

Use these **instead of** the two end-to-end commands to inspect intermediate results. Use the same model, budget and output root throughout.

```bash
bash scripts/run.sh score       "$MODEL" "$BITS" "$GPU"   # rank group upgrades
bash scripts/run.sh allocate    "$MODEL" "$BITS" "$GPU"   # redistribute the budget
bash scripts/run.sh reconstruct "$MODEL" "$BITS" "$GPU"   # GPTQ + per-row refinement
bash scripts/run.sh ppl         "$MODEL" "$BITS" "$GPU"   # perplexity only
bash scripts/run.sh zs          "$MODEL" "$BITS" "$GPU"   # zero-shot only
```

To resume an interrupted quantization run, repeat the `quantize` command. Data preparation and evaluation refuse to overwrite existing outputs. If `ppl.json` already exists and zero-shot evaluation is unfinished, run `zs` alone. See the [stage-by-stage file guide](docs/reproduction.md#code-and-artifacts) for details.

## Selected results

**Average 2-bit weights · six-task zero-shot accuracy (%)**. These are paper results. The last column is the difference in percentage points relative to SliM.

| Model | SliM | DepthQuant | Gain |
|---|---:|---:|---:|
| Qwen2.5-7B | 48.65 | **57.75** | +9.10 |
| Qwen3-8B | 46.05 | **57.12** | +11.07 |
| Qwen2.5-32B | 65.72 | **70.61** | +4.89 |
| Qwen3-32B | 57.90 | **69.49** | +11.59 |
| Llama-2-70B | 66.03 | **69.68** | +3.65 |

**How much comes from allocation?** At 3 bits on Qwen3-8B, we reconstructed four allocation maps with the same GPTQ backend. DepthQuant led the best competing map by **1.87 points without range refinement** and **1.32 points with identical refinement**.

**Trade-offs.** At 2 bits on Qwen3-8B and Qwen2.5-7B, uniform SignRoundV2 W2A16 achieved lower C4 perplexity and higher six-task accuracy than DepthQuant, while DepthQuant achieved lower WikiText-2 perplexity. The complete offline pipeline on Llama-2-70B took about **171 hours** at 2 bits. No scoring or allocation is needed at inference.

## Citation

If you use DepthQuant in your research, please cite:

```bibtex
@inproceedings{zhu2027depthquant,
  title     = {{DepthQuant}: Depth Error Propagation for Mixed-Precision Bit Allocation},
  author    = {Zhu, Zikang and Meng, Weikang and Zhang, Zheng},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [GPTQ](https://github.com/IST-DASLab/gptq), [SliM-LLM](https://github.com/Aaronhuang-778/SliM-LLM) and the [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness). See [third-party notices](THIRD_PARTY.md) for attribution and licensing.
