<div align="center">

# DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation

**ICLR 2027** · Zikang Zhu, Weikang Meng, Zheng Zhang

[Quick start](#quick-start) · [Results](#selected-results) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation)

</div>

**DepthQuant** is a mixed-precision, weight-only post-training quantization method for LLMs. It allocates bits based on how quantization errors propagate through the model.

- **Within each layer**, DepthQuant ranks bit upgrades by their estimated effect one Transformer block deeper.
- **Across layers**, it uses output KL divergence and dynamic programming to redistribute a fixed bit budget.
- **With the allocation fixed**, it refines each row's quantization range during GPTQ reconstruction.

![DepthQuant: short-depth response scoring, full-depth allocation, and per-row range refinement](figures/framework.png)

## Quick start

### Install

Linux · Bash · Python 3.10 · PyTorch 2.1.2 (CUDA 11.8) · GPU with BF16 support

```bash
git clone https://github.com/ZikangZhu-02/DepthQuant.git
cd DepthQuant
conda create -n depthquant python=3.10 -y
conda activate depthquant
python -m pip install --upgrade pip "setuptools>=68,<81" wheel
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e . "accelerate==1.10.1"
```

### Quantize and evaluate Qwen2.5-7B

Set `MODEL` to a Hugging Face ID or local directory for Qwen2, Qwen2.5, Qwen3, Llama or Gemma 2.

```bash
MODEL=Qwen/Qwen2.5-7B
BITS=3    # 2, 2.5 or 3
GPU=0

bash scripts/run.sh prepare "$MODEL"   # once per model
bash scripts/run.sh tasks              # once per workspace
bash scripts/run.sh quantize "$MODEL" "$BITS" "$GPU"
bash scripts/run.sh eval     "$MODEL" "$BITS" "$GPU"
```

**Outputs:** `runs/Qwen2.5-7B_avg3/`

| File | Contents |
|---|---|
| `map.json` | Bit width per weight group |
| `checkpoint/` | Dequantized BF16 model for evaluation |
| `quantization_state.pt` | Group indices, bit widths, scales and zero points |
| `ppl.json` | WikiText-2 and C4 perplexity |
| `zs.json` | Per-task accuracy and `six_task_mean_percent` |

[Run individual stages](docs/reproduction.md#run-individual-stages) · [Offline inputs](docs/reproduction.md#offline-inputs) · [Multi-GPU and storage](docs/reproduction.md#resources-and-continuation)

## Selected results

Six-task zero-shot accuracy (%) at **2 bits per weight on average**.

| Model | SliM | DepthQuant | Gain vs. SliM (pp) |
|---|---:|---:|---:|
| Qwen2.5-7B | 48.65 | **57.75** | +9.10 |
| Qwen3-8B | 46.05 | **57.12** | +11.07 |
| Qwen2.5-32B | 65.72 | **70.61** | +4.89 |
| Qwen3-32B | 57.90 | **69.49** | +11.59 |
| Llama-2-70B | 66.03 | **69.68** | +3.65 |

On Qwen3-8B at 3 bits, we compared four allocations using the same GPTQ backend. DepthQuant led the next-best allocation by **1.87 percentage points** without range refinement and **1.32 points** with it.

[Evaluation protocol and additional results](docs/reproduction.md#evaluation)

## Citation

```bibtex
@inproceedings{zhu2027depthquant,
  title     = {{DepthQuant}: Depth Error Propagation for Mixed-Precision Bit Allocation},
  author    = {Zhu, Zikang and Meng, Weikang and Zhang, Zheng},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [GPTQ](https://github.com/IST-DASLab/gptq), [SliM-LLM](https://github.com/Aaronhuang-778/SliM-LLM) and the [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness). [Third-party notices](THIRD_PARTY.md)
