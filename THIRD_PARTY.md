# Code origins and notices

- [GPTQ](https://github.com/IST-DASLab/gptq) by Frantar et al. provides the algorithm for error compensation during reconstruction. See [Apache-2.0](licenses/GPTQ.txt). This release implements linear-only reconstruction from a frozen per-group bit map, separates the calibration statistics from the range search, and replays decoder blocks with native masks and positions. These files are not an unmodified distribution of GPTQ.
- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) provides the evaluation code under the [MIT license](depthquant/evaluation/LICENSE.md). The copy in `depthquant/evaluation` is adapted from the research environment (upstream revision `008fc2a23245c40384f2312718433eeb1e0f87a9`). It narrows the model and task registries and supports loading the six tasks from local dataset directories.
- [SliM-LLM](https://github.com/Aaronhuang-778/SliM-LLM) informed the original research implementation and provides a baseline in the paper. This release does not include its repository, mixed-bit CUDA decoder, or the packed-inference benchmark.

The licenses linked above apply to their respective components. No blanket license for the remaining project code has been selected. Model checkpoints and datasets are not distributed here; obtain them from their providers under the applicable terms.
