"""Short-Depth Response Scoring (SDS), with a logit endpoint at the tail."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .modelutils import capture_layer_kwargs, forward_transformer_layer, finalize_model_logits


def probe_inner_product(gradient, perturbation):
    """FP32 VJP projection with an FP64 energy accumulator."""
    return torch.sum(gradient.float() * perturbation.float()).double()

def apply_tail_output_head(model_name, model, hidden, dev):
    norm = model.model.norm.to(dev)
    logits = model.lm_head.to(dev)(norm(hidden))
    return finalize_model_logits(model, logits)


def move_tail_output_head_to_cpu(model_name, model):
    model.lm_head.cpu()
    model.model.norm.cpu()


def move_input_modules(model_name, model, dev):
    model.model.embed_tokens.to(dev)
    rotary = getattr(model.model, "rotary_emb", None)
    if rotary is not None:
        rotary.to(dev)


def capture_first_layer_input(model_name, model, batch, dev):
    layers = model.model.layers
    move_input_modules(model_name, model, dev)
    layers[0] = layers[0].to(dev)
    cache = {"hidden": None, "layer_kwargs": {}}

    class CapturedInput(Exception):
        pass

    def capture(module, inputs, kwargs):
        cache["hidden"] = inputs[0].detach()
        cache["layer_kwargs"] = capture_layer_kwargs(kwargs)
        raise CapturedInput

    handle = layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.no_grad():
            model(batch[0].to(dev))
    except CapturedInput:
        pass
    finally:
        handle.remove()
    move_input_modules(model_name, model, "cpu")
    layers[0] = layers[0].cpu()
    torch.cuda.empty_cache()
    if cache["hidden"] is None:
        raise RuntimeError("Failed to capture the first transformer layer input")
    return cache["hidden"], cache["layer_kwargs"]


def quantizable_layers(layer):
    return {name: module for name, module in layer.named_modules()
            if isinstance(module, nn.Linear)}


def _rtn(block, bit):
    """Row-wise asymmetric min/max on a single input group."""
    lo = block.min(dim=1, keepdim=True).values.clamp_max(0)
    hi = block.max(dim=1, keepdim=True).values.clamp_min(0)
    levels = 2 ** bit - 1
    scale = ((hi - lo) / levels).clamp_min(1e-8)
    zero = torch.round(-lo / scale)
    codes = (torch.round(block / scale) + zero).clamp(0, levels)
    return scale * (codes - zero)


def module_block_output_delta(module, inp, bit, block_idx, groupsize):
    weight = module.weight.detach()
    start = block_idx * groupsize
    end = min(start + groupsize, weight.shape[1])
    if start >= end:
        raise ValueError("Invalid block index")
    block = weight[:, start:end].float()
    qblock = _rtn(block, bit)
    delta = (qblock - block).to(device=inp.device, dtype=inp.dtype)
    return F.linear(inp[..., start:end], delta)


def _window(args, model, layers, start, hidden, kwargs, bits, device, sums):
    """One source block. All groups share the same output probes."""
    stop = min(start + args.vjp_window_size, len(layers))
    tail = stop - start < args.vjp_window_size
    modules = quantizable_layers(layers[start])
    inputs, outputs, handles = {}, {}, []

    def capture(name):
        def hook(module, x, y):
            inputs[name], outputs[name] = x[0].detach(), y
        return hook

    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(capture(name)))
        with torch.enable_grad():
            y = hidden.detach().requires_grad_(True)
            for i in range(start, stop):
                y = forward_transformer_layer(layers[i].to(device), y, kwargs, model=model)[0]
                if i == start:
                    next_hidden = y.detach()
            if tail:
                y = apply_tail_output_head(args.model, model, y, device)
            for probe in range(args.vjp_samples):
                z = torch.empty_like(y).bernoulli_(0.5).mul_(2).sub_(1)
                grads = torch.autograd.grad((y * z).sum(), [outputs[n] for n in modules],
                                            retain_graph=probe + 1 < args.vjp_samples)
                for name, grad in zip(modules, grads):
                    if not torch.isfinite(grad).all():
                        raise ValueError(f"Non-finite VJP: layer {start}, {name}, probe {probe}")
                    energy = sums[start, name]
                    for group in range(len(energy)):
                        for col, bit in enumerate(bits):
                            delta = module_block_output_delta(
                                modules[name], inputs[name], bit, group, args.groupsize)
                            energy[group, col] += probe_inner_product(grad, delta).square()
        return next_hidden
    finally:
        for handle in handles:
            handle.remove()
        for i in range(start, stop):
            layers[i].cpu()
        if tail:
            move_tail_output_head_to_cpu(args.model, model)


def estimate_window_model_costs(args, model, dataloader, candidate_bits, dev):
    if min(args.vjp_window_size, args.groupsize, args.vjp_samples) < 1:
        raise ValueError("Depth, group size and probe count must be positive")
    model.cpu()
    layers = model.model.layers
    sums, rows = {}, []
    for i, layer in enumerate(layers):
        for name, module in quantizable_layers(layer).items():
            weight = module.weight.detach()
            height, width = weight.shape
            groups = range(0, width, args.groupsize)
            sums[i, name] = torch.zeros(len(groups), len(candidate_bits),
                                        dtype=torch.float64, device=dev)
            for group, offset in enumerate(groups):
                rows.append(dict(layer_idx=i, name=name, block_idx=group,
                                 param_count=height * min(width - offset, args.groupsize),
                                 candidate_bits=list(candidate_bits), num_blocks=len(groups)))

    count = 0
    for batch in dataloader:
        hidden, kwargs = capture_first_layer_input(args.model, model, batch, dev)
        for i in range(len(layers)):
            hidden = _window(args, model, layers, i, hidden, kwargs, candidate_bits, dev, sums)
        count += args.vjp_samples
    if not count:
        raise ValueError("Calibration is empty")
    costs = {k: (v.cpu() / count).tolist() for k, v in sums.items()}
    for row in rows:
        values = costs[row['layer_idx'], row['name']][row['block_idx']]
        row['costs'] = dict(zip(candidate_bits, values))
    return rows
