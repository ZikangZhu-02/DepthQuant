"""Sequential reconstruction from the frozen, cross-layer bit map."""
import torch

from .backends import build_gptq_backend
from .modelutils import forward_transformer_layer
from .scoring import capture_first_layer_input, quantizable_layers


def validate_map(model, args, allocation):
    layers = model.model.layers
    if set(allocation) != set(range(len(layers))):
        raise ValueError("Allocation does not cover all decoder layers")
    for i, layer in enumerate(layers):
        modules = quantizable_layers(layer)
        if set(allocation[i]) != set(modules):
            raise ValueError(f"Incorrect module coverage in layer {i}")
        for name, module in modules.items():
            bits = allocation[i][name]
            groups = (module.in_features + args.groupsize - 1) // args.groupsize
            if len(bits) != groups or not set(bits).issubset(args.candidate_bits):
                raise ValueError(f"Invalid group map for layer {i}, {name}")


@torch.no_grad()
def quant_sequential(model, tokens, dev, allocation, args):
    validate_map(model, args, allocation)
    use_cache = model.config.use_cache
    model.config.use_cache = False
    state, diagnostics = {}, {}
    try:
        samples = [capture_first_layer_input(args.model, model, (ids,), dev) for ids in tokens]
        for i, layer in enumerate(model.model.layers):
            layer.to(dev)
            modules = quantizable_layers(layer)
            helpers = {n: build_gptq_backend(args, m, refine=True) for n, m in modules.items()}
            handles = []
            try:
                for name, module in modules.items():
                    def capture(_, inputs, out, key=name):
                        helpers[key].add_batch(inputs[0].detach(), out.detach())
                    handles.append(module.register_forward_hook(capture))
                for hidden, kwargs in samples:
                    forward_transformer_layer(layer, hidden, kwargs, model=model)
            finally:
                for handle in handles:
                    handle.remove()

            for name, helper in helpers.items():
                bits, scales, zeros, indices = helper.fasterquant(
                    percdamp=args.percdamp, blocksize=args.groupsize, layer_name=name,
                    saved_block_precision=allocation[i][name])
                if bits != allocation[i][name]:
                    raise RuntimeError("Reconstruction changed the frozen allocation")
                key = f"model.layers.{i}.{name}"
                state[key] = (scales.cpu(), zeros.cpu(), indices.cpu(), bits, args.groupsize)
                diagnostics[key] = helper.export_quantizer_diagnostics()
                helper.free()
            # Subsequent layers see the reconstructed prefix, unlike candidate pricing.
            for j, (hidden, kwargs) in enumerate(samples):
                samples[j] = forward_transformer_layer(layer, hidden, kwargs, model=model)[0], kwargs
            layer.cpu()
        return state, diagnostics
    finally:
        model.config.use_cache = use_cache
        model.cpu()
