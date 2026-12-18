"""Short-depth scoring, global budget redistribution and range reconstruction."""
import gc
import math
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import scoring, reconstruction
from .backends import build_gptq_backend
from .io import candidate_bits, parameter_bits, save_tensor, write_json
from .layer_kl_frontier import build_layer_budget_points, token_metric_sums
from .layer_kl_cross_layer import solve_layer_multiple_choice
from .modelutils import forward_transformer_layer


def arguments(model, config):
    bits = candidate_bits(config['average_bit'])
    return SimpleNamespace(model=model, groupsize=config['group_size'],
        vjp_window_size=config['depth'], vjp_samples=config['probes'], percdamp=.01,
        candidate_bits=bits, refined_bits=(1,2) if config['average_bit']==2 else tuple(bits))


def score(model, tokens, config, output, device):
    model.seqlen = tokens[0].shape[1]
    args = arguments(model.config.model_type, config)
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    items = scoring.estimate_window_model_costs(args, model, [(x,None) for x in tokens],
                                                args.candidate_bits, torch.device(device))
    if not items or any(not torch.isfinite(torch.tensor(list(row['costs'].values()),dtype=torch.float64)).all() for row in items):
        raise ValueError('Non-finite or empty sensitivity output')
    by_layer = {i:[row for row in items if row['layer_idx']==i] for i in range(len(model.model.layers))}
    budgets = [round(config['average_bit'] + delta, 8) for delta in (-.10,-.05,0,.05,.10)]
    paths = {layer:build_layer_budget_points(rows, args.candidate_bits,
                [[row['costs'][bit] for bit in args.candidate_bits] for row in rows], budgets)
             for layer,rows in by_layer.items()}
    anchor = {layer:points[2]['module_map'] for layer,points in paths.items()}
    write_json(Path(output)/'scores.json', items)
    write_json(Path(output)/'paths.json', paths)
    write_json(Path(output)/'anchor.json', anchor)
    return items, paths, anchor


def place_model(model, device, multi_gpu=False):
    if not multi_gpu:
        return model.to(device)
    from accelerate import dispatch_model, infer_auto_device_map
    if not torch.cuda.is_available():
        raise ValueError('Multi-GPU placement requires CUDA')
    memory = {index:int(torch.cuda.mem_get_info(index)[0]*.85) for index in range(torch.cuda.device_count())}
    memory['cpu'] = 0
    mapping = infer_auto_device_map(model, max_memory=memory,
        no_split_module_classes=model._no_split_modules, dtype=next(model.parameters()).dtype)
    if any(str(value) in ('cpu','disk') for value in mapping.values()):
        raise MemoryError('Insufficient GPU memory for global forwards; expose more GPUs')
    return dispatch_model(model, device_map=mapping)


def release_model(model):
    if hasattr(model, 'hf_device_map'):
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(model, recurse=True)
        del model.hf_device_map
    model.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def allocate(model, bundle, config, items, paths, anchor, output, device, multi_gpu=False):
    output = Path(output)
    args = arguments(model.config.model_type, config)
    # Capture the unquantized prefix once. Candidate Hessians stay fixed per layer.
    hidden, kwargs = [], []
    model.cpu()
    for ids in bundle['calibration']:
        value, layer_kwargs = scoring.capture_first_layer_input(args.model, model, (ids,None), torch.device(device))
        hidden.append(value.cpu())
        kwargs.append({key:_cpu(value) for key,value in layer_kwargs.items()})
    model.cpu()
    model = place_model(model, device, multi_gpu)
    input_device = model.model.embed_tokens.weight.device
    samples = bundle['kl_a'] + bundle['kl_b']
    teacher_dir = output/'teacher'
    teacher_dir.mkdir(exist_ok=True)
    for index,ids in enumerate(samples):
        path = teacher_dir/f'{index:03d}.pt'
        if not path.exists():
            logits = model(ids.to(input_device), use_cache=False).logits
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite teacher output')
            save_tensor(path,logits.to(dtype=torch.float16,device='cpu'))
            del logits
        teacher=torch.load(path,map_location='cpu',weights_only=True)
        if teacher.shape != (1,ids.shape[1],model.config.vocab_size) or not torch.isfinite(teacher).all():
            raise ValueError('Invalid cached teacher output')
        del teacher
    options = {}
    layers = model.model.layers
    last_active = len(layers) - config['depth']
    for layer_index, layer in enumerate(layers):
        modules = scoring.quantizable_layers(layer)
        helpers = {name:build_gptq_backend(args,module) for name,module in modules.items()}
        handles = []
        next_hidden = []
        try:
            for name,module in modules.items():
                def capture(module, inp, out, key=name):
                    helpers[key].add_batch(inp[0].detach(), out.detach())
                handles.append(module.register_forward_hook(capture))
            layer_device = next(layer.parameters()).device
            for value,layer_kwargs in zip(hidden,kwargs):
                next_hidden.append(forward_transformer_layer(layer,value.to(layer_device),layer_kwargs,model=model)[0].cpu())
        finally:
            for handle in handles:
                handle.remove()
        snapshots = {name:(helper.H.cpu().clone(),helper.nsamples) for name,helper in helpers.items()}
        for helper in helpers.values():
            helper.free()
        del helpers
        originals = {name:module.weight.detach().cpu().clone() for name,module in modules.items()}
        points = paths[layer_index] if layer_index <= last_active else [paths[layer_index][2]]
        rows = [row for row in items if row['layer_idx']==layer_index]
        candidates = []
        report_path = output/f'layer_{layer_index:03d}.json'
        existing = []
        if report_path.exists():
                existing = json.loads(report_path.read_text(encoding='utf-8'))
        for point_index,point in enumerate(points):
            if point_index < len(existing):
                cached = existing[point_index]
                if (cached['map'] != point['module_map']
                        or cached['requested'] != point['requested_average_bit']
                        or cached['parameter_count'] != sum(r['param_count'] for r in rows)
                        or cached['parameter_bits'] != parameter_bits(rows, {layer_index: cached['map']})
                        or not math.isfinite(cached['cost'])):
                    raise ValueError(f'Inconsistent candidate cache: {report_path}')
                candidates.append(cached)
                continue
            try:
                for name,module in modules.items():
                    helper = build_gptq_backend(args,module)
                    helper.H.copy_(snapshots[name][0])
                    helper.nsamples = snapshots[name][1]
                    actual,*_ = helper.fasterquant(blocksize=args.groupsize,percdamp=args.percdamp,
                        saved_block_precision=point['module_map'][name],layer_name=name)
                    if actual != point['module_map'][name]:
                        raise ValueError('GPTQ changed the candidate map')
                    helper.free()
                    del helper
                total, count = 0., 0
                for index,ids in enumerate(samples):
                    teacher = torch.load(teacher_dir/f'{index:03d}.pt', map_location='cpu', weights_only=True)
                    student = model(ids.to(input_device),use_cache=False).logits
                    if not torch.isfinite(student).all():
                        raise ValueError('Non-finite candidate output')
                    metrics = token_metric_sums(teacher.to(student.device),student,ids.to(student.device),token_chunk_size=64)
                    del teacher, student
                    total += metrics['kl_sum']
                    count += metrics['token_count']
                candidates.append(dict(parameter_count=sum(row['param_count'] for row in rows),
                    parameter_bits=parameter_bits(rows,{layer_index:point['module_map']}),cost=total/count,
                    map=point['module_map'],requested=point['requested_average_bit']))
                write_json(report_path,candidates)
                print(f'KL layer={layer_index} candidate={point_index} cost={total/count:.8g}',flush=True)
            finally:
                for name,module in modules.items():
                    module.weight.copy_(originals[name].to(module.weight.device))
        options[layer_index] = candidates
        hidden = next_hidden
        del snapshots, originals
        gc.collect()
    target = parameter_bits(items,anchor)
    solution = solve_layer_multiple_choice(options,target)
    selected = {layer:options[layer][index]['map'] for layer,index in solution['selected_option_indices'].items()}
    if solution['budget_delta'] != 0 or parameter_bits(items,selected) != target:
        raise ValueError('Redistribution changed the total parameter-bit budget')
    write_json(output/'solution.json', solution)
    write_json(output/'map.json', selected)
    release_model(model)
    return selected


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value,tuple):
        return tuple(_cpu(item) for item in value)
    if isinstance(value,list):
        return [_cpu(item) for item in value]
    if isinstance(value,dict):
        return {key:_cpu(item) for key,item in value.items()}
    return value


@torch.no_grad()
def quantize(model, bundle, config, allocation, output, device):
    output = Path(output)
    args = arguments(model.config.model_type, config)
    state, diagnostics = reconstruction.quant_sequential(
        model, bundle['calibration'], torch.device(device), allocation, args)
    if len(state) != sum(len(modules) for modules in allocation.values()):
        raise ValueError('Quantization did not cover every allocated module')
    if not all(row['protected_bit_widths']==list(args.refined_bits) for row in diagnostics.values()):
        raise ValueError('Wrong range-refinement coverage')
    write_json(output/'range_diagnostics.json',diagnostics)
    save_tensor(output/'quantization_state.pt',state)
    model.cpu()
    if any(not torch.isfinite(value).all() for value in model.parameters()):
        raise ValueError('Non-finite reconstructed weights')
    model.save_pretrained(output/'checkpoint',safe_serialization=True,max_shard_size='4GB')
