"""Run or resume the three-stage DepthQuant algorithm."""
import argparse
import json
from pathlib import Path

from .io import integer_map, read_tokens, tensor_digest, tokenizer_identity, write_json


def checkpoint_ready(output):
    marker = output / 'completion.json'
    if not marker.exists():
        return False
    record = json.loads(marker.read_text(encoding='utf-8'))
    root = output / 'checkpoint'
    index = root / 'model.safetensors.index.json'
    weights = {root / 'model.safetensors'}
    if index.is_file():
        weights = {root / name for name in json.loads(index.read_text(encoding='utf-8'))['weight_map'].values()}
    required = [root / 'config.json', root / 'tokenizer_config.json',
                output / 'quantization_state.pt', output / 'map.json', *weights]
    if not record.get('complete') or not weights or any(
            not file.is_file() or file.stat().st_size == 0 for file in required):
        raise ValueError('Incomplete checkpoint. Use a fresh output directory.')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--tokens',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--average-bit',type=float,choices=[2,2.5,3],default=3)
    parser.add_argument('--dtype',choices=['float16','bfloat16'],default='bfloat16')
    parser.add_argument('--depth',type=int,default=2)
    parser.add_argument('--probes',type=int,default=8)
    parser.add_argument('--group-size',type=int,default=128)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--multi-gpu',action='store_true')
    parser.add_argument('--stage',choices=['all','score','allocate','quantize'],default='all')
    args = parser.parse_args()
    if min(args.depth,args.probes,args.group_size)<=0:
        parser.error('Depth, probe count and group size must be positive')
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
    from .pipeline import score,allocate,quantize
    cfg = AutoConfig.from_pretrained(args.model)
    if cfg.model_type not in ('qwen2','qwen3','llama','gemma2'):
        raise ValueError('Unsupported decoder model')
    bundle = read_tokens(args.tokens,cfg.vocab_size)
    if bundle['metadata']['model_type'] != cfg.model_type:
        raise ValueError('Tokenizer/model family mismatch')
    tokenizer=AutoTokenizer.from_pretrained(args.model,use_fast=False)
    identity=tokenizer_identity(tokenizer)
    if bundle['metadata'].get('tokenizer_identity') != identity:
        raise ValueError('Token bundle does not match the selected tokenizer; prepare it again')
    local = Path(args.model)
    snapshot = getattr(cfg, '_commit_hash', None)
    if local.is_dir():
        snapshot = {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                    for p in local.iterdir() if p.suffix in ('.safetensors', '.bin', '.json')}
    config = dict(model=str(local.resolve()) if local.is_dir() else args.model, snapshot=snapshot,model_type=cfg.model_type,average_bit=args.average_bit,
        dtype=args.dtype,depth=args.depth,probes=args.probes,group_size=args.group_size,seed=args.seed,
        tokenizer_identity=identity,vjp_numerics='fp32_projection_v1',
        data={role:[tensor_digest(value) for value in bundle[role]] for role in ('calibration','kl_a','kl_b')})
    args.output.mkdir(parents=True,exist_ok=True)
    config_path = args.output/'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Output belongs to a different configuration; choose a new directory')
    elif any(args.output.iterdir()):
        raise ValueError('Output directory is not empty')
    else:
        write_json(config_path,config)
    if args.stage in ('all','quantize') and checkpoint_ready(args.output):
        print('Already complete',flush=True)
        return
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=getattr(torch,args.dtype),
        attn_implementation='eager',low_cpu_mem_usage=True).eval()
    use_cache = model.config.use_cache
    model.config.use_cache=False
    scoring_complete = all((args.output/name).exists() for name in ('scores.json','paths.json','anchor.json'))
    if args.stage in ('all','score') and not scoring_complete:
        score(model,bundle['calibration'],config,args.output,args.device)
    if args.stage=='score':
        return
    items = json.loads((args.output/'scores.json').read_text(encoding='utf-8'))
    paths = {int(layer):value for layer,value in json.loads((args.output/'paths.json').read_text(encoding='utf-8')).items()}
    anchor = integer_map(json.loads((args.output/'anchor.json').read_text(encoding='utf-8')))
    if args.stage in ('all','allocate') and not (args.output/'map.json').exists():
        allocate(model,bundle,config,items,paths,anchor,args.output,args.device,args.multi_gpu)
    if args.stage=='allocate':
        return
    allocation = integer_map(json.loads((args.output/'map.json').read_text(encoding='utf-8')))
    if checkpoint_ready(args.output):
        print('Already complete',flush=True)
        return
    from .io import parameter_bits
    if parameter_bits(items, anchor) != parameter_bits(items, allocation):
        raise ValueError('Saved allocation changed the bit budget')
    model.config.use_cache = use_cache
    quantize(model,bundle,config,allocation,args.output,args.device)
    tokenizer.save_pretrained(args.output/'checkpoint')
    write_json(args.output/'completion.json',dict(complete=True,stages=['score','allocate','quantize'],
        checkpoint='checkpoint',average_bit=args.average_bit,metrics_pending=True))


if __name__=='__main__':
    main()
