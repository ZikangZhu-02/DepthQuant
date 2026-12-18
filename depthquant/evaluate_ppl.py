"""Memory-efficient PPL evaluation with explicit model-family conventions."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .io import tensor_digest, write_json
from .modelutils import forward_transformer_layer, finalize_model_logits
from .pipeline import _cpu
from .scoring import capture_first_layer_input


def bos_block(raw, bos):
    body=raw[:,1:] if int(raw[0,0])==bos else raw[:,:-1]
    return torch.cat((raw.new_full((1,1),bos),body),dim=1)


def block_loss(logits, ids, gemma=False):
    if gemma:
        values=[]
        for start in range(1,ids.shape[1]-1,64):
            end=min(start+64,ids.shape[1]-1)
            values.append(F.cross_entropy(logits[:,start:end].float().reshape(-1,logits.shape[-1]),
                          ids[:,start+1:end+1].reshape(-1),reduction='none').cpu())
        return torch.cat(values).double().mean()
    # Preserve the original non-Gemma evaluator's CE dtype and reduction.
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),ids[:,1:].reshape(-1)).float()


@torch.no_grad()
def evaluate(model, stream, device, length=2048, max_chunks=0):
    if stream.dtype!=torch.int64 or stream.ndim!=2 or stream.shape[0]!=1:
        raise ValueError('Expected an int64 token stream [1,N]')
    full=stream.shape[1]//length
    count=min(full,max_chunks) if max_chunks else full
    if not count or length<3 or max_chunks<0:
        raise ValueError('No full blocks or invalid evaluation length')
    gemma=model.config.model_type=='gemma2'
    blocks=[stream[:,i*length:(i+1)*length] for i in range(count)]
    if gemma:
        if model.config.bos_token_id is None:
            raise ValueError('Missing native BOS ID')
        blocks=[bos_block(value,model.config.bos_token_id) for value in blocks]
    model.cpu()
    model.config.use_cache=False
    hidden,kwargs=[],[]
    for ids in blocks:
        value,kw=capture_first_layer_input('',model,(ids,None),torch.device(device))
        hidden.append(value.cpu())
        kwargs.append(_cpu(kw))
    model.cpu()
    for index,layer in enumerate(model.model.layers):
        layer.to(device)
        hidden=[forward_transformer_layer(layer,value.to(device),kw,model=model)[0].cpu()
                for value,kw in zip(hidden,kwargs)]
        layer.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'PPL layer={index}',flush=True)
    model.model.norm.to(device)
    model.lm_head.to(device)
    losses=[]
    for value,ids in zip(hidden,blocks):
        logits=finalize_model_logits(model,model.lm_head(model.model.norm(value.to(device))))
        loss=block_loss(logits,ids.to(device),gemma).cpu()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite PPL loss')
        losses.append(loss)
    # Gemma was reported with Python/FP64 aggregation, others with FP32 tensors.
    mean=sum(float(value) for value in losses)/count if gemma else float(torch.stack([value*length for value in losses]).sum()/(count*length))
    result=dict(perplexity=math.exp(mean),chunks=count,available_chunks=full,
        targets_per_chunk=length-(2 if gemma else 1),block_length=length,
        protocol='gemma_bos_body_only' if gemma else 'original_token_stream',
        loss_dtype='float32' if gemma else str(next(model.parameters()).dtype),
        input_sha256=tensor_digest(stream),chunk_nll=[float(value) for value in losses],
        scope='full' if not max_chunks else 'limited_validation')
    model.cpu()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--wiki',type=Path,required=True)
    parser.add_argument('--c4',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dtype',choices=['float16','bfloat16'],default='bfloat16')
    parser.add_argument('--max-chunks',type=int,default=0,help='Testing only; 0 evaluates all full blocks')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=getattr(torch,args.dtype),
        attn_implementation='eager',low_cpu_mem_usage=True).eval()
    results={}
    for name,path in (('wiki',args.wiki),('c4',args.c4)):
        if path:
            results[name]=evaluate(model,torch.load(path,map_location='cpu',weights_only=True),
                                   args.device,max_chunks=args.max_chunks)
    write_json(args.output,dict(model=args.model,dtype=args.dtype,results=results))


if __name__=='__main__':
    main()
