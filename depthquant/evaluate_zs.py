"""Six-task zero-shot accuracy with the accepted paper evaluator."""
import argparse
from pathlib import Path

from .io import write_json

TASKS=('arc_challenge','arc_easy','hellaswag','piqa','winogrande','boolq')


def six_task_mean(results):
    scores=[]
    for name in TASKS:
        row=results[name]
        metric=next((key for key in ('acc_norm','acc') if key in row),None)
        if metric is None or not 0<=float(row[metric])<=1:
            raise ValueError(f'Missing or invalid accuracy: {name}')
        scores.append(float(row[metric]))
    return sum(scores)/6*100


def task_instances(data=None):
    from .evaluation.tasks import TASK_REGISTRY
    if data is None:
        return list(TASKS)
    from datasets import load_from_disk
    tasks=[]
    for name in TASKS:
        cls=TASK_REGISTRY[name]
        task=object.__new__(cls)
        task.dataset=load_from_disk(str(Path(data)/name))
        task._training_docs=None
        task._fewshot_docs=None
        task.EVAL_HARNESS_NAME=name
        tasks.append(task)
    return tasks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dtype',choices=['float16','bfloat16'],default='bfloat16')
    parser.add_argument('--multi-gpu',action='store_true')
    parser.add_argument('--task-data',type=Path,help='Offline DatasetDict folders named after each task')
    parser.add_argument('--limit',type=int,help='Testing only; omit for formal evaluation')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.limit is not None and args.limit<=0:
        parser.error('--limit must be positive')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .pipeline import place_model
    from .evaluation import evaluator
    from .evaluation.models.hf_model import HFLM
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=getattr(torch,args.dtype),
        attn_implementation='eager',low_cpu_mem_usage=True).eval()
    model.config.use_cache=False
    place_model(model,args.device,args.multi_gpu)
    tokenizer=AutoTokenizer.from_pretrained(args.model)

    class PaperModel(HFLM):
        def tok_encode(self,string):
            return self.tokenizer.encode(string,add_special_tokens=True)

    lm=PaperModel(pretrained=model,tokenizer=tokenizer,device=args.device,batch_size=1,max_length=2048)
    lm._device=model.model.embed_tokens.weight.device
    with torch.no_grad():
        result=evaluator.simple_evaluate(model=lm,tasks=task_instances(args.task_data),num_fewshot=0,
            batch_size=1,device=args.device,no_cache=True,limit=args.limit,bootstrap_iters=100000)
    result['six_task_mean_percent']=six_task_mean(result['results'])
    result['recipe']=dict(model=args.model,dtype=args.dtype,special_tokens=True,
        fewshot=0,max_length=2048,limit=args.limit,scope='full' if args.limit is None else 'limited_validation',
        evaluator_revision='008fc2a23245c40384f2312718433eeb1e0f87a9')
    write_json(args.output,result)
    print(result['six_task_mean_percent'],flush=True)


if __name__=='__main__':
    main()
