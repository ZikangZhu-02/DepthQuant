"""Download once and export the six accepted task datasets for offline evaluation."""
import argparse
from pathlib import Path

from .io import write_json
from .evaluate_zs import TASKS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from .evaluation.tasks import TASK_REGISTRY
    tasks={name:TASK_REGISTRY[name]() for name in TASKS}
    args.output.mkdir(parents=True)
    metadata={}
    for name,task in tasks.items():
        task.dataset.save_to_disk(str(args.output/name))
        metadata[name]={split:dict(rows=len(data),fingerprint=data._fingerprint)
                        for split,data in task.dataset.items()}
    write_json(args.output/'datasets.json',metadata)


if __name__=='__main__':
    main()
