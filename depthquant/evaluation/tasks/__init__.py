from .arc import ARCEasy, ARCChallenge
from .hellaswag import HellaSwag
from .piqa import PiQA
from .superglue import BoolQ
from .winogrande import Winogrande

TASK_REGISTRY={'arc_challenge':ARCChallenge,'arc_easy':ARCEasy,'hellaswag':HellaSwag,
               'piqa':PiQA,'winogrande':Winogrande,'boolq':BoolQ}
ALL_TASKS=sorted(TASK_REGISTRY)


def get_task(name):
    return TASK_REGISTRY[name]


def get_task_dict(entries):
    return {entry:get_task(entry)() for entry in entries if isinstance(entry,str)} | {
        getattr(entry,'EVAL_HARNESS_NAME',type(entry).__name__):entry
        for entry in entries if not isinstance(entry,str)}
