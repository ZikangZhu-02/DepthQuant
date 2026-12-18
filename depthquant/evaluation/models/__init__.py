from .hf_model import HFLM


def get_model(name):
    if name not in ('hf-causal','hf'):
        raise KeyError(name)
    return HFLM
