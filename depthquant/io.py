"""Run records and explicit token-bundle validation."""
import hashlib
import json
import os
from pathlib import Path

import torch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def save_tensor(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    torch.save(value, temporary)
    os.replace(temporary, path)


def tokenizer_identity(tokenizer):
    payload = dict(vocabulary=sorted(tokenizer.get_vocab().items()),
                   special_tokens=tokenizer.special_tokens_map)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                          default=str).encode('utf-8')).hexdigest()


def read_tokens(path, vocab_size=None):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(bundle, dict) or not {'calibration', 'kl_a', 'kl_b', 'metadata'} <= set(bundle):
        raise ValueError('Prepare a token bundle with depthquant.prepare_data')
    for role in ('calibration', 'kl_a', 'kl_b'):
        values = bundle[role]
        if not isinstance(values, list) or not values:
            raise ValueError(f'{role} must be a nonempty list')
        length = values[0].shape[-1]
        if length < 2:
            raise ValueError(f'{role} needs at least two tokens')
        for value in values:
            if value.dtype != torch.int64 or value.shape != (1, length):
                raise ValueError(f'Invalid {role} tensor')
            if int(value.min()) < 0 or (vocab_size and int(value.max()) >= vocab_size):
                raise ValueError(f'{role} token outside vocabulary')
    identities = [tensor_digest(value) for role in ('calibration', 'kl_a', 'kl_b') for value in bundle[role]]
    if len(identities) != len(set(identities)):
        raise ValueError('Exact calibration/KL sample reuse')
    return bundle


def candidate_bits(average):
    if average not in (2., 2.5, 3.):
        raise ValueError('Supported average bits: 2, 2.5, 3')
    return [1, 2, 3] if average == 2 else [2, 3, 4]


def parameter_bits(items, allocation):
    return sum(int(row['param_count']) * int(allocation[int(row['layer_idx'])][row['name']][int(row['block_idx'])])
               for row in items)


def integer_map(value):
    return {int(layer): {name: [int(bit) for bit in bits] for name, bits in modules.items()}
            for layer, modules in value.items()}
