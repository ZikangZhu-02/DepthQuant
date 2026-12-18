"""Prepare WikiText-2 calibration/KL samples and WikiText-2/C4 PPL tokens."""
import argparse
import hashlib
import random
from pathlib import Path

import torch

from .io import tensor_digest, tokenizer_identity, write_json


def sample_windows(stream, count, length, seed):
    rng = random.Random(seed)
    if stream.shape[1] <= length:
        raise ValueError('Corpus is shorter than the sampling window')
    return [stream[:, (start := rng.randint(0, stream.shape[1] - length - 1)):start + length].clone()
            for _ in range(count)]


def window_hashes(batch, length=64):
    values = batch.cpu().clone().view(-1).numpy()
    return {hashlib.blake2b(values[start:start+length].tobytes(), digest_size=16).digest()
            for start in range(len(values) - length + 1)}


def select_kl(calibration, pool, samples=48, audit_length=64):
    source = set().union(*(window_hashes(value, audit_length) for value in calibration))
    seen, accepted, indices = set(), [], []
    for index, value in enumerate(pool):
        hashes = window_hashes(value, audit_length)
        if hashes & (source | seen):
            continue
        accepted.append(value)
        indices.append(index)
        seen.update(hashes)
    if samples == 48:
        a = list(range(32)) + list(range(64, 80))
        b = list(range(32, 64)) + list(range(80, 96))
    else:
        a, b = list(range(samples)), list(range(samples, 2*samples))
    if len(accepted) < 2*samples:
        raise ValueError(f'Only {len(accepted)} disjoint KL samples remain; increase --kl-pool-size with the same seed')
    return ([accepted[index] for index in a], [accepted[index] for index in b],
            {'accepted_pool_indices': indices, 'slice_a': a, 'slice_b': b,
             'audit_window_tokens': audit_length})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--calibration-samples', type=int, default=128)
    parser.add_argument('--calibration-length', type=int, default=2048)
    parser.add_argument('--kl-samples', type=int, default=48)
    parser.add_argument('--kl-length', type=int, default=512)
    parser.add_argument('--kl-pool-size', type=int, default=128)
    parser.add_argument('--kl-seed', type=int, default=20260804)
    parser.add_argument('--wiki-train', type=Path, help='Offline raw WikiText-2 text, joined with spaces')
    parser.add_argument('--wiki-test', type=Path, help='Offline raw WikiText-2 test text, joined with two newlines')
    parser.add_argument('--c4-file', type=Path, help='Offline first English C4 validation JSON(.gz) shard')
    parser.add_argument('--skip-c4', action='store_true')
    args = parser.parse_args()
    if min(args.calibration_samples, args.calibration_length, args.kl_samples, args.kl_length, args.kl_pool_size) <= 0:
        parser.error('Sample counts and lengths must be positive')
    if args.output.exists():
        raise FileExistsError(args.output)
    from transformers import AutoConfig, AutoTokenizer
    from datasets import load_dataset
    config = AutoConfig.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    if args.wiki_train is None or args.wiki_test is None:
        wiki = load_dataset('wikitext', 'wikitext-2-raw-v1')
    train_text = args.wiki_train.read_text(encoding='utf-8') if args.wiki_train else ' '.join(wiki['train']['text'])
    test_text = args.wiki_test.read_text(encoding='utf-8') if args.wiki_test else '\n\n'.join(wiki['test']['text'])
    train = tokenizer(train_text, return_tensors='pt').input_ids
    calibration = sample_windows(train, args.calibration_samples, args.calibration_length, args.seed)
    pool = sample_windows(train, args.kl_pool_size, args.kl_length, args.kl_seed)
    if config.model_type == 'gemma2':
        bos = tokenizer.bos_token_id
        if bos is None:
            raise ValueError('Gemma requires its native BOS token')
        calibration = [torch.cat((torch.tensor([[bos]]), value[:, :args.calibration_length-1]), dim=1) for value in calibration]
        pool = [torch.cat((torch.tensor([[bos]]), value[:, :args.kl_length-1]), dim=1) for value in pool]
    kl_a, kl_b, selection = select_kl(calibration, pool, args.kl_samples,
        min(64, args.calibration_length, args.kl_length))
    metadata = dict(model_type=config.model_type, seed=args.seed, kl_seed=args.kl_seed,
        calibration_samples=args.calibration_samples, calibration_length=args.calibration_length,
        kl_samples_per_slice=args.kl_samples, kl_length=args.kl_length, selection=selection,
        tokenizer=tokenizer.name_or_path, tokenizer_identity=tokenizer_identity(tokenizer),
        train_token_sha256=tensor_digest(train),
        input_bos=config.model_type == 'gemma2')
    wiki_tokens = tokenizer(test_text, return_tensors='pt').input_ids
    metadata['wiki_tokens'] = wiki_tokens.numel()
    if not args.skip_c4:
        if args.c4_file:
            validation = load_dataset('json', data_files={'validation': str(args.c4_file)}, split='validation')
        else:
            validation = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')
        c4 = tokenizer(' '.join(validation[:1100]['text']), return_tensors='pt').input_ids[:, :256*2048].clone()
        if c4.numel() != 256*2048:
            raise ValueError('C4 source does not contain the required 256 full blocks')
        metadata['c4_tokens'] = c4.numel()
    args.output.mkdir(parents=True)
    torch.save(dict(calibration=calibration, kl_a=kl_a, kl_b=kl_b, metadata=metadata), args.output/'tokens.pt')
    torch.save(wiki_tokens, args.output/'wiki.pt')
    if not args.skip_c4:
        torch.save(c4, args.output/'c4.pt')
    write_json(args.output/'data.json', metadata)


if __name__ == '__main__':
    main()
