"""Replay Hugging Face decoder blocks using their native masks and positions."""

from inspect import Parameter, signature

import torch


def finalize_model_logits(model, logits):
    """Apply Gemma 2's final soft cap only for a manually invoked LM head."""
    if model.config.model_type != "gemma2":
        return logits
    limit = getattr(model.config, "final_logit_softcapping", None)
    if limit is None:
        return logits
    if limit <= 0:
        raise ValueError("Gemma 2 requires a positive logit cap")
    return limit * (logits / limit).tanh()


def capture_layer_kwargs(kwargs):
    # Caching is disabled by all three stages. Never carry a mutable KV cache
    # from a different calibration example into a replay.
    fields = ("attention_mask", "position_ids", "position_embeddings",
              "cache_position", "use_cache", "output_attentions", "last_cache_position")
    return {k: kwargs[k] for k in fields if kwargs.get(k) is not None}


def forward_transformer_layer(layer, hidden, layer_kwargs=None, *, model):
    """Replay the original decoder call on the device that owns the block."""
    device = hidden.device
    args = {}
    for key, value in (layer_kwargs or {}).items():
        if key == "position_embeddings":
            value = tuple(part.to(device) for part in value)
        elif torch.is_tensor(value):
            value = value.to(device)
        args[key] = value

    params = signature(layer.forward).parameters
    variadic = any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
    if "cache_position" not in args:
        args["cache_position"] = torch.arange(hidden.shape[1], device=device)
    if "position_embeddings" not in args:
        if "position_ids" not in args:
            args["position_ids"] = args["cache_position"].expand(hidden.shape[0], -1)
        rope = getattr(model.model, "rotary_emb", None)
        if rope is not None and ("position_embeddings" in params or variadic):
            with torch.no_grad():
                args["position_embeddings"] = rope.to(device)(hidden, args["position_ids"])
    if not variadic:
        args = {k: v for k, v in args.items() if k in params}
    return layer(hidden, **args)
