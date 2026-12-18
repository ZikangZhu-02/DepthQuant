"""Candidate maps and isolated model-output KL for Full-Depth Allocation."""
import torch
import torch.nn.functional as F

from .allocation_utils import budgeted_bit_allocation


def _selected_cost(costs, candidate_bits, allocation):
    bit_to_index = {int(bit): index for index, bit in enumerate(candidate_bits)}
    return float(
        sum(
            costs[item_index, bit_to_index[int(bit)]].item()
            for item_index, bit in enumerate(allocation)
        )
    )


def _module_map(items, allocation):
    by_module = {}
    for item, bit in zip(items, allocation):
        name = str(item["name"])
        block_idx = int(item["block_idx"])
        by_module.setdefault(name, {})[block_idx] = int(bit)
    result = {}
    for name, indexed_bits in sorted(by_module.items()):
        expected = list(range(len(indexed_bits)))
        if sorted(indexed_bits) != expected:
            raise ValueError(
                f"non-contiguous block indices for module {name}: "
                f"{sorted(indexed_bits)}"
            )
        result[name] = [indexed_bits[index] for index in expected]
    return result


def build_layer_budget_points(items, candidate_bits, costs, budgets):
    """Build several maps for one layer from one fixed endpoint cost matrix."""
    costs = torch.as_tensor(costs, dtype=torch.float64)
    candidate_bits = [int(bit) for bit in candidate_bits]
    if costs.shape != (len(items), len(candidate_bits)):
        raise ValueError("cost matrix shape does not match items and candidate bits")
    allocation_items = []
    for item_index, item in enumerate(items):
        allocation_items.append(
            {
                **item,
                "candidate_bits": candidate_bits,
                "costs": {
                    bit: float(costs[item_index, bit_index].item())
                    for bit_index, bit in enumerate(candidate_bits)
                },
            }
        )

    points = []
    for requested_budget in budgets:
        allocation, achieved_budget = budgeted_bit_allocation(
            allocation_items,
            float(requested_budget),
        )
        points.append(
            {
                "requested_average_bit": float(requested_budget),
                "achieved_average_bit": float(achieved_budget),
                "f_cost": _selected_cost(costs, candidate_bits, allocation),
                "allocation": [int(bit) for bit in allocation],
                "module_map": _module_map(items, allocation),
            }
        )
    return points


def token_metric_sums(teacher_logits, student_logits, input_ids, token_chunk_size=64):
    """Return additive token metrics for exact FP-to-quantized comparison."""
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher and student logits must have identical shapes")
    if teacher_logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("expected logits [batch,seq,vocab] and input_ids [batch,seq]")
    if teacher_logits.shape[:2] != input_ids.shape:
        raise ValueError("logit sequence shape does not match input_ids")

    vocab_size = teacher_logits.shape[-1]
    teacher = teacher_logits[:, :-1].reshape(-1, vocab_size)
    student = student_logits[:, :-1].reshape(-1, vocab_size)
    token_count = len(teacher)
    if token_count == 0 or token_chunk_size < 1:
        raise ValueError("Need a next-token prediction and a positive chunk size")
    kl_sum = 0.0
    for start in range(0, token_count, token_chunk_size):
        end = start + token_chunk_size
        p = F.log_softmax(teacher[start:end].float(), dim=-1)
        q = F.log_softmax(student[start:end].float(), dim=-1)
        kl_sum += (p.exp() * (p - q)).sum().item()
    return {"kl_sum": kl_sum, "token_count": token_count}
