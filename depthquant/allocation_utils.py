"""Within-layer greedy bit upgrades by marginal gain per added bit."""

_EPSILON = 1e-9


def _item_cost(item, bit):
    costs = item["costs"]
    if bit in costs:
        return float(costs[bit])
    return float(costs[str(bit)])


def _validate_items(items):
    for item in items:
        if int(item["param_count"]) <= 0:
            raise ValueError("All allocation items must have a positive param_count")
        if not item["candidate_bits"]:
            raise ValueError("All allocation items must provide candidate_bits")


def budgeted_bit_allocation(items, target_bit):
    """Skip upgrades that would move the realized budget farther from target."""
    if not items:
        raise ValueError("Cannot allocate an empty layer")
    _validate_items(items)
    weights = [int(x["param_count"]) for x in items]
    widths = [sorted(set(map(int, x["candidate_bits"]))) for x in items]
    total = sum(weights)
    target = float(target_bit) * total
    current = sum(w * bits[0] for w, bits in zip(weights, widths))
    maximum = sum(w * bits[-1] for w, bits in zip(weights, widths))
    if not current - _EPSILON <= target <= maximum + _EPSILON:
        raise ValueError("Target outside candidate range")

    allocation = [bits[0] for bits in widths]
    while current < target:
        best = None
        for idx, item in enumerate(items):
            bit = allocation[idx]
            bits = widths[idx]
            if bit == bits[-1]:
                continue
            upgrade = bits[bits.index(bit) + 1]
            delta = weights[idx] * (upgrade - bit)
            distance = abs(target - (current + delta))
            if distance >= target - current:
                continue
            gain = _item_cost(item, bit) - _item_cost(item, upgrade)
            choice = (gain / delta, gain, -distance, idx, upgrade, current + delta)
            if best is None or choice > best:
                best = choice
        if best is None:
            break
        _, _, _, idx, allocation_bit, current = best
        allocation[idx] = allocation_bit
    return allocation, current / total
