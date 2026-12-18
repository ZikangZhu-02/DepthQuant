"""Cross-layer allocation over discrete shared-output KL frontiers."""
from math import gcd


_EPSILON = 1e-12


def solve_layer_multiple_choice(
    options_by_layer, target_parameter_bits, max_states=2_000_000
):
    """Choose one discrete point per layer at the nearest exact parameter budget."""
    layers = sorted(options_by_layer)
    if not layers:
        raise ValueError("no variable layers were supplied")
    minimum_budgets = []
    increments = []
    for layer_idx in layers:
        options = options_by_layer[layer_idx]
        if not options:
            raise ValueError(f"layer {layer_idx} has no options")
        parameter_counts = {int(option["parameter_count"]) for option in options}
        if len(parameter_counts) != 1:
            raise ValueError(f"layer {layer_idx} options disagree on parameter count")
        minimum = min(int(option["parameter_bits"]) for option in options)
        minimum_budgets.append(minimum)
        increments.extend(
            int(option["parameter_bits"]) - minimum for option in options
        )
    budget_gcd = 0
    for increment in increments:
        budget_gcd = gcd(budget_gcd, increment)
    if budget_gcd == 0:
        budget_gcd = 1
    minimum_total = sum(minimum_budgets)

    states = {0: (0.0, ())}
    parents = []
    for layer_idx, minimum in zip(layers, minimum_budgets):
        new_states = {}
        parent_row = {}
        for previous_units, (previous_cost, previous_rank) in states.items():
            for option_index, option in enumerate(options_by_layer[layer_idx]):
                delta = int(option["parameter_bits"]) - minimum
                if delta % budget_gcd != 0:
                    raise RuntimeError("internal budget normalization error")
                units = previous_units + delta // budget_gcd
                cost = previous_cost + float(option["cost"])
                rank = previous_rank + (option_index,)
                current = new_states.get(units)
                if (
                    current is None
                    or cost < current[0] - _EPSILON
                    or (abs(cost - current[0]) <= _EPSILON and rank < current[1])
                ):
                    new_states[units] = (cost, rank)
                    parent_row[units] = (previous_units, option_index)
        states = new_states
        parents.append(parent_row)
        if len(states) > int(max_states):
            raise RuntimeError(
                "cross-layer DP state limit exceeded after layer "
                f"{layer_idx}: states={len(states)}, limit={int(max_states)}"
            )

    target = int(target_parameter_bits)

    def final_key(item):
        units, (cost, rank) = item
        budget = minimum_total + units * budget_gcd
        return (
            abs(target - budget),
            0 if budget <= target else 1,
            cost,
            rank,
        )

    final_units, (objective, _) = min(states.items(), key=final_key)
    selected = {}
    units = final_units
    for layer_position in range(len(layers) - 1, -1, -1):
        previous_units, option_index = parents[layer_position][units]
        layer_idx = layers[layer_position]
        selected[layer_idx] = option_index
        units = previous_units
    if units != 0:
        raise RuntimeError("cross-layer DP backtracking did not reach its origin")
    achieved = sum(
        int(options_by_layer[layer_idx][selected[layer_idx]]["parameter_bits"])
        for layer_idx in layers
    )
    return {
        "selected_option_indices": selected,
        "target_parameter_bits": target,
        "achieved_parameter_bits": achieved,
        "budget_delta": achieved - target,
        "objective": float(objective),
        "budget_gcd": int(budget_gcd),
        "reachable_states": len(states),
    }
