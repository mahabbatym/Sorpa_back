"""Plan microbatches inside one immutable, seeded optimizer batch."""
TOKEN_BUDGET = 2048


def padded_tokens(rows):
    return len(rows) * max(len(row["input_ids"]) for row in rows)


def microbatches(batch, max_len, row_limit=None):
    """Minimize backwards without exceeding Run 1's padding or the retry row cap."""
    old_width = min(row_limit or len(batch), max(1, TOKEN_BUDGET // max_len))
    original = [batch[i:i + old_width] for i in range(0, len(batch), old_width)]
    if len(original) == 1:
        return original
    old_cost = sum(map(padded_tokens, original))
    limit = min(row_limit or len(batch), len(batch))
    if limit == len(batch) and padded_tokens(batch) <= min(TOKEN_BUDGET, old_cost):
        return [batch]

    # At most 16 rows. For each number of parts, retain the cheapest partition
    # of every length-sorted prefix. A cut never crosses an optimizer step.
    ordered = sorted(batch, key=lambda r: len(r["input_ids"]))
    sizes = [len(row["input_ids"]) for row in ordered]
    previous = {0: 0}
    cuts = []
    for groups in range(1, len(original) + 1):
        costs, starts = {}, {}
        for end in range(groups, len(batch) + 1):
            for start in range(max(groups - 1, end - limit), end):
                padded = (end - start) * sizes[end - 1]
                cost = previous.get(start, float("inf")) + padded
                if padded <= TOKEN_BUDGET and cost <= old_cost and cost < costs.get(end, float("inf")):
                    costs[end], starts[end] = cost, start
        cuts.append(starts)
        end = len(batch)
        if end in costs:
            if groups == len(original) and costs[end] == old_cost:
                return original
            parts = []
            for starts in reversed(cuts):
                start = starts[end]
                parts.append(ordered[start:end])
                end = start
            return list(reversed(parts))
        previous = costs
    return original
