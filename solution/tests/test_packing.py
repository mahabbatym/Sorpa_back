import random

import pytest

from engine.batching import microbatches, padded_tokens


@pytest.mark.parametrize("max_len,row_limit", [(128, None), (256, None), (512, None), (1024, None),
                                               (1024, 1), (512, 3), (256, 5)])
def test_packing_bounds_and_membership(max_len, row_limit):
    rng = random.Random(287)
    for n in range(1, 17):
        rows = [{"input_ids": range(rng.randint(1, max_len))} for _ in range(n)]
        width = min(row_limit or n, 2048 // max_len)
        old = [rows[i:i + width] for i in range(0, n, width)]
        groups = microbatches(rows, max_len, row_limit)
        assert sorted(map(id, rows)) == sorted(id(r) for g in groups for r in g)
        assert len(groups) <= len(old)
        assert sum(map(padded_tokens, groups)) <= sum(map(padded_tokens, old))
        assert all(padded_tokens(g) <= 2048 and len(g) <= (row_limit or n) for g in groups)


def test_less_padding_and_fewer_backwards_in_same_step():
    rows = [{"input_ids": range(n)} for n in [20, 500] * 8]
    groups = microbatches(rows, 512)
    assert len(groups) == 3
    assert sum(map(padded_tokens, groups)) < 4 * 2000
