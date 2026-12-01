import random

import torch
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels

from engine.diagnostics import log_error


def encode(example, tokenizer, max_len):
    messages = format_to_messages(example, "alpaca")["messages"]
    try:
        return build_assistant_only_labels(messages, tokenizer, max_length=max_len)
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as error:
        # Preserve the row's place in the optimizer batch, with no causal target.
        log_error("labeler", error)
        return {"input_ids": [tokenizer.pad_token_id or 0], "labels": [-100], "attention_mask": [1]}


def batches(rows, train):
    rng = random.Random(train.seed)
    for _ in range(train.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0, len(order), train.batch_size):
            yield [rows[i] for i in order[start:start + train.batch_size]]


def collate(rows, pad, device):
    length = max(len(row["input_ids"]) for row in rows)
    def tensor(field, fill):
        return torch.tensor([row[field] + [fill] * (length - len(row[field])) for row in rows],
                            dtype=torch.long, device=device)
    return tensor("input_ids", pad), tensor("attention_mask", 0), tensor("labels", -100)
