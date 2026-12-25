"""A compact node's expensive step, run or reused: the pipelines' side of nodes/common.LastResult, which the node
holds and hands its pipeline."""

import logging


def step(last, inputs, key, compute, message):
    """compute()'s result, or the one `last` (a nodes/common.LastResult, None for none) kept for the same `inputs`
    (objects, compared by identity) and `key` (compared with ==), with `message` logged at INFO. A result computed
    here is kept in `last`."""
    if last is None:
        return compute()
    result, reused = last.get(inputs, key, compute)
    if reused:
        logging.info("[BCNodes] %s", message)
    return result
