"""Deterministic counterbalanced order; independent of data or observed results."""
from random import Random


def schedule(pairs: int, seed: int) -> list[tuple[str, str]]:
    if type(pairs) is not int or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    orders = [("rust", "noesis")] * ((pairs + 1) // 2)
    orders += [("noesis", "rust")] * (pairs // 2)
    Random(seed).shuffle(orders)
    return orders
