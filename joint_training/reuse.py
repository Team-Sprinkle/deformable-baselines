"""Results for one scene that need not be computed again for the next one that starts the same.

A batch often holds the same object many times, and episodes start again from the same state. What depends only on
how a scene starts is computed once and found again by a 128 bit fingerprint of everything it depends on.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence

import torch


def fingerprints(*tensors: torch.Tensor) -> list[tuple[int, ...]]:
    """Two 64 bit numbers for each scene of tensors (B, ...), from the bits of all their values."""
    total = torch.zeros(len(tensors[0]), 2, dtype=torch.long, device=tensors[0].device)
    seed = 1
    for tensor in tensors:
        bits = tensor.detach().float().contiguous().view(torch.int32).flatten(1).long()
        place = torch.arange(bits.shape[1], device=bits.device)
        for part, (step, start) in enumerate(((-7046029254386353131, 1609587929392839161), (-4417276706812531889, 9650029242287828579 - 2**64))):
            weight = (place + seed * 1000003) * step + start
            weight = (weight ^ (weight >> 29)) * -4658895280553007687 | 1
            total[:, part] = total[:, part] * 31 + ((bits + 12345) * weight).sum(1) + bits.shape[1]
        seed += 1
    return [tuple(row) for row in total.tolist()]


class Reuse:
    """The latest ``limit`` results."""

    def __init__(self, limit: int = 256):
        self.limit, self.known = limit, OrderedDict()

    def __call__(self, keys: Sequence, make: Callable[[torch.Tensor], Sequence], device) -> list:
        """The result for each key. ``make`` gets the indices of the scenes that are new, each kind once."""
        new = {}
        for index, key in enumerate(keys):
            if key not in self.known:
                new.setdefault(key, index)
        found = dict(zip(new, make(torch.tensor(list(new.values()), device=device)), strict=True)) if new else {}
        for key in keys:
            if key in self.known:
                self.known.move_to_end(key)
                found[key] = self.known[key]
        self.known.update({key: found[key] for key in new})
        while len(self.known) > self.limit:
            self.known.popitem(last=False)
        return [found[key] for key in keys]
